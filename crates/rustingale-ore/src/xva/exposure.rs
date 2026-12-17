//! Exposure aggregation (`OREAnalytics::ExposureCalculator`) and CSV reporting.

use crate::xva::npv_cube::NpvCube;
use rustingale_core::{Real, Result, ql_require};
use rustingale_termstructures::{DefaultProbabilityTermStructure, YieldTermStructure};
use rustingale_time::calendars::{NullCalendar, WeekendsOnly};
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, TimeUnit};
use std::fmt::Write as _;

/// Single row of a trade exposure profile (`exposure_trade_*.csv`).
#[derive(Debug, Clone)]
pub struct ExposureRow {
    /// Valuation date (`t0` on row 0, then simulation grid dates).
    pub date: Date,
    /// Year fraction from `asof_date` (`ActualActual::ISDA`).
    pub time: Real,
    /// Discounted Expected Positive Exposure.
    pub epe: Real,
    /// Discounted Expected Negative Exposure.
    pub ene: Real,
    /// Discounted Potential Future Exposure at the configured quantile.
    pub pfe: Real,
    /// Undiscounted Basel Expected Exposure `EPE(t) / P(0, t)`.
    pub basel_ee: Real,
    /// Effective Expected Exposure `max_{s <= t} BaselEE(s)`.
    pub basel_eee: Real,
    /// Time-weighted running Basel EPE up to `t`.
    pub time_weighted_basel_epe: Real,
    /// Time-weighted running Basel EEPE up to `t`.
    pub time_weighted_basel_eepe: Real,
}

/// Complete trade exposure profile and scalar Basel summary metrics.
#[derive(Debug, Clone)]
pub struct ExposureProfile {
    /// Trade identifier.
    pub trade_id: String,
    /// Ordered rows starting with `t0` followed by simulation grid dates.
    pub rows: Vec<ExposureRow>,
    /// Scalar 1Y Basel EPE summary.
    pub basel_epe: Real,
    /// Scalar 1Y Basel EEPE summary.
    pub basel_eepe: Real,
}

impl ExposureProfile {
    /// Formats the exposure profile in ORE's `exposure_trade_<id>.csv` layout.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "#TradeId,Date,Time,EPE,ENE,AllocatedEPE,AllocatedENE,PFE,BaselEE,BaselEEE,TimeWeightedBaselEPE,TimeWeightedBaselEEPE\n",
        );
        for row in &self.rows {
            let _ = writeln!(
                out,
                "{},{:04}-{:02}-{:02},{:.6},{:.0},{:.0},0,0,{:.0},{:.0},{:.0},{:.2},{:.2}",
                self.trade_id,
                row.date.year(),
                row.date.month().number(),
                row.date.day_of_month(),
                row.time,
                row.epe,
                row.ene,
                row.pfe,
                row.basel_ee,
                row.basel_eee,
                row.time_weighted_basel_epe,
                row.time_weighted_basel_eepe,
            );
        }
        out
    }
}

/// Portfolio or trade XVA summary metrics derived from an [`ExposureProfile`].
#[derive(Debug, Clone, Copy)]
pub struct XvaValuation {
    /// Unilateral Credit Valuation Adjustment (`>= 0`).
    pub cva: Real,
    /// Debit Valuation Adjustment (`Some` when an own credit curve is provided).
    pub dva: Option<Real>,
    /// Bilateral CVA (`CVA - DVA`) when `dva` is available.
    pub bilateral_cva: Option<Real>,
    /// Maximum Expected Positive Exposure across all profile dates.
    pub peak_epe: Real,
    /// Maximum Expected Negative Exposure across all profile dates.
    pub peak_ene: Real,
    /// Maximum Potential Future Exposure across all profile dates.
    pub peak_pfe: Real,
}

fn integrate_exposure_default(
    rows: &[ExposureRow],
    curve: &dyn DefaultProbabilityTermStructure,
    recovery: Real,
    use_epe: bool,
) -> Result<Real> {
    ql_require!(
        (0.0..1.0).contains(&recovery),
        "recovery ({recovery}) must be in [0, 1)"
    );
    if rows.len() < 2 {
        return Ok(0.0);
    }
    let mut sum = 0.0;
    let mut s_prev = curve.survival_probability(rows[0].date, true)?;
    for win in rows.windows(2) {
        let s_curr = curve.survival_probability(win[1].date, true)?;
        let d_pd = (s_prev - s_curr).max(0.0);
        let (a, b) = if use_epe {
            (win[0].epe, win[1].epe)
        } else {
            (win[0].ene, win[1].ene)
        };
        sum += f64::midpoint(a, b) * d_pd;
        s_prev = s_curr;
    }
    Ok(sum * (1.0 - recovery))
}

/// Computes CVA and optional DVA / bilateral CVA from an [`ExposureProfile`] using
/// ORE's midpoint survival-probability integration rule (`SimpleCva`).
pub fn compute_cva_dva(
    profile: &ExposureProfile,
    counterparty_curve: &dyn DefaultProbabilityTermStructure,
    counterparty_recovery: Real,
    own_curve: Option<&dyn DefaultProbabilityTermStructure>,
    own_recovery: Option<Real>,
) -> Result<XvaValuation> {
    let rows = &profile.rows;
    let peak_epe = rows.iter().map(|r| r.epe).fold(0.0_f64, Real::max);
    let peak_ene = rows.iter().map(|r| r.ene).fold(0.0_f64, Real::max);
    let peak_pfe = rows.iter().map(|r| r.pfe).fold(0.0_f64, Real::max);

    let cva = integrate_exposure_default(rows, counterparty_curve, counterparty_recovery, true)?;

    let (dva, bilateral_cva) = match own_curve {
        Some(curve) => {
            let r_own = own_recovery.ok_or_else(|| {
                rustingale_core::QlError::InvalidArgument(
                    "own_recovery must be provided with own_curve".into(),
                )
            })?;
            let d = integrate_exposure_default(rows, curve, r_own, false)?;
            (Some(d), Some(cva - d))
        }
        None => (None, None),
    };

    Ok(XvaValuation {
        cva,
        dva,
        bilateral_cva,
        peak_epe,
        peak_ene,
        peak_pfe,
    })
}

/// Aggregates simulated NPVs from an [`NpvCube`] into [`ExposureProfile`]s.
#[derive(Debug, Clone, Copy)]
pub struct ExposureCalculator {
    quantile: Real,
    flip_view_xva: bool,
}

impl Default for ExposureCalculator {
    fn default() -> Self {
        Self {
            quantile: 0.95,
            flip_view_xva: false,
        }
    }
}

impl ExposureCalculator {
    /// Creates an [`ExposureCalculator`] with PFE quantile (e.g. `0.95`).
    pub fn new(quantile: Real, flip_view_xva: bool) -> Result<Self> {
        ql_require!(
            (0.0..=1.0).contains(&quantile),
            "PFE quantile ({quantile}) must be in [0, 1]"
        );
        Ok(Self {
            quantile,
            flip_view_xva,
        })
    }

    /// Computes the full [`ExposureProfile`] for `trade_idx` in `cube`.
    pub fn compute_trade_exposure(
        &self,
        cube: &NpvCube,
        trade_idx: usize,
        trade_maturity: Date,
        base_discount_curve: &dyn YieldTermStructure,
    ) -> Result<ExposureProfile> {
        let trade_id = cube.trade_ids()[trade_idx].clone();
        let npv0 = if self.flip_view_xva {
            -cube.get_t0(trade_idx)?
        } else {
            cube.get_t0(trade_idx)?
        };
        self.build_profile(
            trade_id,
            epe_ene_from_scalar(npv0),
            trade_maturity,
            cube,
            base_discount_curve,
            |j, distribution| {
                let raw_slice = cube.slice(trade_idx, j)?;
                let mut epe_sum = 0.0;
                let mut ene_sum = 0.0;
                for &raw_npv in raw_slice {
                    let npv = if self.flip_view_xva { -raw_npv } else { raw_npv };
                    epe_sum += npv.max(0.0);
                    ene_sum += (-npv).max(0.0);
                    distribution.push(npv);
                }
                Ok((epe_sum, ene_sum))
            },
        )
    }

    /// Computes the aggregated portfolio / netting-set [`ExposureProfile`] across
    /// all trades in `cube`.
    ///
    /// When `netting_enabled` is `true`, positive and negative trade NPVs offset
    /// path-by-path before flooring at zero (`max(sum_k V_k, 0)`). When `false`,
    /// exposures are aggregated unnetted across trades (`sum_k max(V_k, 0)`).
    pub fn compute_netting_set_exposure(
        &self,
        cube: &NpvCube,
        netting_set_id: impl Into<String>,
        max_maturity: Date,
        base_discount_curve: &dyn YieldTermStructure,
        netting_enabled: bool,
    ) -> Result<ExposureProfile> {
        let n_trades = cube.num_trades();
        let n_samples = cube.num_samples();
        let (epe0, ene0) = if netting_enabled {
            let mut sum0 = 0.0;
            for t in 0..n_trades {
                let v = cube.get_t0(t)?;
                sum0 += if self.flip_view_xva { -v } else { v };
            }
            epe_ene_from_scalar(sum0)
        } else {
            let mut epe_s = 0.0;
            let mut ene_s = 0.0;
            for t in 0..n_trades {
                let v = cube.get_t0(t)?;
                let signed = if self.flip_view_xva { -v } else { v };
                epe_s += signed.max(0.0);
                ene_s += (-signed).max(0.0);
            }
            (epe_s, ene_s)
        };

        self.build_profile(
            netting_set_id.into(),
            (epe0, ene0),
            max_maturity,
            cube,
            base_discount_curve,
            |j, distribution| {
                let mut epe_sum = 0.0;
                let mut ene_sum = 0.0;
                for s in 0..n_samples {
                    if netting_enabled {
                        let mut port_v = 0.0;
                        for t in 0..n_trades {
                            let raw = cube.get(t, j, s)?;
                            port_v += if self.flip_view_xva { -raw } else { raw };
                        }
                        epe_sum += port_v.max(0.0);
                        ene_sum += (-port_v).max(0.0);
                        distribution.push(port_v);
                    } else {
                        let mut pos = 0.0;
                        let mut neg = 0.0;
                        for t in 0..n_trades {
                            let raw = cube.get(t, j, s)?;
                            let v = if self.flip_view_xva { -raw } else { raw };
                            pos += v.max(0.0);
                            neg += (-v).max(0.0);
                        }
                        epe_sum += pos;
                        ene_sum += neg;
                        distribution.push(pos);
                    }
                }
                Ok((epe_sum, ene_sum))
            },
        )
    }

    fn build_profile<F>(
        &self,
        trade_id: String,
        (epe0, ene0): (Real, Real),
        trade_maturity: Date,
        cube: &NpvCube,
        base_discount_curve: &dyn YieldTermStructure,
        mut eval_date_step: F,
    ) -> Result<ExposureProfile>
    where
        F: FnMut(usize, &mut Vec<Real>) -> Result<(Real, Real)>,
    {
        let today = cube.asof_date();
        let dates = cube.dates();
        let n_dates = dates.len();
        let n_samples = cube.num_samples();
        ql_require!(n_samples > 0, "NpvCube must contain at least one sample path");
        let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));

        let mut times = Vec::with_capacity(n_dates);
        let mut time_deltas = Vec::with_capacity(n_dates);
        for (i, &d) in dates.iter().enumerate() {
            let t = dc.year_fraction(today, d);
            let dt = if i == 0 { t } else { t - times[i - 1] };
            times.push(t);
            time_deltas.push(dt);
        }

        let one_year = Calendar::new(NullCalendar::new()).advance(
            today,
            1,
            TimeUnit::Years,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let basel_max_eep_date = Calendar::new(WeekendsOnly::new())
            .adjust(one_year.checked_add_days(4)?, BusinessDayConvention::Following);

        let mut rows = Vec::with_capacity(n_dates + 1);
        rows.push(ExposureRow {
            date: today,
            time: 0.0,
            epe: epe0,
            ene: ene0,
            pfe: epe0,
            basel_ee: epe0,
            basel_eee: epe0,
            time_weighted_basel_epe: epe0,
            time_weighted_basel_eepe: epe0,
        });

        let mut epe_b_running_sum = 0.0;
        let mut eepe_b_running_sum = 0.0;
        let mut prev_eee = epe0;
        let mut basel_epe = 0.0;
        let mut basel_eepe = 0.0;
        let mut distribution = Vec::with_capacity(n_samples);

        for (j, &d) in dates.iter().enumerate() {
            distribution.clear();
            let (epe_sum, ene_sum) = eval_date_step(j, &mut distribution)?;
            let epe = epe_sum / (n_samples as Real);
            let ene = ene_sum / (n_samples as Real);

            let df = base_discount_curve.discount(d, true)?;
            let basel_ee = epe / df;
            let basel_eee = prev_eee.max(basel_ee);
            prev_eee = basel_eee;

            let (tw_epe, tw_eepe) = if d <= trade_maturity {
                epe_b_running_sum += basel_ee * time_deltas[j];
                eepe_b_running_sum += basel_eee * time_deltas[j];
                let te = epe_b_running_sum / times[j];
                let tee = eepe_b_running_sum / times[j];
                if d <= basel_max_eep_date {
                    basel_epe = te;
                    basel_eepe = tee;
                }
                (te, tee)
            } else {
                (0.0, 0.0)
            };

            distribution.sort_by(f64::total_cmp);
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "index is non-negative and bounded by n_samples - 1"
            )]
            let q_idx = ((self.quantile * ((n_samples - 1) as Real) + 0.5).floor() as usize)
                .min(n_samples - 1);
            let pfe = distribution[q_idx].max(0.0);

            rows.push(ExposureRow {
                date: d,
                time: times[j],
                epe,
                ene,
                pfe,
                basel_ee,
                basel_eee,
                time_weighted_basel_epe: tw_epe,
                time_weighted_basel_eepe: tw_eepe,
            });
        }

        Ok(ExposureProfile {
            trade_id,
            rows,
            basel_epe,
            basel_eepe,
        })
    }
}

const fn epe_ene_from_scalar(v: Real) -> (Real, Real) {
    (v.max(0.0), (-v).max(0.0))
}
