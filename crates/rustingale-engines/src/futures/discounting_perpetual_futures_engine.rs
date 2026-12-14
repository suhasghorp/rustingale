//! Discounting perpetual futures engine
//! (`ql/pricingengines/futures/discountingperpetualfuturesengine.{hpp,cpp}`).

use std::cell::RefCell;
use std::sync::Arc;

use rustingale_core::{Compounding, QlError, Quote, Rate, Real, Result, Spread, Time, ql_require};
use rustingale_instruments::{
    PerpetualFutures, PerpetualFuturesFundingType, PerpetualFuturesPayoffType,
    PerpetualFuturesResults, PricingEngine,
};
use rustingale_math::integrals::{Integrator, TrapezoidIntegral};
use rustingale_math::interpolations::{
    BackwardFlat, CubicNaturalSpline, Interpolation, Interpolator, Linear,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::daycounters::year_fraction_to_date;
use rustingale_time::{BusinessDayConvention, Date, Frequency, Month, TimeUnit};

/// How the funding rates and interest-rate differentials are interpolated
/// between their times (C++'s `InterpolationType`); all extrapolate flat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FundingInterpolation {
    /// Backward-flat (the default).
    #[default]
    PiecewiseConstant,
    /// Linear.
    Linear,
    /// Natural cubic spline.
    CubicSpline,
}

/// Prices a [`PerpetualFutures`] by discounting its funding flows
/// (`QuantLib::DiscountingPerpetualFuturesEngine`).
///
/// The futures price is the spot times a factor (divided by it, for an
/// inverse payoff, with the curves swapped): the sum, over funding times to
/// `max_t` years, of the funding net of the interest-rate differential,
/// compounded by past funding and carried from foreign to domestic, plus a
/// geometric tail with all rates flat beyond. Continuous funding integrates
/// instead.
#[derive(Clone)]
pub struct DiscountingPerpetualFuturesEngine {
    domestic_discount_curve: Arc<dyn YieldTermStructure>,
    foreign_discount_curve: Arc<dyn YieldTermStructure>,
    asset_spot: Arc<dyn Quote>,
    funding_times: Vec<Time>,
    funding_rates: Vec<Rate>,
    interest_rate_diffs: Vec<Spread>,
    funding_interpolation: FundingInterpolation,
    max_t: Real,
    evaluation_date: Date,
}

impl std::fmt::Debug for DiscountingPerpetualFuturesEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingPerpetualFuturesEngine")
            .field("funding_times", &self.funding_times)
            .field("funding_rates", &self.funding_rates)
            .field("interest_rate_diffs", &self.interest_rate_diffs)
            .field("funding_interpolation", &self.funding_interpolation)
            .field("max_t", &self.max_t)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingPerpetualFuturesEngine {
    /// An engine on the two curves and the spot, with funding rates and
    /// interest-rate differentials at `funding_times`, interpolated
    /// backward-flat, out to 60 years; funding times are measured from
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the vectors are empty or of different sizes.
    pub fn new(
        domestic_discount_curve: Arc<dyn YieldTermStructure>,
        foreign_discount_curve: Arc<dyn YieldTermStructure>,
        asset_spot: Arc<dyn Quote>,
        funding_times: Vec<Time>,
        funding_rates: Vec<Rate>,
        interest_rate_diffs: Vec<Spread>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(!funding_times.is_empty(), "fundingTimes is empty");
        ql_require!(!funding_rates.is_empty(), "fundingRates is empty");
        ql_require!(
            !interest_rate_diffs.is_empty(),
            "interestRateDiffs is empty"
        );
        ql_require!(
            funding_times.len() == funding_rates.len(),
            "fundingTimes and fundingRates must have the same size."
        );
        ql_require!(
            funding_times.len() == interest_rate_diffs.len(),
            "fundingTimes and interestRateDiffs must have the same size."
        );
        Ok(Self {
            domestic_discount_curve,
            foreign_discount_curve,
            asset_spot,
            funding_times,
            funding_rates,
            interest_rate_diffs,
            funding_interpolation: FundingInterpolation::default(),
            max_t: 60.0,
            evaluation_date,
        })
    }

    /// With `interpolation` of the funding data.
    #[must_use]
    pub const fn with_funding_interpolation(mut self, interpolation: FundingInterpolation) -> Self {
        self.funding_interpolation = interpolation;
        self
    }

    /// With the explicit sum (or integral) out to `max_t` years.
    #[must_use]
    pub const fn with_max_t(mut self, max_t: Real) -> Self {
        self.max_t = max_t;
        self
    }

    fn interpolation(&self, values: &[Real]) -> Result<Interpolation> {
        let (x, y) = (self.funding_times.clone(), values.to_vec());
        match self.funding_interpolation {
            FundingInterpolation::PiecewiseConstant => BackwardFlat.interpolate(x, y),
            FundingInterpolation::Linear => Linear.interpolate(x, y),
            FundingInterpolation::CubicSpline => {
                Ok(CubicNaturalSpline::new(x, y)?.into_interpolation())
            }
        }
    }

    /// The funding grid for a discrete frequency: from 0 in steps of the
    /// frequency while below `max_t`.
    fn time_grid(&self, instrument: &PerpetualFutures) -> Result<Vec<Time>> {
        let frequency = instrument.funding_frequency();
        let dc = instrument.day_counter();
        let reference = self.evaluation_date;
        let length = Real::from(frequency.length());
        let mut grid = Vec::new();
        let mut t: Time = 0.0;
        while t < self.max_t {
            grid.push(t);
            let date = year_fraction_to_date(dc, reference, t);
            let year = date.year();
            let days_in_year = Real::from(dc.day_count(
                Date::new(1, Month::January, year)?,
                Date::new(1, Month::January, year + 1)?,
            ));
            t = match frequency.units() {
                TimeUnit::Years => t + length,
                TimeUnit::Months => t + length / 12.0,
                TimeUnit::Weeks | TimeUnit::Days => dc.year_fraction(
                    reference,
                    instrument.calendar().advance_period(
                        date,
                        frequency,
                        BusinessDayConvention::Following,
                        false,
                    )?,
                ),
                TimeUnit::Hours => t + length / days_in_year / 24.0,
                TimeUnit::Minutes => t + length / days_in_year / 24.0 / 60.0,
                TimeUnit::Seconds => t + length / days_in_year / 24.0 / 60.0 / 60.0,
                TimeUnit::Milliseconds => t + length / days_in_year / 24.0 / 60.0 / 60.0 / 1000.0,
                TimeUnit::Microseconds => {
                    t + length / days_in_year / 24.0 / 60.0 / 60.0 / 1000.0 / 1000.0
                }
                other => {
                    return Err(rustingale_core::QlError::InvalidArgument(format!(
                        "unsupported time unit: {other:?}"
                    )));
                }
            };
        }
        Ok(grid)
    }
}

/// The instantaneous continuous forward rate at `t`.
fn instantaneous_forward(curve: &dyn YieldTermStructure, t: Time) -> Result<Rate> {
    Ok(curve
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
        .rate())
}

impl PricingEngine<PerpetualFutures> for DiscountingPerpetualFuturesEngine {
    type Results = PerpetualFuturesResults;

    #[expect(clippy::too_many_lines, reason = "C++'s calculate, step by step")]
    fn calculate(&self, instrument: &PerpetualFutures) -> Result<PerpetualFuturesResults> {
        let linear = match instrument.payoff_type() {
            PerpetualFuturesPayoffType::Linear => true,
            PerpetualFuturesPayoffType::Inverse => false,
            PerpetualFuturesPayoffType::Quanto => {
                return Err(QlError::InvalidArgument(
                    "Only Linear and Inverse payoffs are supported in \
                     DiscountingPerpetualFuturesEngine"
                        .into(),
                ));
            }
        };
        // linear <-> inverse: swap the curves, and f <-> 1/f
        let (dom, fgn): (&dyn YieldTermStructure, &dyn YieldTermStructure) = if linear {
            (
                self.domestic_discount_curve.as_ref(),
                self.foreign_discount_curve.as_ref(),
            )
        } else {
            (
                self.foreign_discount_curve.as_ref(),
                self.domestic_discount_curve.as_ref(),
            )
        };
        let carry = |t: Time| -> Result<Real> {
            Ok(fgn.discount_time(t, false)? / dom.discount_time(t, false)?)
        };

        let funding = self.interpolation(&self.funding_rates)?;
        let x_max = funding.x_max();
        ql_require!(
            funding.value_with_extrapolation(x_max, true)? > 0.0,
            "fundingRate at max time is negative. Because the last funding rate is flatly \
             extrapolated, integral diverges."
        );
        let differential = self.interpolation(&self.interest_rate_diffs)?;

        let factor = if instrument.funding_frequency().length() > 0 {
            // discrete time
            let grid = self.time_grid(instrument)?;
            let n = grid.len();
            let mut funding_grid = grid
                .iter()
                .map(|&t| funding.value_with_extrapolation(t, true))
                .collect::<Result<Vec<_>>>()?;
            let mut differential_grid = grid
                .iter()
                .map(|&t| differential.value_with_extrapolation(t, true))
                .collect::<Result<Vec<_>>>()?;
            if instrument.funding_type() == PerpetualFuturesFundingType::FundingWithCurrentSpot {
                let mut ratio = 1.0;
                for i in 0..n {
                    if i + 1 < n {
                        let (t, next) = (grid[i], grid[i + 1]);
                        ratio = fgn.discount_time(next, false)?
                            / fgn.discount_time(t, false)?
                            / dom.discount_time(next, false)?
                            * dom.discount_time(t, false)?;
                    }
                    // the last point keeps the previous ratio
                    funding_grid[i] *= ratio;
                    differential_grid[i] *= ratio;
                }
            }
            // C++ recomputes the product from scratch at each point; carrying
            // it divides in the same order
            let mut product = 1.0;
            let mut sum = 0.0;
            for i in 0..n - 1 {
                product /= 1.0 + funding_grid[i];
                sum += product * (funding_grid[i] - differential_grid[i]) * carry(grid[i])?;
            }
            let last = n - 1;
            product /= 1.0 + funding_grid[last];
            let t_last = grid[last];
            let dom_rate = instantaneous_forward(dom, t_last)?;
            let for_rate = instantaneous_forward(fgn, t_last)?;
            // beyond max_t, all rates flat
            let last_term =
                product * (funding_grid[last] - differential_grid[last]) * carry(t_last)?;
            #[expect(clippy::cast_precision_loss, reason = "grid sizes are small")]
            let time_step = (grid[last] - grid[0]) / (n - 1) as Real;
            let ratio =
                1.0 / (1.0 + funding_grid[last]) * (-time_step * (for_rate - dom_rate)).exp();
            sum + last_term / (1.0 - ratio)
        } else {
            // continuous time
            let integrator: TrapezoidIntegral = TrapezoidIntegral::new(1.0e-6, 30)?;
            let error: RefCell<Option<QlError>> = RefCell::new(None);
            let record = |r: Result<Real>| -> Real {
                r.unwrap_or_else(|e| {
                    error.borrow_mut().get_or_insert(e);
                    Real::NAN
                })
            };
            let funding_at = |s: Real| record(funding.value_with_extrapolation(s, true));
            let exp_ir_diff = |s: Real| -> Result<Real> {
                if s < x_max {
                    Ok((-integrator.integrate(&funding_at, 0.0, s)?).exp())
                } else {
                    Ok((-integrator.integrate(&funding_at, 0.0, x_max)?
                        - funding.value_with_extrapolation(x_max, true)? * (s - x_max))
                        .exp())
                }
            };
            let integrand = |s: Real| {
                record((|| {
                    Ok((funding.value_with_extrapolation(s, true)?
                        - differential.value_with_extrapolation(s, true)?)
                        * exp_ir_diff(s)?
                        * carry(s)?)
                })())
            };
            let integral = integrator.integrate(&integrand, 0.0, self.max_t);
            if let Some(e) = error.borrow_mut().take() {
                return Err(e);
            }
            let max_t = self.max_t;
            // beyond max_t, all rates flat
            let funding_last = funding.value_with_extrapolation(max_t, true)?;
            let differential_last = differential.value_with_extrapolation(max_t, true)?;
            let ratio = funding_last + instantaneous_forward(fgn, max_t)?
                - instantaneous_forward(dom, max_t)?;
            integral?
                + (funding_last - differential_last) * exp_ir_diff(max_t)? * carry(max_t)? / ratio
        };

        let spot = self.asset_spot.value()?;
        Ok(PerpetualFuturesResults {
            value: if linear { spot * factor } else { spot / factor },
        })
    }
}
