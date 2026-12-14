//! Analytic engine for partial-time barrier options
//! (`ql/pricingengines/barrier/analyticpartialtimebarrieroptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QlError, Real, Result, StrikedTypePayoff, Time, Volatility, ql_require,
};
use rustingale_instruments::{
    BarrierType, OptionResults, PartialBarrierRange, PartialTimeBarrierOption, PricingEngine,
};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistributionDr78 as Bivariate, CumulativeNormalDistribution,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_barrier_engine::times;
use super::zero_rate;
use crate::vanilla::expired_results;

/// Prices European partial-time barrier options in closed form
/// (`QuantLib::AnalyticPartialTimeBarrierOptionEngine`; Heynen and Kat,
/// 1994, as in Haug, *Option Pricing Formulas*). Only the value is given.
///
/// A put struck at `K` is worth `K / S` calls struck at `S² / K`, with the
/// barrier at `S² / H` on the other side and the two curves swapped. As in
/// C++, that call's volatilities are read at its own strike, and the
/// barrier terms use the volatility at the cover event; this only matters
/// when the volatility is not flat.
///
/// Knock-ins are only available for [`PartialBarrierRange::Start`], and
/// [`PartialBarrierRange::EndB2`] only for calls struck below the barrier
/// and puts struck above it; the others are errors, as in C++.
///
/// Deviations: a knock-in put is the vanilla put less the knock-out. C++
/// also scales the vanilla put by `K / S`, which is wrong unless the option
/// is at the money. C++ ignores the rebate and prices options whose barrier
/// is already touched, or whose cover event is not in the future, with
/// formulas that do not apply; here a rebate that is not zero and those
/// options are errors.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticPartialTimeBarrierOptionEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticPartialTimeBarrierOptionEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

/// `(ln(S / level) + (b + σ²/2) t) / (σ √t)`.
fn standardized(spot: Real, level: Real, b: Real, vol: Volatility, t: Time) -> Real {
    ((spot / level).ln() + (b + 0.5 * vol * vol) * t) / (vol * t.sqrt())
}

/// The call's formulas. In each pair, the first value is in the stock's
/// measure and the second in the bond's.
struct CallFormulas {
    /// `S exp((b - r) T)` and `X exp(-r T)`.
    legs: [Real; 2],
    /// `(H / S)` to the powers `2 (μ + 1)` and `2 μ`.
    reflections: [Real; 2],
    /// Expiry against the strike (Haug's `d`).
    d: [Real; 2],
    /// The same, reflected (`f`).
    f: [Real; 2],
    /// Cover event against the barrier (`e1`, `e2`).
    e: [Real; 2],
    /// The same, reflected (`e3`, `e4`).
    e_reflected: [Real; 2],
    /// Expiry against the barrier (`g1`, `g2`).
    g: [Real; 2],
    /// The same, reflected (`g3`, `g4`).
    g_reflected: [Real; 2],
    /// Correlation of the spot at the cover event and at expiry.
    rho: Bivariate,
    /// Its opposite.
    minus_rho: Bivariate,
    strike: Real,
    barrier: Real,
}

/// The market and terms of a call.
struct Call {
    spot: Real,
    strike: Real,
    barrier: Real,
    risk_free_rate: Real,
    dividend_yield: Real,
    cover_time: Time,
    expiry: Time,
    cover_vol: Volatility,
    expiry_vol: Volatility,
}

impl CallFormulas {
    fn new(call: &Call) -> Result<Self> {
        let &Call {
            spot,
            strike,
            barrier,
            risk_free_rate: r,
            dividend_yield: q,
            cover_time,
            expiry,
            cover_vol,
            expiry_vol,
        } = call;
        let b = r - q;
        let mu = b / (cover_vol * cover_vol) - 0.5;
        let log_barrier = (barrier / spot).ln();
        let cover_sd = cover_vol * cover_time.sqrt();
        let expiry_sd = expiry_vol * expiry.sqrt();
        let both = |x: Real, sd: Real| [x, x - sd];
        let d = standardized(spot, strike, b, expiry_vol, expiry);
        let e = standardized(spot, barrier, b, cover_vol, cover_time);
        let g = standardized(spot, barrier, b, expiry_vol, expiry);
        let rho = (cover_time / expiry).sqrt();
        Ok(Self {
            legs: [spot * (-q * expiry).exp(), strike * (-r * expiry).exp()],
            reflections: [
                (2.0 * (mu + 1.0) * log_barrier).exp(),
                (2.0 * mu * log_barrier).exp(),
            ],
            d: both(d, expiry_sd),
            f: both(d + 2.0 * log_barrier / expiry_sd, expiry_sd),
            e: both(e, cover_sd),
            e_reflected: both(e + 2.0 * log_barrier / cover_sd, cover_sd),
            g: both(g, expiry_sd),
            g_reflected: both(g + 2.0 * log_barrier / expiry_sd, expiry_sd),
            rho: Bivariate::new(rho)?,
            minus_rho: Bivariate::new(-rho)?,
            strike,
            barrier,
        })
    }

    /// `S exp((b - r) T) term(0) - X exp(-r T) term(1)`.
    fn combine(&self, term: impl Fn(usize) -> Real) -> Real {
        self.legs[0] * term(0) - self.legs[1] * term(1)
    }

    fn vanilla(&self) -> Real {
        let cum = CumulativeNormalDistribution::standard();
        self.combine(|i| cum.value(self.d[i]))
    }

    /// Knock-out monitored up to the cover event (C++ `CA`); `eta` is 1 for
    /// a down barrier and -1 for an up one.
    fn out_start(&self, eta: Real) -> Real {
        let m = if eta > 0.0 {
            &self.rho
        } else {
            &self.minus_rho
        };
        self.combine(|i| {
            m.value(self.d[i], eta * self.e[i])
                - times(
                    self.reflections[i],
                    m.value(self.f[i], eta * self.e_reflected[i]),
                )
        })
    }

    /// The part of a knock-out monitored from the cover event with the spot
    /// above (`side` 1) or below (`side` -1) the barrier all along, and
    /// ending beyond the level of `x` and `x_reflected` on that side.
    fn out_end_side(&self, side: Real, x: [Real; 2], x_reflected: [Real; 2]) -> Real {
        self.combine(|i| {
            self.rho.value(side * x[i], side * self.e[i])
                - times(
                    self.reflections[i],
                    self.minus_rho
                        .value(side * x_reflected[i], -side * self.e_reflected[i]),
                )
        })
    }

    /// Spot above the barrier from the cover event on.
    fn out_end_above(&self) -> Real {
        if self.strike > self.barrier {
            self.out_end_side(1.0, self.d, self.f)
        } else {
            self.out_end_side(1.0, self.g, self.g_reflected)
        }
    }

    /// Spot below the barrier from the cover event on.
    fn out_end_below(&self) -> Real {
        if self.strike > self.barrier {
            0.0
        } else {
            self.out_end_side(-1.0, self.g, self.g_reflected)
                - self.out_end_side(-1.0, self.d, self.f)
        }
    }

    fn value(&self, barrier_type: BarrierType, range: PartialBarrierRange) -> Result<Real> {
        let eta = if barrier_type.is_down() { 1.0 } else { -1.0 };
        match (range, barrier_type.is_knock_in()) {
            (PartialBarrierRange::Start, false) => Ok(self.out_start(eta)),
            (PartialBarrierRange::Start, true) => Ok(self.vanilla() - self.out_start(eta)),
            (PartialBarrierRange::EndB1 | PartialBarrierRange::EndB2, true) => {
                Err(QlError::InvalidArgument(
                    "knock-in partial-time end barrier is not implemented".into(),
                ))
            }
            (PartialBarrierRange::EndB1, false) => Ok(self.out_end_above() + self.out_end_below()),
            (PartialBarrierRange::EndB2, false) => {
                ql_require!(
                    self.strike < self.barrier,
                    "case of strike>barrier is not implemented for OutEnd B2 type"
                );
                Ok(if barrier_type.is_down() {
                    self.out_end_above()
                } else {
                    self.out_end_below()
                })
            }
        }
    }
}

/// The barrier type of the call a put is equivalent to.
const fn mirrored(barrier_type: BarrierType) -> BarrierType {
    match barrier_type {
        BarrierType::DownIn => BarrierType::UpIn,
        BarrierType::UpIn => BarrierType::DownIn,
        BarrierType::DownOut => BarrierType::UpOut,
        BarrierType::UpOut => BarrierType::DownOut,
    }
}

impl PricingEngine<PartialTimeBarrierOption> for AnalyticPartialTimeBarrierOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &PartialTimeBarrierOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = &self.process;
        let maturity = option.exercise().last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            option.rebate() == 0.0,
            "rebates are not supported for partial-time barrier options"
        );
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let (barrier_type, range) = (option.barrier_type(), option.barrier_range());
        ql_require!(
            range != PartialBarrierRange::Start || !barrier_type.triggered(option.barrier(), spot),
            "barrier touched"
        );
        let expiry = process.time(maturity)?;
        let cover_time = process.time(option.cover_event_date())?;
        ql_require!(
            cover_time > 0.0,
            "cover event date is not later than the evaluation date"
        );
        let r = zero_rate(process.risk_free_rate().as_ref(), expiry)?;
        let q = zero_rate(process.dividend_yield().as_ref(), expiry)?;
        let strike = option.payoff().strike();

        let (scale, call_type, call_strike, call_barrier, call_r, call_q) =
            match option.payoff().option_type() {
                OptionType::Call => (1.0, barrier_type, strike, option.barrier(), r, q),
                OptionType::Put => (
                    strike / spot,
                    mirrored(barrier_type),
                    spot * spot / strike,
                    spot * spot / option.barrier(),
                    q,
                    r,
                ),
            };
        let vol = process.black_volatility();
        let cover_vol = vol.black_vol_time(cover_time, call_strike, false)?;
        let expiry_vol = vol.black_vol_time(expiry, call_strike, false)?;
        ql_require!(
            cover_vol > 0.0 && expiry_vol > 0.0,
            "volatility must be positive"
        );
        let formulas = CallFormulas::new(&Call {
            spot,
            strike: call_strike,
            barrier: call_barrier,
            risk_free_rate: call_r,
            dividend_yield: call_q,
            cover_time,
            expiry,
            cover_vol,
            expiry_vol,
        })?;
        Ok(OptionResults::from_value(
            scale * formulas.value(call_type, range)?,
        ))
    }
}
