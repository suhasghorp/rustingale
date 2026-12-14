//! Analytic engine for soft-barrier options
//! (`ql/pricingengines/barrier/analyticsoftbarrierengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, StrikedTypePayoff, Time, Volatility, ql_require};
use rustingale_instruments::{BarrierOption, OptionResults, PricingEngine, SoftBarrierOption};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_barrier_engine::times;
use super::{AnalyticBarrierEngine, zero_rate};
use crate::black_calculator::BlackCalculator;
use crate::vanilla::expired_results;

/// Barrier ranges narrower than this are priced as one hard barrier.
const MIN_WIDTH: Real = 1.0e-4;

/// How close to a singularity the cost of carry is moved away from it.
const SINGULARITY_WIDTH: Real = 1.0e-10;

/// How far it is moved.
const SINGULARITY_SHIFT: Real = 1.0e-6;

/// Prices European soft-barrier options in closed form
/// (`QuantLib::AnalyticSoftBarrierEngine`; Hart and Ross, 1994, as in Haug,
/// *Option Pricing Formulas*). Only the value is given.
///
/// An option whose spot is beyond the whole barrier range is worth nothing
/// (knock-outs) or the vanilla option (knock-ins); one whose range is
/// narrower than 1e-4 is priced by [`AnalyticBarrierEngine`] with the high
/// barrier. C++ does the latter in a flat Actual/360 market; here it is done
/// on the engine's own process.
///
/// The formula is the average of the hard-barrier one for calls with a down
/// barrier not above the strike and puts with an up barrier not below it.
/// Deviation: C++ applies it to all options, with values that can be several
/// times the vanilla one; here the others, and those whose spot is inside
/// the range, are errors.
///
/// The formula is singular for a cost of carry of 0 and of `-σ²`. C++ moves
/// the risk-free rate by 1e-6 near the former; here it is done near both.
/// The powers are grouped so that they do not overflow at low volatilities,
/// where C++ gives NaN.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticSoftBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticSoftBarrierEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

/// The inputs of the knock-in formula.
struct KnockIn {
    option_type: OptionType,
    spot: Real,
    strike: Real,
    lo: Real,
    hi: Real,
    risk_free_rate: Real,
    dividend_yield: Real,
    vol: Volatility,
    t: Time,
}

impl KnockIn {
    /// Haug's `w`: the average over `[L, U]` of the knock-in values.
    fn value(&self) -> Real {
        let variance = self.vol * self.vol;
        let q = self.dividend_yield;
        let mut r = self.risk_free_rate;
        for singularity in [0.0, -variance] {
            if (r - q - singularity).abs() < SINGULARITY_WIDTH {
                r = q + singularity + SINGULARITY_SHIFT;
            }
        }
        let mu = (r - q) / variance + 0.5;
        let stock = self.spot * (-q * self.t).exp() * self.integral(mu + 0.5);
        let bond = self.strike * (-r * self.t).exp() * self.integral(mu - 0.5);
        self.option_type.sign() * (stock - bond) / (self.hi - self.lo)
    }

    /// The integral of `(H / S)^(2 n - 1) N(η y(H))` over the range: `n` is
    /// `μ + 1/2` in the stock's measure and `μ - 1/2` in the bond's.
    fn integral(&self, n: Real) -> Real {
        let cum = CumulativeNormalDistribution::standard();
        let eta = self.option_type.sign();
        let sd = self.vol * self.t.sqrt();
        let log_strike = (self.strike / self.spot).ln();
        // (X / S)^n exp(-σ² T n (n - 1) / 2)
        let strike_power = (n * log_strike - 0.5 * sd * sd * n * (n - 1.0)).exp();
        let at = |barrier: Real| {
            let log_barrier = (barrier / self.spot).ln();
            let x = (2.0 * log_barrier - log_strike) / sd;
            times(
                (2.0 * n * log_barrier).exp(),
                cum.value(eta * (x + (n - 0.5) * sd)),
            ) - times(strike_power, cum.value(eta * (x - 0.5 * sd)))
        };
        self.spot * (at(self.hi) - at(self.lo)) / (2.0 * n)
    }
}

impl PricingEngine<SoftBarrierOption> for AnalyticSoftBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &SoftBarrierOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = &self.process;
        let maturity = option.exercise().last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let option_type = option.payoff().option_type();
        let strike = option.payoff().strike();
        let (lo, hi) = (option.barrier_lo(), option.barrier_hi());
        let barrier_type = option.barrier_type();
        let spot = process.state_variable().value()?;
        let t = process.time(maturity)?;
        ql_require!(spot > 0.0, "spot price must be > 0");
        ql_require!(t > 0.0, "option must have time to maturity > 0");
        let vol = process
            .black_volatility()
            .black_vol_time(t, strike, false)?;
        ql_require!(vol > 0.0, "volatility must be > 0");
        let risk_free_rate = zero_rate(process.risk_free_rate().as_ref(), t)?;
        let dividend_yield = zero_rate(process.dividend_yield().as_ref(), t)?;
        ql_require!(
            (-0.05..=1.0).contains(&risk_free_rate),
            "interest rate must be between -5% and 100%"
        );
        ql_require!(
            (-0.1..=1.0).contains(&dividend_yield),
            "dividend yield must be between -10% and 100%"
        );

        let vanilla = || -> Result<Real> {
            let risk_free_discount = process.risk_free_rate().discount_time(t, false)?;
            let dividend_discount = process.dividend_yield().discount_time(t, false)?;
            let forward = spot * dividend_discount / risk_free_discount;
            let std_dev = vol * t.sqrt();
            Ok(
                BlackCalculator::new(option_type, strike, forward, std_dev, risk_free_discount)?
                    .value()
                    .max(0.0),
            )
        };

        let beyond = if barrier_type.is_down() {
            spot <= lo
        } else {
            spot >= hi
        };
        let value = if beyond {
            if barrier_type.is_knock_in() {
                vanilla()?
            } else {
                0.0
            }
        } else if hi - lo < MIN_WIDTH {
            let hard = BarrierOption::new(
                barrier_type,
                hi,
                0.0,
                option.payoff(),
                option.exercise().clone(),
            );
            AnalyticBarrierEngine::new(Arc::clone(process))
                .calculate(&hard)?
                .value
                .max(0.0)
        } else {
            ql_require!(
                spot <= lo || spot >= hi,
                "the spot is inside the soft-barrier range"
            );
            let applies = match option_type {
                OptionType::Call => barrier_type.is_down() && hi <= strike,
                OptionType::Put => !barrier_type.is_down() && lo >= strike,
            };
            ql_require!(
                applies,
                "the soft-barrier formula needs a call with a down barrier not above the \
                 strike, or a put with an up barrier not below it"
            );
            let knock_in = KnockIn {
                option_type,
                spot,
                strike,
                lo,
                hi,
                risk_free_rate,
                dividend_yield,
                vol,
                t,
            }
            .value();
            if barrier_type.is_knock_in() {
                knock_in
            } else {
                vanilla()? - knock_in
            }
        };
        Ok(OptionResults::from_value(value))
    }
}
