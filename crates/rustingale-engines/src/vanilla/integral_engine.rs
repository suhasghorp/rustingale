//! Integral engine for European options
//! (`ql/pricingengines/vanilla/integralengine.{hpp,cpp}`).

use std::f64::consts::PI;
use std::sync::Arc;

use rustingale_core::{Payoff, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::integrals::{Integrator, SegmentIntegral};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;

/// Prices European options by integrating the payoff against the lognormal
/// terminal density (`QuantLib::IntegralEngine`).
///
/// The integral over `ln(S_T / S_0)` runs across ten standard deviations around
/// the drift with a 5000-interval segment (trapezoid) rule. Only the value is
/// provided.
#[derive(Debug, Clone)]
pub struct IntegralEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl IntegralEngine {
    /// Engine for `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<VanillaOption> for IntegralEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = exercise.last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();
        let variance =
            process
                .black_volatility()
                .black_variance(maturity, payoff.strike(), false)?;
        ql_require!(
            variance.is_finite() && variance >= 0.0,
            "negative or non-finite variance: {variance}"
        );
        let dividend_discount = process.dividend_yield().discount(maturity, false)?;
        let risk_free_discount = risk_free.discount(maturity, false)?;
        let s0 = process.state_variable().value()?;
        if variance == 0.0 {
            let forward = s0 * dividend_discount / risk_free_discount;
            return Ok(OptionResults::from_value(
                risk_free_discount * payoff.value(forward),
            ));
        }
        let drift = (dividend_discount / risk_free_discount).ln() - 0.5 * variance;

        let integrand = |x: f64| {
            payoff.value(s0 * x.exp()) * (-(x - drift) * (x - drift) / (2.0 * variance)).exp()
        };
        let infinity = 10.0 * variance.sqrt();
        let integral = SegmentIntegral::new(5000)?.integrate(
            &integrand,
            drift - infinity,
            drift + infinity,
        )?;
        Ok(OptionResults::from_value(
            risk_free_discount / (2.0 * PI * variance).sqrt() * integral,
        ))
    }
}
