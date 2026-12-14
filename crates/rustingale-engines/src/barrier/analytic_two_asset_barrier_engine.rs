//! Analytic engine for two-asset barrier options
//! (`ql/pricingengines/barrier/analytictwoassetbarrierengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, TwoAssetBarrierOption};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionDr78 as Bivariate;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_barrier_engine::times;
use super::zero_rate;
use crate::black_calculator::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices European options on one asset with a barrier on another, in closed
/// form (`QuantLib::AnalyticTwoAssetBarrierEngine`; Heynen and Kat, 1994, as
/// in Haug, *Option Pricing Formulas*). Only the value is given.
///
/// As in C++, the risk-free curve and the time are the first process's, and
/// both volatilities are read at the strike, which only matters with a
/// smile.
///
/// Deviation: a knock-in is the vanilla option less the knock-out, and C++
/// leaves the first asset's dividends out of that vanilla option. Here a
/// knock-in and its knock-out always add up to the vanilla option.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose exercise date is before it is expired and worth nothing. One that
/// expires today is an error (C++ gives NaN or infinities).
#[derive(Debug, Clone)]
pub struct AnalyticTwoAssetBarrierEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    correlation: Real,
}

impl AnalyticTwoAssetBarrierEngine {
    /// Engine on the process of the asset the payoff is on, that of the
    /// asset the barrier is on, and their `correlation`.
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
    ) -> Self {
        Self {
            process1,
            process2,
            correlation,
        }
    }
}

impl PricingEngine<TwoAssetBarrierOption> for AnalyticTwoAssetBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &TwoAssetBarrierOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let (p1, p2) = (&self.process1, &self.process2);
        let maturity = option.exercise().last_date()?;
        if maturity < p1.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let (strike, barrier) = (option.payoff().strike(), option.barrier());
        let s1 = p1.state_variable().value()?;
        let s2 = p2.state_variable().value()?;
        ql_require!(s1 > 0.0 && s2 > 0.0, "negative or null underlying given");
        let barrier_type = option.barrier_type();
        ql_require!(!barrier_type.triggered(barrier, s2), "barrier touched");
        let t = p1.time(maturity)?;
        ql_require!(t > 0.0, "the option expires today");
        let vol1 = p1.black_volatility().black_vol_time(t, strike, false)?;
        let vol2 = p2.black_volatility().black_vol_time(t, strike, false)?;
        ql_require!(vol1 > 0.0 && vol2 > 0.0, "volatility must be positive");
        let r = zero_rate(p1.risk_free_rate().as_ref(), t)?;
        let q1 = zero_rate(p1.dividend_yield().as_ref(), t)?;
        let q2 = zero_rate(p2.dividend_yield().as_ref(), t)?;

        let rho = self.correlation;
        let option_type = option.payoff().option_type();
        let eta = option_type.sign();
        let phi = if barrier_type.is_down() { -1.0 } else { 1.0 };
        let bivariate = Bivariate::new(-eta * phi * rho)?;
        let (sd1, sd2) = (vol1 * t.sqrt(), vol2 * t.sqrt());
        let mu2 = r - q2 - 0.5 * vol2 * vol2;
        // the same drift in the first asset's measure
        let mu2_stock = mu2 + rho * vol1 * vol2;
        let log_barrier = (barrier / s2).ln();
        let reflection = 2.0 * log_barrier / sd2;
        let d1 = ((s1 / strike).ln() + (r - q1 + 0.5 * vol1 * vol1) * t) / sd1;
        // the probability, with the first asset in the money, that the
        // second never touches the barrier
        let survival = |d: Real, drift: Real| {
            let e = (log_barrier - drift * t) / sd2;
            bivariate.value(eta * d, phi * e)
                - times(
                    (2.0 * drift * log_barrier / (vol2 * vol2)).exp(),
                    bivariate.value(eta * (d + rho * reflection), phi * (e - reflection)),
                )
        };
        let (dividend_discount, risk_free_discount) = ((-q1 * t).exp(), (-r * t).exp());
        let knock_out = eta
            * (s1 * dividend_discount * survival(d1, mu2_stock)
                - strike * risk_free_discount * survival(d1 - sd1, mu2));
        let value = if barrier_type.is_knock_in() {
            let forward = s1 * dividend_discount / risk_free_discount;
            BlackCalculator::new(option_type, strike, forward, sd1, risk_free_discount)?.value()
                - knock_out
        } else {
            knock_out
        };
        Ok(OptionResults::from_value(value))
    }
}
