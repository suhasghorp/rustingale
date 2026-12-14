//! Analytic engine for two-asset correlation options
//! (`ql/pricingengines/exotic/analytictwoassetcorrelationengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, TwoAssetCorrelationOption};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionDr78 as Bivariate;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::barrier::zero_rate;
use crate::vanilla::expired_results;

/// Prices European two-asset correlation options in closed form
/// (`QuantLib::AnalyticTwoAssetCorrelationEngine`; Zhang, 1995, as in Haug,
/// *Option Pricing Formulas*). Only the value is given.
///
/// As in C++, the risk-free curve is the first process's, the time is the
/// second's, and both volatilities are read at the first strike, which only
/// matters with a smile.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose exercise date is before it is expired and worth nothing. One that
/// expires today is an error (C++ gives NaN or infinities).
#[derive(Debug, Clone)]
pub struct AnalyticTwoAssetCorrelationEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    correlation: Real,
}

impl AnalyticTwoAssetCorrelationEngine {
    /// Engine on the first asset's `process1`, the second's `process2` and
    /// their `correlation`.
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

impl PricingEngine<TwoAssetCorrelationOption> for AnalyticTwoAssetCorrelationEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &TwoAssetCorrelationOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let (p1, p2) = (&self.process1, &self.process2);
        let maturity = option.exercise().last_date()?;
        if maturity < p1.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let (x1, x2) = (option.strike1(), option.strike2());
        let s1 = p1.state_variable().value()?;
        let s2 = p2.state_variable().value()?;
        ql_require!(s1 > 0.0 && s2 > 0.0, "negative or null underlying given");
        let t = p2.time(maturity)?;
        ql_require!(t > 0.0, "the option expires today");
        let vol1 = p1
            .black_volatility()
            .black_vol_time(p1.time(maturity)?, x1, false)?;
        let vol2 = p2.black_volatility().black_vol_time(t, x1, false)?;
        ql_require!(vol1 > 0.0 && vol2 > 0.0, "volatility must be positive");
        let r = zero_rate(p1.risk_free_rate().as_ref(), t)?;
        let q1 = zero_rate(p1.dividend_yield().as_ref(), t)?;
        let q2 = zero_rate(p2.dividend_yield().as_ref(), t)?;

        let rho = self.correlation;
        let bivariate = Bivariate::new(rho)?;
        let (sd1, sd2) = (vol1 * t.sqrt(), vol2 * t.sqrt());
        let y1 = ((s1 / x1).ln() + (r - q1 - 0.5 * vol1 * vol1) * t) / sd1;
        let y2 = ((s2 / x2).ln() + (r - q2 - 0.5 * vol2 * vol2) * t) / sd2;
        let w = option.option_type().sign();
        let value = w
            * (s2 * (-q2 * t).exp() * bivariate.value(w * (y2 + sd2), w * (y1 + rho * sd2))
                - x2 * (-r * t).exp() * bivariate.value(w * y2, w * y1));
        Ok(OptionResults::from_value(value))
    }
}
