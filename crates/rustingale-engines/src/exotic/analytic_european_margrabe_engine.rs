//! Analytic engine for European exchange options
//! (`ql/pricingengines/exotic/analyticeuropeanmargrabeengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_instruments::{MargrabeOption, MargrabeOptionResults, OptionResults, PricingEngine};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::expired_margrabe_results;

/// Prices European options to exchange one asset for another in closed form
/// (`QuantLib::AnalyticEuropeanMargrabeEngine`; Margrabe, 1978).
///
/// The two assets follow their own Black-Scholes processes, correlated by
/// `correlation`; the risk-free curve is the first process's. Each
/// volatility is the Black volatility at expiry and at its spot. The value
/// comes with `delta1`, `delta2`, `gamma1`, `gamma2`, theta, and a rho of
/// zero (the risk-free rate cancels out). An option whose exercise date is
/// before the risk-free curve's reference date is expired and worth
/// nothing.
#[derive(Debug, Clone)]
pub struct AnalyticEuropeanMargrabeEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    correlation: Real,
}

impl AnalyticEuropeanMargrabeEngine {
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

impl PricingEngine<MargrabeOption> for AnalyticEuropeanMargrabeEngine {
    type Results = MargrabeOptionResults;

    fn calculate(&self, option: &MargrabeOption) -> Result<MargrabeOptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let (p1, p2) = (&self.process1, &self.process2);
        let risk_free = p1.risk_free_rate();
        let maturity = exercise.last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_margrabe_results());
        }
        let quantity1 = Real::from(option.q1());
        let quantity2 = Real::from(option.q2());

        let s1 = p1.state_variable().value()?;
        let s2 = p2.state_variable().value()?;
        let variance1 = p1.black_volatility().black_variance(maturity, s1, false)?;
        let variance2 = p2.black_volatility().black_variance(maturity, s2, false)?;
        let risk_free_discount = risk_free.discount(maturity, false)?;
        let dividend_discount1 = p1.dividend_yield().discount(maturity, false)?;
        let dividend_discount2 = p2.dividend_yield().discount(maturity, false)?;
        let forward1 = s1 * dividend_discount1 / risk_free_discount;
        let forward2 = s2 * dividend_discount2 / risk_free_discount;

        let std_dev1 = variance1.sqrt();
        let std_dev2 = variance2.sqrt();
        let variance = variance1 + variance2 - 2.0 * self.correlation * std_dev1 * std_dev2;
        let std_dev = variance.sqrt();
        let d1 = ((quantity1 * forward1) / (quantity2 * forward2)).ln() / std_dev + 0.5 * std_dev;
        let d2 = d1 - std_dev;
        let cum = CumulativeNormalDistribution::standard();
        let norm = NormalDistribution::standard();
        let (cnd1, cnd2) = (cum.value(d1), cum.value(d2));
        let (nd1, nd2) = (norm.value(d1), norm.value(d2));
        let t = risk_free
            .day_counter()
            .year_fraction(risk_free.reference_date(), maturity);
        let sqt = t.sqrt();
        let q1 = -dividend_discount1.ln() / (sqt * sqt);
        let q2 = -dividend_discount2.ln() / (sqt * sqt);

        let value =
            risk_free_discount * (quantity1 * forward1 * cnd1 - quantity2 * forward2 * cnd2);
        let delta1 = risk_free_discount * (quantity1 * forward1 * cnd1) / s1;
        let delta2 = -risk_free_discount * (quantity2 * forward2 * cnd2) / s2;
        let gamma1 =
            (risk_free_discount * (quantity1 * forward1 * nd1) / s1) / (quantity1 * s1 * std_dev);
        let gamma2 =
            (-risk_free_discount * (quantity2 * forward2 * nd2) / s2) / (-quantity2 * s2 * std_dev);
        let vega = risk_free_discount * (quantity1 * forward1 * nd1) * sqt;
        let theta = -((std_dev * vega / sqt) / (2.0 * t)
            - (q1 * quantity1 * s1 * delta1)
            - (q2 * quantity2 * s2 * delta2));
        Ok(MargrabeOptionResults {
            results: OptionResults {
                theta: Some(theta),
                rho: Some(0.0),
                ..OptionResults::from_value(value)
            },
            delta1: Some(delta1),
            delta2: Some(delta2),
            gamma1: Some(gamma1),
            gamma2: Some(gamma2),
        })
    }
}
