//! Black-Scholes-Merton engine with a Vasicek short rate
//! (`ql/pricingengines/vanilla/analyticeuropeanvasicekengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{Integrator, SimpsonIntegral};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_models::{OneFactorAffineModel, Vasicek};
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;

/// Prices European options on an equity with a constant volatility and a
/// Vasicek short rate correlated with it
/// (`QuantLib::AnalyticBlackVasicekEngine`).
///
/// The rates are the Vasicek model's; the process's risk-free curve only
/// counts the time to maturity. Only the value is provided.
///
/// C++ reads the volatility at time 0 and leaves out the dividend yield;
/// here the volatility is that at maturity, and the dividends are taken off
/// the spot. C++ also prices any other payoff as a plain-vanilla one; here
/// that is an error.
#[derive(Debug, Clone)]
pub struct AnalyticBlackVasicekEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    model: Arc<Vasicek>,
    correlation: Real,
}

impl AnalyticBlackVasicekEngine {
    /// Engine for `process` with the short-rate `model`, whose shocks are
    /// correlated by `correlation`.
    pub const fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        model: Arc<Vasicek>,
        correlation: Real,
    ) -> Self {
        Self {
            process,
            model,
            correlation,
        }
    }
}

impl PricingEngine<VanillaOption> for AnalyticBlackVasicekEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument(
                "non plain vanilla payoff given".into(),
            ));
        };
        let process = self.process.as_ref();
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        let maturity = exercise.last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let term = process.risk_free_rate().time_from_reference(maturity);
        let strike = payoff.strike();
        let volatility = process
            .black_volatility()
            .black_vol(maturity, strike, false)?;
        let (speed, rate_volatility) = (self.model.a(), self.model.sigma());

        // the variance of the forward price of the equity
        let variance = SimpsonIntegral::new(1e-5, 1000)?.integrate(
            &|u| {
                let g = rate_volatility * (1.0 - (-speed * (term - u)).exp()) / speed;
                volatility * volatility + 2.0 * self.correlation * volatility * g + g * g
            },
            0.0,
            term,
        )?;
        let std_dev = variance.sqrt();
        let bond = self.model.discount_bond_rate(0.0, term, self.model.r0())?;
        let equity = spot * process.dividend_yield().discount(maturity, false)?;
        let moneyness = (equity / strike / bond).ln();

        let sign = payoff.option_type().sign();
        let normal = CumulativeNormalDistribution::standard();
        let n1 = normal.value(sign * ((moneyness + variance / 2.0) / std_dev));
        let n2 = normal.value(sign * ((moneyness - variance / 2.0) / std_dev));
        Ok(OptionResults::from_value(
            sign * (equity * n1 - bond * strike * n2),
        ))
    }
}
