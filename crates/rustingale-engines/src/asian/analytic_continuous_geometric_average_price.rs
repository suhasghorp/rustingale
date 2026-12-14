//! Analytic engine for continuous geometric average-price Asian options
//! (`ql/pricingengines/asian/analytic_cont_geom_av_price.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Result, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::{year_fraction, zero_rate};
use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices European options on the continuous geometric average of the
/// underlying from today to expiry with a Black formula
/// (`QuantLib::AnalyticContinuousGeometricAveragePriceAsianEngine`; Haug,
/// *Option Pricing Formulas*, 2nd ed., p. 96, after Kemna and Vorst).
///
/// The average is lognormal with a third of the variance and an adjusted
/// dividend yield `(r + q + σ²/6) / 2`. Gives the value, delta, gamma,
/// theta (if the Black calculator has one), vega, rho and dividend rho.
/// Seasoned options are an error, as in C++.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousGeometricAveragePriceAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticContinuousGeometricAveragePriceAsianEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<ContinuousAveragingAsianOption>
    for AnalyticContinuousGeometricAveragePriceAsianEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let exercise = option.exercise().last_date()?;
        if exercise < risk_free.reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            option.average_type() == AverageType::Geometric,
            "not a geometric average option"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        ql_require!(
            option.start_date().is_none(),
            "seasoned continuous geometric Asian options not yet supported - requires adjustment \
             of forward price and variance based on accumulated geometric average. This feature \
             needs mathematical review and implementation."
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();

        let black_vol = process.black_volatility();
        let dividends = process.dividend_yield();
        let volatility = black_vol.black_vol(exercise, strike, false)?;
        let variance = black_vol.black_variance(exercise, strike, false)?;
        let risk_free_discount = risk_free.discount(exercise, false)?;

        let dividend_yield = 0.5
            * (zero_rate(risk_free.as_ref(), exercise)?
                + zero_rate(dividends.as_ref(), exercise)?
                + volatility * volatility / 6.0);
        let t_q = year_fraction(dividends.as_ref(), exercise);
        let dividend_discount = (-dividend_yield * t_q).exp();

        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let forward = spot * dividend_discount / risk_free_discount;

        let black = BlackCalculator::with_payoff(
            option.payoff(),
            forward,
            (variance / 3.0).sqrt(),
            risk_free_discount,
        )?;
        let dividend_rho = black.dividend_rho(t_q)?;
        let t_r = year_fraction(risk_free.as_ref(), exercise);
        let t_v = year_fraction(black_vol.as_ref(), exercise);
        Ok(OptionResults {
            delta: Some(black.delta(spot)?),
            gamma: Some(black.gamma(spot)?),
            dividend_rho: Some(dividend_rho / 2.0),
            rho: Some(black.rho(t_r)? + 0.5 * dividend_rho),
            vega: Some(black.vega(t_v)? / 3.0_f64.sqrt() + dividend_rho * volatility / 6.0),
            // C++ leaves theta unset when the calculator cannot give one
            theta: black.theta(spot, t_v).ok(),
            ..OptionResults::from_value(black.value())
        })
    }
}
