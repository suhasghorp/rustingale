//! Analytic engine for cliquet options
//! (`ql/pricingengines/cliquet/analyticcliquetengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Result, StrikedTypePayoff};
use rustingale_instruments::{CliquetOption, OptionResults, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Frequency;

use super::Schedule;
use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices cliquet options as a sum of forward-starting Black-Scholes
/// options (`QuantLib::AnalyticCliquetEngine`; Haug, p. 37).
///
/// Each period from a reset date to the next (the last ending at expiry) is
/// an option struck at the moneyness times its starting spot, weighted by
/// the dividend discount to its start; the time from today to the first
/// reset date is not a period. A forward-starting option scales with its
/// starting spot, so each period is valued at today's spot, struck at the
/// moneyness times today's spot, where the volatility is read. As in C++,
/// theta sums the dividend yield's forward rates, measured in the risk-free
/// day counter, times each period's value. Value, delta,
/// gamma (zero), theta, rho, dividend rho and vega are given. An option
/// whose exercise date is before the risk-free curve's reference date is
/// expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticCliquetEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticCliquetEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<CliquetOption> for AnalyticCliquetEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &CliquetOption) -> Result<OptionResults> {
        let process = &self.process;
        let Some(market) = Schedule::new(process, option)? else {
            return Ok(expired_results());
        };
        let underlying = market.spot;
        let moneyness = market.moneyness();
        let strike = underlying * moneyness;
        let option_type = market.payoff.option_type();
        let risk_free = process.risk_free_rate();
        let dividend = process.dividend_yield();
        let volatility = process.black_volatility();
        let rfdc = risk_free.day_counter();
        let divdc = dividend.day_counter();
        let voldc = volatility.day_counter();

        let (mut value, mut delta, mut theta, mut rho, mut dividend_rho, mut vega) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for &(start, end) in &market.periods {
            let weight = dividend.discount(start, false)?;
            let discount = risk_free.discount(end, false)? / risk_free.discount(start, false)?;
            let q_discount = dividend.discount(end, false)? / dividend.discount(start, false)?;
            let forward = underlying * q_discount / discount;
            let variance = volatility.black_forward_variance(start, end, strike, false)?;
            let black =
                BlackCalculator::new(option_type, strike, forward, variance.sqrt(), discount)?;
            value += weight * black.value();
            delta += weight * (black.delta(underlying)? + moneyness * discount * black.beta());
            theta += dividend
                .forward_rate(
                    start,
                    end,
                    rfdc,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    false,
                )?
                .rate()
                * weight
                * black.value();
            rho += weight * black.rho(rfdc.year_fraction(start, end))?;
            let t = divdc.year_fraction(dividend.reference_date(), start);
            dividend_rho +=
                weight * (black.dividend_rho(divdc.year_fraction(start, end))? - t * black.value());
            vega += weight * black.vega(voldc.year_fraction(start, end))?;
        }
        Ok(OptionResults {
            delta: Some(delta),
            gamma: Some(0.0),
            theta: Some(theta),
            rho: Some(rho),
            dividend_rho: Some(dividend_rho),
            vega: Some(vega),
            ..OptionResults::from_value(value)
        })
    }
}
