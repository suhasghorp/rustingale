//! Analytic engine for performance options
//! (`ql/pricingengines/cliquet/analyticperformanceengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Result, StrikedTypePayoff};
use rustingale_instruments::{CliquetOption, OptionResults, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Frequency;

use super::Schedule;
use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices performance options: cliquets paying each period's return, not
/// its gain (`QuantLib::AnalyticPerformanceEngine`).
///
/// Each period from a reset date to the next (the last ending at expiry)
/// pays the moneyness payoff on the ratio of its final to its starting
/// spot, discounted to today; the time from today to the first reset date
/// is not a period. As in C++, the volatility is read at the moneyness
/// times today's spot, and theta sums the risk-free forward rates times
/// each period's value. Value, delta and gamma (both zero), theta, rho,
/// dividend rho and vega are given. An option whose exercise date is before
/// the risk-free curve's reference date is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticPerformanceEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticPerformanceEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<CliquetOption> for AnalyticPerformanceEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &CliquetOption) -> Result<OptionResults> {
        let process = &self.process;
        let Some(market) = Schedule::new(process, option)? else {
            return Ok(expired_results());
        };
        let moneyness = market.moneyness();
        let option_type = market.payoff.option_type();
        let risk_free = process.risk_free_rate();
        let dividend = process.dividend_yield();
        let volatility = process.black_volatility();
        let rfdc = risk_free.day_counter();
        let divdc = dividend.day_counter();
        let voldc = volatility.day_counter();

        let (mut value, mut theta, mut rho, mut dividend_rho, mut vega) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(start, end) in &market.periods {
            let discount = risk_free.discount(start, false)?;
            let r_discount = risk_free.discount(end, false)? / discount;
            let q_discount = dividend.discount(end, false)? / dividend.discount(start, false)?;
            let forward = (1.0 / moneyness) * q_discount / r_discount;
            let variance =
                volatility.black_forward_variance(start, end, market.spot * moneyness, false)?;
            let black =
                BlackCalculator::new(option_type, 1.0, forward, variance.sqrt(), r_discount)?;
            let weight = discount * moneyness;
            value += weight * black.value();
            theta += risk_free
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
            let t = rfdc.year_fraction(risk_free.reference_date(), start);
            rho += weight * (black.rho(rfdc.year_fraction(start, end))? - t * black.value());
            dividend_rho += weight * black.dividend_rho(divdc.year_fraction(start, end))?;
            vega += weight * black.vega(voldc.year_fraction(start, end))?;
        }
        Ok(OptionResults {
            delta: Some(0.0),
            gamma: Some(0.0),
            theta: Some(theta),
            rho: Some(rho),
            dividend_rho: Some(dividend_rho),
            vega: Some(vega),
            ..OptionResults::from_value(value)
        })
    }
}
