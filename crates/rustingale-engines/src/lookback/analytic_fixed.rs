//! Analytic engine for continuous fixed-strike lookback options
//! (`ql/pricingengines/lookback/analyticcontinuousfixedlookback.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{ContinuousFixedLookbackOption, OptionResults, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::Market;
use crate::vanilla::expired_results;

/// Prices continuous fixed-strike lookback options in closed form
/// (`QuantLib::AnalyticContinuousFixedLookbackEngine`; Conze and
/// Viswanathan, 1991; Haug, *Option Pricing Formulas*, section 2.9.2).
///
/// The volatility is the Black volatility at expiry and at the strike. A
/// call needs a non-negative strike, a put a positive one. Only the value is
/// given. As in C++, the formula divides by the cost of carry `r - q`, so it
/// needs one that is not zero. An option whose exercise date is before the
/// risk-free curve's reference date is expired and worth nothing.
/// One expiring today is an error, where C++'s formulas give NaN.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousFixedLookbackEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticContinuousFixedLookbackEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// C++'s `A(eta)` with `level` the prior extremum, and `B(eta)` with `level`
/// the strike: the two differ only in that level.
fn lookback(m: &Market, level: Real, eta: Real) -> Real {
    let lambda = m.lambda();
    let ss = m.spot / level;
    let sd = m.std_dev;
    let d1 = m.d1(level);
    let n1 = m.n(eta * d1);
    let n2 = m.n(eta * (d1 - sd));
    let n3 = m.n(eta * (d1 - lambda * sd));
    let n4 = m.n(eta * d1);
    let pow_ss = ss.powf(-lambda);
    eta * (m.spot * m.dividend_discount * n1
        - level * m.risk_free_discount * n2
        - m.spot
            * m.risk_free_discount
            * (pow_ss * n3 - m.dividend_discount * n4 / m.risk_free_discount)
            / lambda)
}

impl PricingEngine<ContinuousFixedLookbackOption> for AnalyticContinuousFixedLookbackEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousFixedLookbackOption) -> Result<OptionResults> {
        let payoff = option.payoff();
        let strike = payoff.strike();
        let minmax = option.minmax();
        let Some(market) = Market::new(&self.process, option.exercise().last_date()?, strike)?
        else {
            return Ok(expired_results());
        };
        let value = match payoff.option_type() {
            OptionType::Call => {
                ql_require!(strike >= 0.0, "Strike must be positive or null");
                if strike <= minmax {
                    // the strike is already exceeded: its excess is certain
                    lookback(&market, minmax, 1.0) + market.risk_free_discount * (minmax - strike)
                } else {
                    lookback(&market, strike, 1.0)
                }
            }
            OptionType::Put => {
                ql_require!(strike > 0.0, "Strike must be positive");
                if strike >= minmax {
                    lookback(&market, minmax, -1.0) - market.risk_free_discount * (minmax - strike)
                } else {
                    lookback(&market, strike, -1.0)
                }
            }
        };
        Ok(OptionResults::from_value(value))
    }
}
