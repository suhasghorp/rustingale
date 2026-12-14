//! Analytic engine for continuous floating-strike lookback options
//! (`ql/pricingengines/lookback/analyticcontinuousfloatinglookback.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result};
use rustingale_instruments::{ContinuousFloatingLookbackOption, OptionResults, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::Market;
use crate::vanilla::expired_results;

/// Prices continuous floating-strike lookback options in closed form
/// (`QuantLib::AnalyticContinuousFloatingLookbackEngine`; Goldman, Sosin and
/// Gatto, 1979; Haug, *Option Pricing Formulas*, section 2.9.1).
///
/// The volatility is the Black volatility at expiry and at the prior
/// extremum. Only the value is given. As in C++, the formula divides by the
/// cost of carry `r - q`, so it needs one that is not zero. An option whose
/// exercise date is before the risk-free curve's reference date is expired
/// and worth nothing.
/// One expiring today is an error, where C++'s formulas give NaN.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousFloatingLookbackEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticContinuousFloatingLookbackEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// C++'s `A(eta)`.
fn value(m: &Market, minmax: Real, eta: Real) -> Real {
    let lambda = m.lambda();
    let s = m.spot / minmax;
    let sd = m.std_dev;
    let d1 = m.d1(minmax);
    let n1 = m.n(eta * d1);
    let n2 = m.n(eta * (d1 - sd));
    let n3 = m.n(eta * (-d1 + lambda * sd));
    let n4 = m.n(eta * -d1);
    let pow_s = s.powf(-lambda);
    eta * ((m.spot * m.dividend_discount * n1 - minmax * m.risk_free_discount * n2)
        + (m.spot
            * m.risk_free_discount
            * (pow_s * n3 - m.dividend_discount * n4 / m.risk_free_discount)
            / lambda))
}

impl PricingEngine<ContinuousFloatingLookbackOption> for AnalyticContinuousFloatingLookbackEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousFloatingLookbackOption) -> Result<OptionResults> {
        let minmax = option.minmax();
        let Some(market) = Market::new(&self.process, option.exercise().last_date()?, minmax)?
        else {
            return Ok(expired_results());
        };
        let eta = match option.option_type() {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        Ok(OptionResults::from_value(value(&market, minmax, eta)))
    }
}
