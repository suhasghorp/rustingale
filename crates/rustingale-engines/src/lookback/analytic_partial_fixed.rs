//! Analytic engine for continuous partial-time fixed-strike lookback
//! options
//! (`ql/pricingengines/lookback/analyticcontinuouspartialfixedlookback.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, StrikedTypePayoff, Time, ql_require};
use rustingale_instruments::{ContinuousPartialFixedLookbackOption, OptionResults, PricingEngine};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionWe04DP as Bivariate;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::Market;
use crate::vanilla::expired_results;

/// Prices continuous partial-time fixed-strike lookback options in closed
/// form (`QuantLib::AnalyticContinuousPartialFixedLookbackEngine`; Heynen
/// and Kat, 1994; Haug, *Option Pricing Formulas*, 2nd edition, section
/// 4.15.4).
///
/// The volatility is the Black volatility at expiry and at the strike. A
/// call needs a non-negative strike, a put a positive one. Only the value is
/// given. The formula divides by the cost of carry `r - q`, so it needs one
/// that is not zero, and by the square root of the time to the start of the
/// lookback period, so that must be after today. An option whose exercise
/// date is before the risk-free curve's reference date is expired and worth
/// nothing.
/// One expiring today is an error, where C++'s formulas give NaN.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousPartialFixedLookbackEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticContinuousPartialFixedLookbackEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// C++'s `A(eta)`, with `t1` the time to the start of the lookback period.
fn value(m: &Market, strike: Real, t1: Time, eta: Real) -> Result<Real> {
    let t = m.residual_time;
    #[expect(
        clippy::float_cmp,
        reason = "C++ switches formulas on exactly equal times"
    )]
    let different_start_of_lookback = t1 != t;
    let carry = m.carry();
    let vol = m.volatility;
    let x = m.lambda();
    let s = m.spot / strike;
    let ls = s.ln();
    let sd = m.std_dev;
    let d1 = m.d1(strike);
    let d2 = d1 - sd;

    let (e1, e2) = if different_start_of_lookback {
        let e1 = (carry + vol * vol / 2.0) * (t - t1) / (vol * (t - t1).sqrt());
        (e1, e1 - vol * (t - t1).sqrt())
    } else {
        (0.0, 0.0)
    };

    let f1 = (ls + (carry + vol * vol / 2.0) * t1) / (vol * t1.sqrt());
    let f2 = f1 - vol * t1.sqrt();

    let n1 = m.n(eta * d1);
    let n2 = m.n(eta * d2);

    let (cnbn1, cnbn2, cnbn3) = if different_start_of_lookback {
        (
            Bivariate::new(-(t1 / t).sqrt())?,
            Bivariate::new((1.0 - t1 / t).sqrt())?,
            Bivariate::new(-(1.0 - t1 / t).sqrt())?,
        )
    } else {
        (
            Bivariate::new(-1.0)?,
            Bivariate::new(0.0)?,
            Bivariate::new(0.0)?,
        )
    };

    let n3 = cnbn1.value(
        eta * (d1 - x * sd),
        eta * (-f1 + 2.0 * carry * t1.sqrt() / vol),
    );
    let n4 = cnbn2.value(eta * e1, eta * d1);
    let n5 = cnbn3.value(-eta * e1, eta * d1);
    let n6 = cnbn1.value(eta * f2, -eta * d2);
    let n7 = m.n(eta * f1);
    let n8 = m.n(-eta * e2);

    let pow_s = s.powf(-x);
    let carry_discount = (-carry * (t - t1)).exp();
    let spot = m.spot;
    let (rd, qd) = (m.risk_free_discount, m.dividend_discount);
    Ok(eta
        * (spot * qd * n1 - strike * rd * n2 + spot * rd / x * (-pow_s * n3 + qd / rd * n4)
            - spot * qd * n5
            - strike * rd * n6
            + carry_discount * qd * (1.0 - 0.5 * vol * vol / carry) * spot * n7 * n8))
}

impl PricingEngine<ContinuousPartialFixedLookbackOption>
    for AnalyticContinuousPartialFixedLookbackEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousPartialFixedLookbackOption) -> Result<OptionResults> {
        let payoff = option.payoff();
        let strike = payoff.strike();
        let Some(market) = Market::new(&self.process, option.exercise().last_date()?, strike)?
        else {
            return Ok(expired_results());
        };
        let eta = match payoff.option_type() {
            OptionType::Call => {
                ql_require!(strike >= 0.0, "Strike must be positive or null");
                1.0
            }
            OptionType::Put => {
                ql_require!(strike > 0.0, "Strike must be positive");
                -1.0
            }
        };
        let t1 = self.process.time(option.lookback_period_start())?;
        Ok(OptionResults::from_value(value(&market, strike, t1, eta)?))
    }
}
