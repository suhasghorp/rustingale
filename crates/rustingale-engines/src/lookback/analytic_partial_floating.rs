//! Analytic engine for continuous partial-time floating-strike lookback
//! options
//! (`ql/pricingengines/lookback/analyticcontinuouspartialfloatinglookback.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, Time};
use rustingale_instruments::{
    ContinuousPartialFloatingLookbackOption, OptionResults, PricingEngine,
};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionWe04DP as Bivariate;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::Market;
use crate::vanilla::expired_results;

/// Prices continuous partial-time floating-strike lookback options in
/// closed form (`QuantLib::AnalyticContinuousPartialFloatingLookbackEngine`;
/// Heynen and Kat, 1994; Haug, *Option Pricing Formulas*, 2nd edition,
/// section 4.15.3).
///
/// The volatility is the Black volatility at expiry and at the prior
/// extremum. When the lookback period ends at expiry the formula reduces to
/// a simpler one, as in C++. Only the value is given. The formula divides by
/// the cost of carry `r - q`, so it needs one that is not zero, and by the
/// square root of the time to the end of the lookback period, so that must
/// be after today. An option whose exercise date is before the risk-free
/// curve's reference date is expired and worth nothing.
/// One expiring today is an error, where C++'s formulas give NaN.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousPartialFloatingLookbackEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticContinuousPartialFloatingLookbackEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// C++'s `A(eta)`, with `t1` the time to the end of the lookback period.
fn value(m: &Market, minmax: Real, lambda: Real, t1: Time, eta: Real) -> Result<Real> {
    let t = m.residual_time;
    #[expect(
        clippy::float_cmp,
        reason = "C++ switches formulas on exactly equal times"
    )]
    let full_lookback_period = t1 == t;
    let carry = m.carry();
    let vol = m.volatility;
    let x = m.lambda();
    let s = m.spot / minmax;
    let sd = m.std_dev;

    let ls = s.ln();
    let d1 = m.d1(minmax);
    let d2 = d1 - sd;

    let (e1, e2) = if full_lookback_period {
        (0.0, 0.0)
    } else {
        let e1 = (carry + vol * vol / 2.0) * (t - t1) / (vol * (t - t1).sqrt());
        (e1, e1 - vol * (t - t1).sqrt())
    };

    let f1 = (ls + (carry + vol * vol / 2.0) * t1) / (vol * t1.sqrt());
    let f2 = f1 - vol * t1.sqrt();

    let l1 = lambda.ln() / vol;
    let g1 = l1 / t.sqrt();

    let n1 = m.n(eta * (d1 - g1));
    let n2 = m.n(eta * (d2 - g1));

    // C++ builds all three bivariate distributions on both branches; the
    // full lookback period uses only the first
    let rho1 = if full_lookback_period {
        1.0
    } else {
        (t1 / t).sqrt()
    };
    let n3 = Bivariate::new(rho1)?.value(
        eta * (-f1 + 2.0 * carry * t1.sqrt() / vol),
        eta * (-d1 + x * sd - g1),
    );
    let (n4, n5, n6, n7) = if full_lookback_period {
        (m.n(-eta * (d1 + g1)), 0.0, 0.0, 0.0)
    } else {
        let cnbn2 = Bivariate::new(-(1.0 - t1 / t).sqrt())?;
        let cnbn3 = Bivariate::new(-(t1 / t).sqrt())?;
        let g2 = l1 / (t - t1).sqrt();
        (
            cnbn2.value(-eta * (d1 + g1), eta * (e1 + g2)),
            cnbn2.value(-eta * (d1 - g1), eta * (e1 - g2)),
            cnbn3.value(eta * -f2, eta * (d2 - g1)),
            m.n(eta * (e2 - g2)),
        )
    };

    let n8 = m.n(-eta * f1);
    let pow_s = s.powf(-x);
    let pow_l = lambda.powf(x);

    let spot = m.spot;
    let (rd, qd) = (m.risk_free_discount, m.dividend_discount);
    let common = spot * qd * n1 - lambda * minmax * rd * n2
        + spot * rd * lambda / x * (pow_s * n3 - qd / rd * pow_l * n4);
    Ok(if full_lookback_period {
        // C++'s simpler calculation
        eta * common
    } else {
        eta * (common + spot * qd * n5 + rd * lambda * minmax * n6
            - (-carry * (t - t1)).exp()
                * qd
                * (1.0 + 0.5 * vol * vol / carry)
                * lambda
                * spot
                * n7
                * n8)
    })
}

impl PricingEngine<ContinuousPartialFloatingLookbackOption>
    for AnalyticContinuousPartialFloatingLookbackEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousPartialFloatingLookbackOption) -> Result<OptionResults> {
        let minmax = option.minmax();
        let Some(market) = Market::new(&self.process, option.exercise().last_date()?, minmax)?
        else {
            return Ok(expired_results());
        };
        let t1 = self.process.time(option.lookback_period_end())?;
        let eta = match option.option_type() {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        Ok(OptionResults::from_value(value(
            &market,
            minmax,
            option.lambda(),
            t1,
            eta,
        )?))
    }
}
