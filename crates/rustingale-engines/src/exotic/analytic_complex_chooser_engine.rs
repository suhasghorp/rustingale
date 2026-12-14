//! Analytic engine for complex chooser options
//! (`ql/pricingengines/exotic/analyticcomplexchooserengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, OptionType, Real, Result, Time, ql_require};
use rustingale_instruments::{ComplexChooserOption, OptionResults, PricingEngine};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionDr78 as Bivariate;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Frequency;

use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// The most Newton steps for the critical spot; C++ has no limit.
const MAX_ITERATIONS: usize = 100;

/// Prices complex chooser options in closed form
/// (`QuantLib::AnalyticComplexChooserEngine`; Rubinstein, 1991; Haug,
/// *Option Pricing Formulas*, section 2.7.2).
///
/// As in C++, Haug's times to the call's and the put's expiries are taken
/// from the choosing date, not from today: the price is Haug's for options
/// expiring that much later. C++'s test sets its dates to match. The
/// critical spot, where call and put are worth the same on the choosing
/// date, is found by Newton's method to 0.001, as in C++, but within 100
/// steps. The volatility is the Black volatility at the call's strike; the
/// rates are continuous zero rates. Only the value is given.
///
/// An option whose call and put both expire before the risk-free curve's
/// reference date is expired and worth nothing; one whose choosing date is
/// not after it is an error (C++'s formula gives NaN).
#[derive(Debug, Clone)]
pub struct AnalyticComplexChooserEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticComplexChooserEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// C++'s market helpers, for one option.
struct Market<'a> {
    process: &'a GeneralizedBlackScholesProcess,
    option: &'a ComplexChooserOption,
}

impl Market<'_> {
    fn volatility(&self, t: Time) -> Result<Real> {
        self.process
            .black_volatility()
            .black_vol_time(t, self.option.strike_call(), false)
    }

    fn risk_free_rate(&self, t: Time) -> Result<Real> {
        Ok(self
            .process
            .risk_free_rate()
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate())
    }

    fn dividend_yield(&self, t: Time) -> Result<Real> {
        Ok(self
            .process
            .dividend_yield()
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate())
    }

    fn carry(&self, t: Time) -> Result<Real> {
        Ok(self.risk_free_rate(t)? - self.dividend_yield(t)?)
    }

    /// The call's (or put's) Black-Scholes value and delta at `spot` over
    /// `t` (C++'s `bsCalculator`).
    fn black_scholes(&self, spot: Real, option_type: OptionType, t: Time) -> Result<(Real, Real)> {
        let strike = match option_type {
            OptionType::Call => self.option.strike_call(),
            OptionType::Put => self.option.strike_put(),
        };
        let std_dev = self.volatility(t)? * t.sqrt();
        let growth = self.process.dividend_yield().discount_time(t, false)?;
        let discount = self.process.risk_free_rate().discount_time(t, false)?;
        let bs = BlackCalculator::new(
            option_type,
            strike,
            spot * growth / discount,
            std_dev,
            discount,
        )?;
        Ok((bs.value(), bs.delta(spot)?))
    }

    /// The spot at which call and put are worth the same on the choosing
    /// date (C++'s `criticalValue`): Newton's method from today's spot.
    fn critical_value(&self, spot: Real, call_time: Time, put_time: Time) -> Result<Real> {
        newton(spot, |s| {
            let (call, call_delta) = self.black_scholes(s, OptionType::Call, call_time)?;
            let (put, put_delta) = self.black_scholes(s, OptionType::Put, put_time)?;
            Ok((call - put, call_delta - put_delta))
        })
    }
}

/// C++'s Newton loop: from `x`, steps `x -= y / y'` with `(y, y')` from
/// `f` until `|y| <= 0.001`, failing after [`MAX_ITERATIONS`] steps.
fn newton(mut x: Real, f: impl Fn(Real) -> Result<(Real, Real)>) -> Result<Real> {
    let epsilon = 0.001;
    let (mut y, mut dy) = f(x)?;
    let mut iterations = 0;
    while y.abs() > epsilon {
        ql_require!(
            iterations < MAX_ITERATIONS,
            "critical spot not found in {MAX_ITERATIONS} Newton steps"
        );
        x -= y / dy;
        (y, dy) = f(x)?;
        iterations += 1;
    }
    Ok(x)
}

impl PricingEngine<ComplexChooserOption> for AnalyticComplexChooserEngine {
    type Results = OptionResults;

    #[expect(clippy::many_single_char_names, reason = "Haug's notation, as in C++")]
    fn calculate(&self, option: &ComplexChooserOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let call_date = option.exercise_call().last_date()?;
        let put_date = option.exercise_put().last_date()?;
        if call_date.max(put_date) < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let market = Market { process, option };
        let s = process.x0();
        let xc = option.strike_call();
        let xp = option.strike_put();
        let t = process.time(option.choosing_date())?;
        ql_require!(
            t > 0.0,
            "choosing date earlier than or equal to evaluation date"
        );
        let call_maturity = process.time(call_date)?;
        let put_maturity = process.time(put_date)?;
        let tc = call_maturity - t;
        let tp = put_maturity - t;

        // C++'s "TC-T": the call's and put's maturities less twice the
        // choosing time
        let i = market.critical_value(s, call_maturity - 2.0 * t, put_maturity - 2.0 * t)?;

        let mut b = market.carry(t)?;
        let mut v = market.volatility(t)?;
        let d1 = ((s / i).ln() + (b + v.powi(2) / 2.0) * t) / (v * t.sqrt());
        let d2 = d1 - v * t.sqrt();

        b = market.carry(t + tc)?;
        v = market.volatility(tc)?;
        let y1 = ((s / xc).ln() + (b + v.powi(2) / 2.0) * tc) / (v * tc.sqrt());

        b = market.carry(t + tp)?;
        v = market.volatility(tp)?;
        let y2 = ((s / xp).ln() + (b + v.powi(2) / 2.0) * tp) / (v * tp.sqrt());

        // as C++, `v` is the put's volatility from here on
        let rho1 = Bivariate::new((t / tc).sqrt())?;
        let rho2 = Bivariate::new((t / tp).sqrt())?;
        b = market.carry(t + tc)?;
        let mut r = market.risk_free_rate(t + tc)?;
        let mut value = s * ((b - r) * tc).exp() * rho1.value(d1, y1)
            - xc * (-r * tc).exp() * rho1.value(d2, y1 - v * tc.sqrt());
        b = market.carry(t + tp)?;
        r = market.risk_free_rate(t + tp)?;
        value -= s * ((b - r) * tp).exp() * rho2.value(-d1, -y2);
        value += xp * (-r * tp).exp() * rho2.value(-d2, -y2 + v * tp.sqrt());
        Ok(OptionResults::from_value(value))
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_ITERATIONS, newton};

    #[test]
    fn newton_stops() {
        // a root within tolerance at the start: no step
        assert_eq!(newton(2.0, |x| Ok((x - 2.0005, 1.0))).unwrap(), 2.0);
        // exactly at the tolerance: no step either
        assert_eq!(newton(5.0, |_| Ok((0.001, 1.0))).unwrap(), 5.0);
        // one step to the root of a line
        assert_eq!(newton(0.0, |x| Ok((x - 3.0, 1.0))).unwrap(), 3.0);
        // y = x² - 4 from 3: 2.1667, 2.0064, 2.00001 (y = 4e-5 < 0.001)
        let root = newton(3.0, |x| Ok((x * x - 4.0, 2.0 * x))).unwrap();
        assert!((root - 2.0).abs() < 1e-4, "{root}");
        // x² + 1 has no root: C++ would loop for ever
        let err = newton(3.0, |x| Ok((x * x + 1.0, 2.0 * x))).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("{MAX_ITERATIONS} Newton steps")),
            "{err}"
        );
    }
}
