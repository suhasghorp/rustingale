//! Lookback option engines (`ql/pricingengines/lookback/`).

mod analytic_fixed;
mod analytic_floating;
mod analytic_partial_fixed;
mod analytic_partial_floating;
mod mc_lookback_engine;

use std::sync::Arc;

use rustingale_core::{Compounding, Real, Result, Time, ql_require};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Date, Frequency};

pub use analytic_fixed::AnalyticContinuousFixedLookbackEngine;
pub use analytic_floating::AnalyticContinuousFloatingLookbackEngine;
pub use analytic_partial_fixed::AnalyticContinuousPartialFixedLookbackEngine;
pub use analytic_partial_floating::AnalyticContinuousPartialFloatingLookbackEngine;
pub use mc_lookback_engine::McLookbackEngine;

/// The market seen by the analytic lookback engines at the option's expiry:
/// the values of C++'s helper functions (`underlying()`, `residualTime()`,
/// `volatility()`, …).
struct Market {
    spot: Real,
    residual_time: Time,
    volatility: Real,
    std_dev: Real,
    risk_free_rate: Real,
    dividend_yield: Real,
    risk_free_discount: Real,
    dividend_discount: Real,
    f: CumulativeNormalDistribution,
}

impl Market {
    /// The market for an option expiring on `last_date`, with the Black
    /// volatility at `vol_strike`; `None` once the option has expired.
    ///
    /// As in C++, times, rates and discounts are on the risk-free curve's
    /// time axis and the rates are continuous zero rates to expiry. An
    /// option expiring today is an error, where C++'s formulas give NaN.
    fn new(
        process: &Arc<GeneralizedBlackScholesProcess>,
        last_date: Date,
        vol_strike: Real,
    ) -> Result<Option<Self>> {
        let risk_free = process.risk_free_rate();
        if last_date < risk_free.reference_date() {
            return Ok(None);
        }
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying");
        let dividends = process.dividend_yield();
        let t = process.time(last_date)?;
        // C++ divides by zero here and returns NaN
        ql_require!(
            t > 0.0,
            "the option expires today: the formulas need a positive time to expiry"
        );
        let volatility = process
            .black_volatility()
            .black_vol_time(t, vol_strike, false)?;
        let zero_rate = |curve: &dyn rustingale_termstructures::yields::YieldTermStructure| {
            Ok::<_, rustingale_core::QlError>(
                curve
                    .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, false)?
                    .rate(),
            )
        };
        Ok(Some(Self {
            spot,
            residual_time: t,
            volatility,
            std_dev: volatility * t.sqrt(),
            risk_free_rate: zero_rate(risk_free.as_ref())?,
            dividend_yield: zero_rate(dividends.as_ref())?,
            risk_free_discount: risk_free.discount_time(t, false)?,
            dividend_discount: dividends.discount_time(t, false)?,
            f: CumulativeNormalDistribution::standard(),
        }))
    }

    /// The cost of carry, `r - q`.
    fn carry(&self) -> Real {
        self.risk_free_rate - self.dividend_yield
    }

    /// `2 (r - q) / σ²`.
    fn lambda(&self) -> Real {
        2.0 * self.carry() / (self.volatility * self.volatility)
    }

    /// `N(x)`.
    fn n(&self, x: Real) -> Real {
        self.f.value(x)
    }

    /// The `d1` of the formulas for `S / level`.
    fn d1(&self, level: Real) -> Real {
        (self.spot / level).ln() / self.std_dev + f64::midpoint(self.lambda(), 1.0) * self.std_dev
    }
}
