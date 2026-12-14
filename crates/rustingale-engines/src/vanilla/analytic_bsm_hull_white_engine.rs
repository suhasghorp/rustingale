//! Black-Scholes-Merton engine with a Hull-White short rate
//! (`ql/pricingengines/vanilla/analyticbsmhullwhiteengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, StrikedTypePayoff, Time, Volatility, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::interpolations::Extrapolator;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::HullWhite;
use rustingale_models::equity::AnalyticBsmHullWhitePricer;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{BlackVolTermStructure, VolatilityTermStructure};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};

use super::analytic_european_engine::AnalyticEuropeanEngine;

/// European options on a Black-Scholes-Merton equity with a Hull-White short
/// rate correlated by `equity_short_rate_correlation`
/// (`QuantLib::AnalyticBSMHullWhiteEngine`; Brigo & Mercurio).
///
/// The stochastic rate adds a variance offset to the Black variance; the
/// option is priced by [`AnalyticEuropeanEngine`] on the volatility surface
/// shifted by it, which gives the Greeks too. Delta and gamma are exact;
/// vega, theta and rho treat the offset as fixed, as in C++.
#[derive(Debug, Clone)]
pub struct AnalyticBsmHullWhiteEngine {
    pricer: AnalyticBsmHullWhitePricer,
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticBsmHullWhiteEngine {
    /// Engine for `process` with short-rate `model`.
    pub fn new(
        equity_short_rate_correlation: Real,
        process: Arc<GeneralizedBlackScholesProcess>,
        model: Arc<HullWhite>,
    ) -> Self {
        Self {
            pricer: AnalyticBsmHullWhitePricer::new(
                equity_short_rate_correlation,
                Arc::clone(&process),
                model,
            ),
            process,
        }
    }
}

impl PricingEngine<VanillaOption> for AnalyticBsmHullWhiteEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        ql_require!(process.x0() > 0.0, "negative or null underlying given");
        let maturity = option.exercise().last_date()?;
        let r_ts = process.risk_free_rate();
        let t = r_ts
            .day_counter()
            .year_fraction(r_ts.reference_date(), maturity);
        let eta =
            process
                .black_volatility()
                .black_vol(maturity, option.payoff().strike(), false)?;
        let shifted = ShiftedBlackVol {
            variance_offset: self.pricer.variance_offset(t, eta),
            vol_ts: Arc::clone(process.black_volatility()),
        };
        AnalyticEuropeanEngine::new(Arc::new(GeneralizedBlackScholesProcess::new(
            Arc::clone(process.state_variable()),
            Arc::clone(process.dividend_yield()),
            Arc::clone(r_ts),
            Arc::new(shifted),
        )))
        .calculate(option)
    }
}

/// `vol_ts` with `variance_offset` added to every Black variance (the C++
/// engine's private `ShiftedBlackVolTermStructure`).
struct ShiftedBlackVol {
    variance_offset: Real,
    vol_ts: Arc<dyn BlackVolTermStructure>,
}

impl Extrapolator for ShiftedBlackVol {
    fn enable_extrapolation(&mut self) {}

    fn disable_extrapolation(&mut self) {}

    fn allows_extrapolation(&self) -> bool {
        false
    }
}

impl TermStructure for ShiftedBlackVol {
    fn day_counter(&self) -> &DayCounter {
        self.vol_ts.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.vol_ts.reference_date()
    }

    fn max_date(&self) -> Date {
        self.vol_ts.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.vol_ts.calendar()
    }
}

impl VolatilityTermStructure for ShiftedBlackVol {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        self.vol_ts.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.vol_ts.max_strike()
    }
}

impl BlackVolTermStructure for ShiftedBlackVol {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        Ok(self.vol_ts.black_variance_time(t, strike, true)? + self.variance_offset)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let non_zero_maturity = if t == 0.0 { 0.00001 } else { t };
        let variance = self.black_variance_impl(non_zero_maturity, strike)?;
        // C++ takes the square root regardless
        ql_require!(variance >= 0.0, "negative shifted variance {variance}");
        Ok((variance / non_zero_maturity).sqrt())
    }
}
