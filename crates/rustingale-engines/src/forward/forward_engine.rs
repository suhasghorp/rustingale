//! Forward-start engines wrapping a vanilla engine
//! (`ql/pricingengines/forward/forwardengine.hpp`,
//! `forwardperformanceengine.hpp`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Compounding, PlainVanillaPayoff, Real, Result, ql_require};
use rustingale_instruments::{ForwardVanillaOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{BlackVolTermStructure, ImpliedVolTermStructure};
use rustingale_termstructures::yields::{ImpliedTermStructure, YieldTermStructure};
use rustingale_time::{Date, Frequency};

use crate::vanilla::AnalyticEuropeanEngine;

/// Builds the vanilla engine for a process (C++'s `Engine` template argument,
/// constructed from the forward process).
pub trait VanillaEngineFactory {
    /// The engine built.
    type Engine: PricingEngine<VanillaOption, Results = OptionResults>;

    /// Engine on `process`.
    ///
    /// # Errors
    /// Returns an error if the engine cannot be built on `process`.
    fn make(&self, process: Arc<GeneralizedBlackScholesProcess>) -> Result<Self::Engine>;
}

impl<F, E> VanillaEngineFactory for F
where
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> Result<E>,
    E: PricingEngine<VanillaOption, Results = OptionResults>,
{
    type Engine = E;

    fn make(&self, process: Arc<GeneralizedBlackScholesProcess>) -> Result<E> {
        self(process)
    }
}

/// The analytic European engine as a factory (the C++ tests'
/// `Engine<AnalyticEuropeanEngine>`).
pub type AnalyticEuropeanFactory =
    fn(Arc<GeneralizedBlackScholesProcess>) -> Result<AnalyticEuropeanEngine>;

#[expect(
    clippy::unnecessary_wraps,
    reason = "the factory signature; other engines' constructors fail"
)]
fn analytic_european(
    process: Arc<GeneralizedBlackScholesProcess>,
) -> Result<AnalyticEuropeanEngine> {
    Ok(AnalyticEuropeanEngine::new(process))
}

/// What the vanilla engine priced on the forward market, and the forward data.
struct Original {
    results: OptionResults,
    reset_date: Date,
    reset_time: Real,
    moneyness: Real,
}

/// Prices the option struck at `moneyness` times today's spot on a market seen
/// from the reset date (C++ `ForwardVanillaEngine::setup` and `calculate`).
///
/// The rates and the volatility are implied forward from the reset date. That
/// is right for time-dependent volatility, wrong for spot-dependent volatility.
fn original_results<F: VanillaEngineFactory>(
    process: &GeneralizedBlackScholesProcess,
    factory: &F,
    option: &ForwardVanillaOption,
) -> Result<Original> {
    let risk_free = process.risk_free_rate();
    let reset_date = option.reset_date();
    ql_require!(
        reset_date >= risk_free.reference_date(),
        "reset date in the past"
    );
    let spot = process.state_variable().value()?;
    ql_require!(spot > 0.0, "negative or null underlying given");
    let payoff = PlainVanillaPayoff::new(option.option_type(), option.moneyness() * spot);

    let dividend_yield: Arc<dyn YieldTermStructure> = Arc::new(ImpliedTermStructure::new(
        Arc::clone(process.dividend_yield()),
        reset_date,
    ));
    let risk_free_rate: Arc<dyn YieldTermStructure> =
        Arc::new(ImpliedTermStructure::new(Arc::clone(risk_free), reset_date));
    let black_volatility: Arc<dyn BlackVolTermStructure> = Arc::new(ImpliedVolTermStructure::new(
        Arc::clone(process.black_volatility()),
        reset_date,
    ));
    let forward_process = Arc::new(GeneralizedBlackScholesProcess::new(
        Arc::clone(process.state_variable()),
        dividend_yield,
        risk_free_rate,
        black_volatility,
    ));
    let engine = factory.make(forward_process)?;
    let results = engine.calculate(&VanillaOption::new(payoff, option.exercise().clone()))?;
    let reset_time = risk_free
        .day_counter()
        .year_fraction(risk_free.reference_date(), reset_date);
    Ok(Original {
        results,
        reset_date,
        reset_time,
        moneyness: option.moneyness(),
    })
}

/// Continuously compounded zero rate of `curve` to `date`.
fn zero_rate(curve: &Arc<dyn YieldTermStructure>, date: Date) -> Result<Real> {
    Ok(curve
        .zero_rate(
            date,
            curve.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

/// Prices forward-start options through a vanilla engine
/// (`QuantLib::ForwardVanillaEngine<Engine>`).
///
/// The option is worth the dividend discount to the reset date times a vanilla
/// option struck at the moneyness times today's spot, priced on the market
/// seen from the reset date. Delta needs the vanilla engine's delta and
/// strike sensitivity; vega, rho and dividend rho are given when the vanilla
/// engine gives them; gamma is 0.
pub struct ForwardVanillaEngine<F = AnalyticEuropeanFactory> {
    process: Arc<GeneralizedBlackScholesProcess>,
    factory: F,
}

impl<F> fmt::Debug for ForwardVanillaEngine<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForwardVanillaEngine")
            .field("process", &self.process)
            .finish_non_exhaustive()
    }
}

impl<F: Clone> Clone for ForwardVanillaEngine<F> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            factory: self.factory.clone(),
        }
    }
}

impl ForwardVanillaEngine {
    /// Forward engine over [`AnalyticEuropeanEngine`].
    pub fn analytic(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self::new(process, analytic_european)
    }
}

impl<F: VanillaEngineFactory> ForwardVanillaEngine<F> {
    /// Forward engine over the engines `factory` builds.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>, factory: F) -> Self {
        Self { process, factory }
    }
}

impl<F: VanillaEngineFactory> PricingEngine<ForwardVanillaOption> for ForwardVanillaEngine<F> {
    type Results = OptionResults;

    fn calculate(&self, option: &ForwardVanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let original = original_results(process, &self.factory, option)?;
        let orig = &original.results;
        let dividend_yield = process.dividend_yield();
        let disc_q = dividend_yield.discount(original.reset_date, false)?;

        let value = disc_q * orig.value;
        // the strike moves with the spot
        let delta = orig
            .delta
            .zip(orig.strike_sensitivity)
            .map(|(delta, strike_sensitivity)| {
                disc_q * (delta + original.moneyness * strike_sensitivity)
            });
        Ok(OptionResults {
            delta,
            gamma: Some(0.0),
            theta: Some(zero_rate(dividend_yield, original.reset_date)? * value),
            vega: orig.vega.map(|vega| disc_q * vega),
            rho: orig.rho.map(|rho| disc_q * rho),
            dividend_rho: orig
                .dividend_rho
                .map(|dividend_rho| -original.reset_time * value + disc_q * dividend_rho),
            ..OptionResults::from_value(value)
        })
    }
}

/// Prices forward-start performance options, paying the forward option's
/// payoff divided by the spot on the reset date, through a vanilla engine
/// (`QuantLib::ForwardPerformanceVanillaEngine<Engine>`).
///
/// The option is worth the risk-free discount to the reset date, over today's
/// spot, times the vanilla option of [`ForwardVanillaEngine`]. Delta and
/// gamma are 0; vega, rho and dividend rho are given when the vanilla engine
/// gives them.
pub struct ForwardPerformanceVanillaEngine<F = AnalyticEuropeanFactory> {
    process: Arc<GeneralizedBlackScholesProcess>,
    factory: F,
}

impl<F> fmt::Debug for ForwardPerformanceVanillaEngine<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForwardPerformanceVanillaEngine")
            .field("process", &self.process)
            .finish_non_exhaustive()
    }
}

impl<F: Clone> Clone for ForwardPerformanceVanillaEngine<F> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            factory: self.factory.clone(),
        }
    }
}

impl ForwardPerformanceVanillaEngine {
    /// Forward performance engine over [`AnalyticEuropeanEngine`].
    pub fn analytic(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self::new(process, analytic_european)
    }
}

impl<F: VanillaEngineFactory> ForwardPerformanceVanillaEngine<F> {
    /// Forward performance engine over the engines `factory` builds.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>, factory: F) -> Self {
        Self { process, factory }
    }
}

impl<F: VanillaEngineFactory> PricingEngine<ForwardVanillaOption>
    for ForwardPerformanceVanillaEngine<F>
{
    type Results = OptionResults;

    fn calculate(&self, option: &ForwardVanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let original = original_results(process, &self.factory, option)?;
        let orig = &original.results;
        let risk_free = process.risk_free_rate();
        // it's a performance option
        let disc_r =
            risk_free.discount(original.reset_date, false)? / process.state_variable().value()?;

        let value = disc_r * orig.value;
        Ok(OptionResults {
            delta: Some(0.0),
            gamma: Some(0.0),
            theta: Some(zero_rate(risk_free, original.reset_date)? * value),
            vega: orig.vega.map(|vega| disc_r * vega),
            rho: orig
                .rho
                .map(|rho| -original.reset_time * value + disc_r * rho),
            dividend_rho: orig.dividend_rho.map(|dividend_rho| disc_r * dividend_rho),
            ..OptionResults::from_value(value)
        })
    }
}
