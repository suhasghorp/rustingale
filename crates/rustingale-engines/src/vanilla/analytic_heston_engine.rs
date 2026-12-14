//! Engines on the Fourier and other semi-analytic pricers of European
//! options (`ql/pricingengines/vanilla/analytichestonengine.{hpp,cpp}` and
//! its relatives).

use std::sync::{Arc, RwLock};

use rustingale_core::{QlError, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::equity::{
    AnalyticBatesDetJumpPricer, AnalyticBatesDoubleExpDetJumpPricer, AnalyticBatesDoubleExpPricer,
    AnalyticBatesPricer, AnalyticGjrGarchPricer, AnalyticH1HwPricer, AnalyticHestonPricer,
    AnalyticPtdHestonPricer, CosHestonPricer, ExponentialFittingHestonPricer,
    HestonExpansionPricer, HestonModel, HestonOptionPricer,
};
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;

/// Prices European plain-vanilla options with a model's semi-analytic
/// pricer `P`. Only the value is provided.
///
/// The aliases below are QuantLib's engines; each is built from its pricer:
/// `BatesEngine::new(AnalyticBatesPricer::new(model, 144))`.
#[derive(Debug, Clone)]
pub struct EuropeanPricerEngine<P> {
    pricer: P,
}

impl<P: HestonOptionPricer> EuropeanPricerEngine<P> {
    /// Engine on `pricer`.
    pub const fn new(pricer: P) -> Self {
        Self { pricer }
    }

    /// The pricer.
    pub const fn pricer(&self) -> &P {
        &self.pricer
    }
}

impl<P: HestonOptionPricer> PricingEngine<VanillaOption> for EuropeanPricerEngine<P> {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        heston_european(&self.pricer, option)
    }
}

/// Bates model: Heston with log-normal jumps (`QuantLib::BatesEngine`).
pub type BatesEngine = EuropeanPricerEngine<AnalyticBatesPricer>;

/// Bates model with a deterministic jump intensity
/// (`QuantLib::BatesDetJumpEngine`).
pub type BatesDetJumpEngine = EuropeanPricerEngine<AnalyticBatesDetJumpPricer>;

/// Heston model with double-exponential jumps
/// (`QuantLib::BatesDoubleExpEngine`).
pub type BatesDoubleExpEngine = EuropeanPricerEngine<AnalyticBatesDoubleExpPricer>;

/// Heston model with double-exponential jumps of deterministic intensity
/// (`QuantLib::BatesDoubleExpDetJumpEngine`).
pub type BatesDoubleExpDetJumpEngine = EuropeanPricerEngine<AnalyticBatesDoubleExpDetJumpPricer>;

/// Heston model by Fourier-cosine series (`QuantLib::COSHestonEngine`).
pub type CosHestonEngine = EuropeanPricerEngine<CosHestonPricer>;

/// Heston model with piecewise constant parameters
/// (`QuantLib::AnalyticPTDHestonEngine`).
pub type AnalyticPtdHestonEngine = EuropeanPricerEngine<AnalyticPtdHestonPricer>;

/// GJR-GARCH model (`QuantLib::AnalyticGJRGARCHEngine`).
pub type AnalyticGjrGarchEngine = EuropeanPricerEngine<AnalyticGjrGarchPricer>;

/// Heston equity and correlated Hull-White rates in the H1-HW approximation
/// (`QuantLib::AnalyticH1HWEngine`).
pub type AnalyticH1HwEngine = EuropeanPricerEngine<AnalyticH1HwPricer>;

/// Heston model by exponentially fitted quadrature
/// (`QuantLib::ExponentialFittingHestonEngine`).
pub type ExponentialFittingHestonEngine = EuropeanPricerEngine<ExponentialFittingHestonPricer>;

/// Heston model by an expansion of the implied volatility
/// (`QuantLib::HestonExpansionEngine`).
pub type HestonExpansionEngine = EuropeanPricerEngine<HestonExpansionPricer>;

/// Prices European options under the Heston model by Fourier inversion
/// (`QuantLib::AnalyticHestonEngine`), through [`AnalyticHestonPricer`].
///
/// Only the value is provided.
#[derive(Debug, Clone)]
pub struct AnalyticHestonEngine {
    pricer: AnalyticHestonPricer,
}

impl AnalyticHestonEngine {
    /// Engine with C++'s default: 144-point Gauss-Laguerre quadrature.
    pub fn new(model: Arc<RwLock<HestonModel>>) -> Self {
        let pricer = AnalyticHestonPricer::new(model);
        Self { pricer }
    }

    /// Engine with Gauss-Laguerre quadrature of `integration_order` (C++'s
    /// `AnalyticHestonEngine(model, integrationOrder)`).
    pub fn with_laguerre(model: Arc<RwLock<HestonModel>>, integration_order: Size) -> Self {
        let pricer = AnalyticHestonPricer::with_laguerre(model, integration_order);
        Self { pricer }
    }

    /// Engine using an explicitly configured `pricer` (C++'s constructor
    /// taking the formula and the integration).
    pub const fn with_pricer(pricer: AnalyticHestonPricer) -> Self {
        Self { pricer }
    }
}

impl PricingEngine<VanillaOption> for AnalyticHestonEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        heston_european(&self.pricer, option)
    }
}

/// Prices a European plain-vanilla `option` with `pricer` (`AnalyticHestonEngine::calculate`).
pub(crate) fn heston_european(
    pricer: &dyn HestonOptionPricer,
    option: &VanillaOption,
) -> Result<OptionResults> {
    let exercise = option.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::European,
        "not an European option"
    );
    let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
        return Err(QlError::InvalidArgument(
            "non plain vanilla payoff given".into(),
        ));
    };
    let maturity_date = exercise.last_date()?;
    let risk_free_rate = pricer.risk_free_rate();
    if maturity_date < risk_free_rate.reference_date() {
        return Ok(expired_results());
    }
    let maturity = risk_free_rate.time_from_reference(maturity_date);
    let value = pricer.npv(
        payoff.option_type(),
        payoff.strike(),
        maturity_date,
        maturity,
    )?;
    Ok(OptionResults::from_value(value))
}
