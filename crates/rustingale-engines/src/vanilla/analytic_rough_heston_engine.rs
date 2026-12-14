//! Analytic rough Heston engine for European options
//! (`ql/pricingengines/vanilla/analyticroughhestonengine.{hpp,cpp}`).

use std::sync::{Arc, RwLock};

use rustingale_core::Result;
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::equity::{AnalyticRoughHestonPricer, RoughHestonModel};

use super::analytic_heston_engine::heston_european;

/// Prices European options under the rough Heston model by Fourier
/// inversion (`QuantLib::AnalyticRoughHestonEngine`), through
/// [`AnalyticRoughHestonPricer`].
///
/// Only the value is provided.
#[derive(Debug, Clone)]
pub struct AnalyticRoughHestonEngine {
    pricer: AnalyticRoughHestonPricer,
}

impl AnalyticRoughHestonEngine {
    /// Engine with C++'s defaults: 128-point Gauss-Laguerre quadrature and
    /// the Adams scheme on 256 time steps.
    pub fn new(model: Arc<RwLock<RoughHestonModel>>) -> Self {
        Self::with_pricer(AnalyticRoughHestonPricer::new(model))
    }

    /// Engine using an explicitly configured `pricer`.
    pub const fn with_pricer(pricer: AnalyticRoughHestonPricer) -> Self {
        Self { pricer }
    }
}

impl PricingEngine<VanillaOption> for AnalyticRoughHestonEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        heston_european(&self.pricer, option)
    }
}
