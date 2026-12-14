//! Analytic Heston-Hull-White engine for European options
//! (`ql/pricingengines/vanilla/analytichestonhullwhiteengine.{hpp,cpp}`).

use std::sync::{Arc, RwLock};

use rustingale_core::{Result, Size};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::HullWhite;
use rustingale_models::equity::{AnalyticHestonHullWhitePricer, HestonModel};

use super::analytic_heston_engine::heston_european;

/// Prices European options on a Heston equity with an uncorrelated
/// Hull-White short rate by Fourier inversion
/// (`QuantLib::AnalyticHestonHullWhiteEngine`), through
/// [`AnalyticHestonHullWhitePricer`].
///
/// Only the value is provided.
#[derive(Debug, Clone)]
pub struct AnalyticHestonHullWhiteEngine {
    pricer: AnalyticHestonHullWhitePricer,
}

impl AnalyticHestonHullWhiteEngine {
    /// Engine with Gauss-Laguerre quadrature of `integration_order` points
    /// (C++ default 144).
    pub fn new(
        heston_model: Arc<RwLock<HestonModel>>,
        hull_white_model: Arc<HullWhite>,
        integration_order: Size,
    ) -> Self {
        let pricer =
            AnalyticHestonHullWhitePricer::new(heston_model, hull_white_model, integration_order);
        Self { pricer }
    }
}

impl PricingEngine<VanillaOption> for AnalyticHestonHullWhiteEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        heston_european(&self.pricer, option)
    }
}
