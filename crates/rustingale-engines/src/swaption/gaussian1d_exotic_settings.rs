//! What the Gaussian one-factor engines of exotic swaptions are set with.

use std::sync::Arc;

use rustingale_core::{Quote, Result};
use rustingale_models::{ExerciseProbabilityKind, Gaussian1dDiscounting, Gaussian1dIntegration};
use rustingale_termstructures::YieldTermStructure;

/// The settings of a [`Gaussian1dNonstandardSwaptionEngine`] or a
/// [`Gaussian1dFloatFloatSwaptionEngine`]; the default ones are C++'s.
///
/// [`Gaussian1dNonstandardSwaptionEngine`]: super::Gaussian1dNonstandardSwaptionEngine
/// [`Gaussian1dFloatFloatSwaptionEngine`]: super::Gaussian1dFloatFloatSwaptionEngine
#[derive(Clone, Default)]
pub struct Gaussian1dExoticSettings {
    /// How to integrate over the model's state.
    pub integration: Gaussian1dIntegration,
    /// An option-adjusted spread to discount at, over the curve;
    /// continuously compounded with the model curve's day counter.
    pub oas: Option<Arc<dyn Quote>>,
    /// The curve to discount on, if not the model's.
    pub discount_curve: Option<Arc<dyn YieldTermStructure>>,
    /// The exercise probabilities to give, if any.
    pub probabilities: Option<ExerciseProbabilityKind>,
}

impl std::fmt::Debug for Gaussian1dExoticSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dExoticSettings")
            .field("integration", &self.integration)
            .field("has_oas", &self.oas.is_some())
            .field("has_discount_curve", &self.discount_curve.is_some())
            .field("probabilities", &self.probabilities)
            .finish()
    }
}

impl Gaussian1dExoticSettings {
    pub(super) fn discounting(&self) -> Result<Gaussian1dDiscounting> {
        Ok(Gaussian1dDiscounting {
            curve: self.discount_curve.clone(),
            spread: self.oas.as_deref().map_or(Ok(0.0), Quote::value)?,
        })
    }
}
