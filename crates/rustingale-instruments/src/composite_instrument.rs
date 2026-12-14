//! Composite instrument (`ql/instruments/compositeinstrument.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Real, Result};
use rustingale_time::Date;

use crate::instrument::Priced;

/// A weighted sum of priced instruments (`QuantLib::CompositeInstrument`).
///
/// Its value is the multiplier-weighted sum of the components' values; it has
/// expired when every component has. An expired component is worth 0 through
/// its own engine, as C++'s `setupExpired` makes it.
#[derive(Clone, Default)]
pub struct CompositeInstrument {
    components: Vec<(Arc<dyn Priced>, Real)>,
}

impl fmt::Debug for CompositeInstrument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompositeInstrument")
            .field("components", &self.components.len())
            .finish()
    }
}

impl CompositeInstrument {
    /// An empty composite, worth 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `multiplier` units of `instrument` (C++ `add`; its default
    /// multiplier is 1).
    #[must_use]
    pub fn add(mut self, instrument: Arc<dyn Priced>, multiplier: Real) -> Self {
        self.components.push((instrument, multiplier));
        self
    }

    /// Subtracts `multiplier` units of `instrument` (C++ `subtract`).
    #[must_use]
    pub fn subtract(self, instrument: Arc<dyn Priced>, multiplier: Real) -> Self {
        self.add(instrument, -multiplier)
    }

    /// The components and their multipliers.
    pub fn components(&self) -> &[(Arc<dyn Priced>, Real)] {
        &self.components
    }
}

impl Priced for CompositeInstrument {
    /// The multiplier-weighted sum of the components' values.
    ///
    /// # Errors
    /// Returns the first component's valuation error.
    fn npv(&self) -> Result<Real> {
        self.components
            .iter()
            .try_fold(0.0, |sum, (instrument, multiplier)| {
                Ok(sum + multiplier * instrument.npv()?)
            })
    }

    /// Whether every component has expired.
    ///
    /// # Errors
    /// Returns the first component's error.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        for (instrument, _) in &self.components {
            if !instrument.is_expired(evaluation_date)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
