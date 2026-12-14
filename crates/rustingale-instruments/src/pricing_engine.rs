//! The pricing-engine trait (`ql/pricingengine.hpp`).

use rustingale_core::Result;

/// Computes the results of an instrument of type `I` (`QuantLib::PricingEngine`).
///
/// C++ engines receive arguments copied from the instrument and fill a mutable
/// results object that the instrument caches. Here the engine reads the
/// instrument directly and returns fresh results; nothing is cached.
pub trait PricingEngine<I: ?Sized> {
    /// The results the engine produces.
    type Results;

    /// Prices `instrument`.
    ///
    /// # Errors
    /// Returns an error if the instrument is not supported by the engine or the
    /// market data cannot be evaluated.
    fn calculate(&self, instrument: &I) -> Result<Self::Results>;
}
