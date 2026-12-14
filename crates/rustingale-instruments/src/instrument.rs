//! Instrument traits (`ql/instrument.hpp`).
//!
//! C++ `Instrument` owns its pricing engine, caches its NPV and notifies
//! observers. Here an instrument is data that knows when it expires
//! ([`Instrument`]); something that can value it, an instrument paired with an
//! engine or one valued directly from a quote, is [`Priced`].

use std::sync::Arc;

use rustingale_core::{Real, Result, StrikedPayoff};
use rustingale_time::{Date, Exercise};

use crate::option_results::OptionResults;
use crate::pricing_engine::PricingEngine;

/// An instrument's expiry (C++ `Instrument::isExpired`).
pub trait Instrument {
    /// Whether the instrument has expired as of `evaluation_date`.
    ///
    /// An event on `evaluation_date` itself has not occurred yet, so an option
    /// expiring today is still alive (C++ with `includeReferenceDateEvents`
    /// set; the engines price it at its exercise value).
    ///
    /// # Errors
    /// Returns an error if the instrument's dates cannot be determined.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool>;
}

/// An option on one asset with a striked payoff (C++ `OneAssetOption`'s
/// arguments), the part of it that engines wrapping another engine (quanto)
/// need.
pub trait OneAssetOption: Instrument {
    /// The payoff.
    fn payoff(&self) -> &StrikedPayoff;

    /// The exercise.
    fn exercise(&self) -> &Exercise;
}

/// Results that carry a net present value.
pub trait InstrumentResults {
    /// The net present value (C++ `Instrument::NPV`).
    fn npv(&self) -> Real;
}

impl InstrumentResults for OptionResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// Something that can be valued: an instrument with what prices it.
pub trait Priced: Send + Sync {
    /// The net present value (C++ `Instrument::NPV`).
    ///
    /// # Errors
    /// Returns an error if the valuation fails.
    fn npv(&self) -> Result<Real>;

    /// Whether the instrument has expired as of `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the instrument's dates cannot be determined.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool>;
}

/// An instrument priced by an engine (C++ an `Instrument` after
/// `setPricingEngine`).
#[derive(Debug, Clone)]
pub struct EnginePriced<I, E> {
    instrument: I,
    engine: E,
}

impl<I, E> EnginePriced<I, E> {
    /// `instrument` priced by `engine`.
    pub const fn new(instrument: I, engine: E) -> Self {
        Self { instrument, engine }
    }

    /// The instrument.
    pub const fn instrument(&self) -> &I {
        &self.instrument
    }

    /// The engine.
    pub const fn engine(&self) -> &E {
        &self.engine
    }
}

impl<I, E> Priced for EnginePriced<I, E>
where
    I: Instrument + Send + Sync,
    E: PricingEngine<I> + Send + Sync,
    E::Results: InstrumentResults,
{
    fn npv(&self) -> Result<Real> {
        Ok(self.engine.calculate(&self.instrument)?.npv())
    }

    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.instrument.is_expired(evaluation_date)
    }
}

impl<P: Priced + ?Sized> Priced for Arc<P> {
    fn npv(&self) -> Result<Real> {
        (**self).npv()
    }

    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        (**self).is_expired(evaluation_date)
    }
}
