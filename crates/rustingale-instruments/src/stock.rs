//! Stock (`ql/instruments/stock.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Quote, Real, Result};
use rustingale_time::Date;

use crate::instrument::{Instrument, Priced};

/// A stock, valued at its market quote (`QuantLib::Stock`). It never expires.
///
/// C++ re-reads the quote through a relinkable handle and notifies observers
/// when it changes; here a different quote is a different `Stock`.
#[derive(Clone)]
pub struct Stock {
    quote: Arc<dyn Quote>,
}

impl fmt::Debug for Stock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stock")
            .field("quote", &self.quote.value().ok())
            .finish()
    }
}

impl Stock {
    /// Stock valued at `quote`.
    pub fn new(quote: Arc<dyn Quote>) -> Self {
        Self { quote }
    }

    /// The market quote.
    pub const fn quote(&self) -> &Arc<dyn Quote> {
        &self.quote
    }
}

impl Instrument for Stock {
    fn is_expired(&self, _evaluation_date: Date) -> Result<bool> {
        Ok(false)
    }
}

impl Priced for Stock {
    /// The quote's value.
    ///
    /// # Errors
    /// Returns an error if the quote is empty.
    fn npv(&self) -> Result<Real> {
        self.quote.value()
    }

    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Instrument::is_expired(self, evaluation_date)
    }
}
