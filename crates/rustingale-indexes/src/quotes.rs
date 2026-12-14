//! Quotes of index fixings (`ql/quotes/forwardvaluequote`,
//! `ql/quotes/lastfixingquote`).

use std::sync::Arc;

use rustingale_core::{QlError, Quote, Real, Result};
use rustingale_time::Date;

use crate::Index;

/// The fixing of an index at a date, usually a future one
/// (`QuantLib::ForwardValueQuote`).
#[derive(Clone)]
pub struct ForwardValueQuote {
    index: Arc<dyn Index>,
    fixing_date: Date,
    evaluation_date: Date,
}

impl std::fmt::Debug for ForwardValueQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardValueQuote")
            .field("index", &self.index.name())
            .field("fixing_date", &self.fixing_date)
            .field("evaluation_date", &self.evaluation_date)
            .finish()
    }
}

impl ForwardValueQuote {
    /// Quote of the fixing of `index` on `fixing_date`, as seen on
    /// `evaluation_date`.
    pub fn new(index: Arc<dyn Index>, fixing_date: Date, evaluation_date: Date) -> Self {
        Self {
            index,
            fixing_date,
            evaluation_date,
        }
    }
}

impl Quote for ForwardValueQuote {
    fn value(&self) -> Result<Real> {
        self.index
            .fixing(self.fixing_date, self.evaluation_date, false)
    }

    /// Whether the index gives a fixing. (C++ always answers `true`, and
    /// then throws when asked for the value.)
    fn is_valid(&self) -> bool {
        self.value().is_ok()
    }
}

/// The last stored fixing of an index (`QuantLib::LastFixingQuote`).
#[derive(Clone)]
pub struct LastFixingQuote {
    index: Arc<dyn Index>,
    evaluation_date: Date,
}

impl std::fmt::Debug for LastFixingQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LastFixingQuote")
            .field("index", &self.index.name())
            .field("evaluation_date", &self.evaluation_date)
            .finish()
    }
}

impl LastFixingQuote {
    /// Quote of the last fixing of `index` as of `evaluation_date`.
    pub fn new(index: Arc<dyn Index>, evaluation_date: Date) -> Self {
        Self {
            index,
            evaluation_date,
        }
    }

    /// The index.
    pub const fn index(&self) -> &Arc<dyn Index> {
        &self.index
    }

    /// The date of the last fixing, or the evaluation date if that comes
    /// first.
    ///
    /// # Errors
    /// Returns an error if the index has no fixing.
    pub fn reference_date(&self) -> Result<Date> {
        Ok(self
            .index
            .time_series()
            .last_date()?
            .min(self.evaluation_date))
    }
}

impl Quote for LastFixingQuote {
    /// The fixing on [`Self::reference_date`].
    fn value(&self) -> Result<Real> {
        if !self.is_valid() {
            return Err(QlError::MissingData(format!(
                "{} has no fixing",
                self.index.name()
            )));
        }
        self.index
            .fixing(self.reference_date()?, self.evaluation_date, false)
    }

    fn is_valid(&self) -> bool {
        !self.index.time_series().is_empty()
    }
}
