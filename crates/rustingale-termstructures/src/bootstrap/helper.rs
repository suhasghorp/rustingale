//! Bootstrap helper trait and pillar-date selection matching
//! `ql/termstructures/bootstraphelper.hpp`.

use rustingale_core::{Quote, Real, Result};
use rustingale_time::Date;
use std::fmt;
use std::sync::Arc;

/// Alternatives for determining the pillar date of a bootstrap helper
/// (`QuantLib::Pillar::Choice`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PillarChoice {
    /// Instrument's maturity date.
    MaturityDate,
    /// Last date relevant for pricing the instrument.
    #[default]
    LastRelevantDate,
    /// Explicit custom pillar date.
    CustomDate,
}

impl fmt::Display for PillarChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaturityDate => write!(f, "MaturityPillarDate"),
            Self::LastRelevantDate => write!(f, "LastRelevantPillarDate"),
            Self::CustomDate => write!(f, "CustomPillarDate"),
        }
    }
}

/// Base helper trait for bootstrapping a term structure `TS`
/// (`QuantLib::BootstrapHelper<TS>`).
///
/// Helpers are `Send + Sync` and take an explicit `&TS` when evaluating
/// [`Self::implied_quote`] or [`Self::quote_error`], avoiding interior mutable
/// raw-pointer links to the curve being bootstrapped.
pub trait BootstrapHelper<TS: ?Sized>: Send + Sync {
    /// Returns the market quote value, or an error if the quote is invalid.
    fn quote(&self) -> Result<Real>;

    /// Returns `true` if the underlying market quote holds a valid value.
    fn is_valid_quote(&self) -> bool {
        self.quote().is_ok()
    }

    /// Returns the quote implied by `ts`.
    fn implied_quote(&self, ts: &TS) -> Result<Real>;

    /// Returns `quote - implied_quote(ts)`.
    fn quote_error(&self, ts: &TS) -> Result<Real> {
        Ok(self.quote()? - self.implied_quote(ts)?)
    }

    /// Returns the earliest date at which data are needed by the helper.
    fn earliest_date(&self) -> Date;

    /// Returns the instrument's maturity date.
    fn maturity_date(&self) -> Date {
        self.latest_relevant_date()
    }

    /// Returns the latest date at which data are needed by the helper.
    fn latest_relevant_date(&self) -> Date {
        self.latest_date()
    }

    /// Returns the curve pillar date associated with this helper.
    fn pillar_date(&self) -> Date;

    /// Returns the helper's latest date (defaults to [`Self::pillar_date`]).
    fn latest_date(&self) -> Date {
        self.pillar_date()
    }
}

impl<TS: ?Sized> BootstrapHelper<TS> for Arc<dyn BootstrapHelper<TS>> {
    fn quote(&self) -> Result<Real> {
        (**self).quote()
    }

    fn is_valid_quote(&self) -> bool {
        (**self).is_valid_quote()
    }

    fn implied_quote(&self, ts: &TS) -> Result<Real> {
        (**self).implied_quote(ts)
    }

    fn quote_error(&self, ts: &TS) -> Result<Real> {
        (**self).quote_error(ts)
    }

    fn earliest_date(&self) -> Date {
        (**self).earliest_date()
    }

    fn maturity_date(&self) -> Date {
        (**self).maturity_date()
    }

    fn latest_relevant_date(&self) -> Date {
        (**self).latest_relevant_date()
    }

    fn pillar_date(&self) -> Date {
        (**self).pillar_date()
    }

    fn latest_date(&self) -> Date {
        (**self).latest_date()
    }
}

/// Evaluates a `Quote` or returns a descriptive error when invalid.
#[inline]
pub fn read_quote_value(quote: &Arc<dyn Quote>) -> Result<Real> {
    quote.value()
}

/// Sorts a slice of bootstrap helpers in ascending order of [`BootstrapHelper::pillar_date`].
pub fn sort_helpers_by_pillar<TS: ?Sized, H: BootstrapHelper<TS>>(helpers: &mut [H]) {
    helpers.sort_by_key(BootstrapHelper::pillar_date);
}
