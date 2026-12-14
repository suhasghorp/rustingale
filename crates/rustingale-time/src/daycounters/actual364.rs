//! Actual/364 day-count convention matching `ql/time/daycounters/actual364.hpp`.

use crate::date::Date;
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// Actual/364 day-count convention (`QuantLib::Actual364`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Actual364;

impl Actual364 {
    /// Creates an `Actual/364` day counter.
    pub const fn new() -> Self {
        Self
    }
}

impl DayCounterImpl for Actual364 {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Actual/364")
    }

    #[inline]
    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        Date::days_between(d1, d2) / 364.0
    }
}

impl From<Actual364> for DayCounter {
    fn from(dc: Actual364) -> Self {
        Self::from_repr(DayCounterRepr::Actual364(dc))
    }
}
