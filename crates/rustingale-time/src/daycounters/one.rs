//! 1/1 day-count convention matching `ql/time/daycounters/one.hpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// 1/1 day-count convention (`QuantLib::OneDayCounter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OneDayCounter;

impl OneDayCounter {
    /// Creates a `1/1` day counter.
    pub const fn new() -> Self {
        Self
    }
}

impl DayCounterImpl for OneDayCounter {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("1/1")
    }

    #[inline]
    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        // The sign is all we need.
        if d2 >= d1 { 1 } else { -1 }
    }

    #[inline]
    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        f64::from(self.day_count(d1, d2))
    }
}

impl From<OneDayCounter> for DayCounter {
    fn from(dc: OneDayCounter) -> Self {
        Self::from_repr(DayCounterRepr::One(dc))
    }
}
