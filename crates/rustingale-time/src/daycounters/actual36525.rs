//! Actual/365.25 day-count convention matching `ql/time/daycounters/actual36525.hpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// Actual/365.25 day-count convention (`QuantLib::Actual36525`), also known as
/// "Act/365.25" or "A/365.25".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Actual36525 {
    include_last_day: bool,
}

impl Actual36525 {
    /// Creates an `Actual/365.25` day counter (`include_last_day = false`).
    pub const fn new() -> Self {
        Self {
            include_last_day: false,
        }
    }

    /// Creates an `Actual/365.25` day counter with explicit `include_last_day` flag.
    pub const fn with_include_last_day(include_last_day: bool) -> Self {
        Self { include_last_day }
    }

    /// Returns whether the last day is included in day counts and year fractions.
    pub const fn include_last_day(self) -> bool {
        self.include_last_day
    }
}

impl DayCounterImpl for Actual36525 {
    fn name(&self) -> Cow<'static, str> {
        if self.include_last_day {
            Cow::Borrowed("Actual/365.25 (inc)")
        } else {
            Cow::Borrowed("Actual/365.25")
        }
    }

    #[inline]
    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        (d2 - d1) + SerialNumber::from(self.include_last_day)
    }

    #[inline]
    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        let extra = if self.include_last_day { 1.0 } else { 0.0 };
        (Date::days_between(d1, d2) + extra) / 365.25
    }
}

impl From<Actual36525> for DayCounter {
    fn from(dc: Actual36525) -> Self {
        Self::from_repr(DayCounterRepr::Actual36525(dc))
    }
}
