//! Actual/366 day-count convention matching `ql/time/daycounters/actual366.hpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// Actual/366 day-count convention (`QuantLib::Actual366`), also known as "Act/366".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Actual366 {
    include_last_day: bool,
}

impl Actual366 {
    /// Creates an `Actual/366` day counter (`include_last_day = false`).
    pub const fn new() -> Self {
        Self {
            include_last_day: false,
        }
    }

    /// Creates an `Actual/366` day counter with explicit `include_last_day` flag.
    pub const fn with_include_last_day(include_last_day: bool) -> Self {
        Self { include_last_day }
    }

    /// Returns whether the last day is included in day counts and year fractions.
    pub const fn include_last_day(self) -> bool {
        self.include_last_day
    }
}

impl DayCounterImpl for Actual366 {
    fn name(&self) -> Cow<'static, str> {
        if self.include_last_day {
            Cow::Borrowed("Actual/366 (inc)")
        } else {
            Cow::Borrowed("Actual/366")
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
        (Date::days_between(d1, d2) + extra) / 366.0
    }
}

impl From<Actual366> for DayCounter {
    fn from(dc: Actual366) -> Self {
        Self::from_repr(DayCounterRepr::Actual366(dc))
    }
}
