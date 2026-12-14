//! 30/365 day-count convention matching `ql/time/daycounters/thirty365.hpp`
//! and `ql/time/daycounters/thirty365.cpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// 30/365 day-count convention (`QuantLib::Thirty365`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Thirty365;

impl Thirty365 {
    /// Creates a `30/365` day counter.
    pub const fn new() -> Self {
        Self
    }
}

impl DayCounterImpl for Thirty365 {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("30/365")
    }

    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        let (yy1, m1, mut dd1) = d1.ymd();
        let (yy2, m2, mut dd2) = d2.ymd();
        let mm1 = m1.number();
        let mm2 = m2.number();

        // Date adjustment rules as in ISO 20022.
        if dd1 == 31 {
            dd1 = 30;
        }
        if dd2 == 31 {
            dd2 = 30;
        }

        360 * (yy2 - yy1) + 30 * (mm2 - mm1) + (dd2 - dd1)
    }

    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        f64::from(self.day_count(d1, d2)) / 365.0
    }
}

impl From<Thirty365> for DayCounter {
    fn from(dc: Thirty365) -> Self {
        Self::from_repr(DayCounterRepr::Thirty365(dc))
    }
}
