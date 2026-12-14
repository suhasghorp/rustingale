//! Weekends-only calendar matching `ql/time/calendars/weekendsonly.hpp`.

use crate::calendar::{Calendar, CalendarImpl, CalendarRepr, is_western_weekend};
use crate::date::Date;
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Calendar with Saturday/Sunday weekends and no bank holidays (`QuantLib::WeekendsOnly`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeekendsOnly;

impl WeekendsOnly {
    /// Creates a new `WeekendsOnly` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for WeekendsOnly {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("weekends only")
    }

    fn is_business_day(&self, date: Date) -> bool {
        !self.is_weekend(date.weekday())
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<WeekendsOnly> for Calendar {
    fn from(c: WeekendsOnly) -> Self {
        Self::from_repr(CalendarRepr::WeekendsOnly(c))
    }
}
