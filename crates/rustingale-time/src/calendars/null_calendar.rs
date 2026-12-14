//! Null calendar (no holidays) matching `ql/time/calendars/nullcalendar.hpp`.

use crate::calendar::{Calendar, CalendarImpl, CalendarRepr};
use crate::date::Date;
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Calendar with no holidays (`QuantLib::NullCalendar`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NullCalendar;

impl NullCalendar {
    /// Creates a new `NullCalendar`.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for NullCalendar {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Null")
    }

    fn is_business_day(&self, _date: Date) -> bool {
        true
    }

    fn is_weekend(&self, _weekday: Weekday) -> bool {
        false
    }
}

impl From<NullCalendar> for Calendar {
    fn from(c: NullCalendar) -> Self {
        Self::from_repr(CalendarRepr::Null(c))
    }
}
