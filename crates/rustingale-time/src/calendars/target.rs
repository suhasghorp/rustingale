//! TARGET calendar matching `ql/time/calendars/target.hpp` and
//! `ql/time/calendars/target.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// TARGET calendar (`QuantLib::TARGET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Target;

impl Target {
    /// Creates a new `Target` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Target {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("TARGET")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Good Friday
            || (dd == em - 3 && y >= 2000)
            // Easter Monday
            || (dd == em && y >= 2000)
            // Labour Day
            || (d == 1 && m == Month::May && y >= 2000)
            // Christmas
            || (d == 25 && m == Month::December)
            // Day of Goodwill
            || (d == 26 && m == Month::December && y >= 2000)
            // December 31st, 1998, 1999, and 2001 only
            || (d == 31 && m == Month::December && matches!(y, 1998 | 1999 | 2001))
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Target> for Calendar {
    fn from(c: Target) -> Self {
        Self::from_repr(CalendarRepr::Target(c))
    }
}
