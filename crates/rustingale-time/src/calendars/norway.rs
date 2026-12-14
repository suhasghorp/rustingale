//! Norwegian calendar matching `ql/time/calendars/norway.hpp` and `norway.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Norwegian calendar (`QuantLib::Norway`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Norway;

impl Norway {
    /// Creates a new `Norway` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Norway {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Norway")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // Holy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // Ascension Thursday
            || (dd == em + 38)
            // Whit Monday
            || (dd == em + 49)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // May Day
            || (d == 1 && m == Month::May)
            // National Independence Day
            || (d == 17 && m == Month::May)
            // Christmas Eve
            || (d == 24 && m == Month::December && y >= 2002)
            // Christmas
            || (d == 25 && m == Month::December)
            // Boxing Day
            || (d == 26 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Norway> for Calendar {
    fn from(c: Norway) -> Self {
        Self::from_custom(c)
    }
}
