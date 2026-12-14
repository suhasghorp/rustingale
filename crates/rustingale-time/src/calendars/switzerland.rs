//! Swiss calendar matching `ql/time/calendars/switzerland.hpp` and
//! `ql/time/calendars/switzerland.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Swiss calendar (`QuantLib::Switzerland`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Switzerland;

impl Switzerland {
    /// Creates a new `Switzerland` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Switzerland {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Switzerland")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Berchtoldstag
            || (d == 2 && m == Month::January)
            // Good Friday
            || dd == em - 3
            // Easter Monday
            || dd == em
            // Ascension Day
            || dd == em + 38
            // Whit Monday
            || dd == em + 49
            // Labour Day
            || (d == 1 && m == Month::May)
            // National Day
            || (d == 1 && m == Month::August)
            // Christmas
            || (d == 25 && m == Month::December)
            // St. Stephen's Day
            || (d == 26 && m == Month::December)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Switzerland> for Calendar {
    fn from(c: Switzerland) -> Self {
        Self::from_repr(CalendarRepr::Switzerland(c))
    }
}
