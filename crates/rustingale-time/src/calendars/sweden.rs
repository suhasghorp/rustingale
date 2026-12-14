//! Swedish calendar matching `ql/time/calendars/sweden.hpp` and
//! `ql/time/calendars/sweden.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Swedish calendar (`QuantLib::Sweden`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sweden;

impl Sweden {
    /// Creates a new `Sweden` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Sweden {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Sweden")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // Good Friday
            || dd == em - 3
            // Easter Monday
            || dd == em
            // Ascension Thursday
            || dd == em + 38
            // Whit Monday (till 2004)
            || (dd == em + 49 && y < 2005)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Epiphany
            || (d == 6 && m == Month::January)
            // May Day
            || (d == 1 && m == Month::May)
            // National Day (only a holiday since 2005)
            || (d == 6 && m == Month::June && y >= 2005)
            // Midsummer Eve (Friday between June 19-25)
            || (w == Weekday::Friday && (19..=25).contains(&d) && m == Month::June)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // Boxing Day
            || (d == 26 && m == Month::December)
            // New Year's Eve
            || (d == 31 && m == Month::December)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Sweden> for Calendar {
    fn from(c: Sweden) -> Self {
        Self::from_custom(c)
    }
}
