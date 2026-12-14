//! Danish calendar matching `ql/time/calendars/denmark.hpp` and `denmark.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Danish calendar (`QuantLib::Denmark`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Denmark;

impl Denmark {
    /// Creates a new [`Denmark`] calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Denmark {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Denmark")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // Maundy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // General Prayer Day (up until 2023)
            || (dd == em + 25 && y <= 2023)
            // Ascension
            || (dd == em + 38)
            // Day after Ascension (from 2009)
            || (dd == em + 39 && y >= 2009)
            // Whit Monday
            || (dd == em + 49)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Constitution Day, June 5th
            || (d == 5 && m == Month::June)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // Boxing Day
            || (d == 26 && m == Month::December)
            // New Year's Eve
            || (d == 31 && m == Month::December);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Denmark> for Calendar {
    fn from(c: Denmark) -> Self {
        Self::from_custom(c)
    }
}
