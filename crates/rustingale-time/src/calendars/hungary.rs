//! Hungarian calendar matching `ql/time/calendars/hungary.hpp` and `hungary.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Hungarian calendar (`QuantLib::Hungary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Hungary;

impl Hungary {
    /// Creates a new `Hungary` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Hungary {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Hungary")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // Good Friday (since 2017)
            || (dd == em - 3 && y >= 2017)
            // Easter Monday
            || (dd == em)
            // Whit Monday
            || (dd == em + 49)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // National Day
            || (d == 15 && m == Month::March)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Constitution Day
            || (d == 20 && m == Month::August)
            // Republic Day
            || (d == 23 && m == Month::October)
            // All Saints Day
            || (d == 1 && m == Month::November)
            // Christmas
            || (d == 25 && m == Month::December)
            // 2nd Day of Christmas
            || (d == 26 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Hungary> for Calendar {
    fn from(c: Hungary) -> Self {
        Self::from_custom(c)
    }
}
