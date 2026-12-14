//! Botswana calendar matching `ql/time/calendars/botswana.hpp` and `botswana.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Botswana calendar (`QuantLib::Botswana`).
///
/// Public holidays under the Botswana Public Holidays Act.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Botswana;

impl Botswana {
    /// Creates a new [`Botswana`] calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for Botswana {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Botswana")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // New Year's Day (possibly moved to Monday or Tuesday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday) || (d == 3 && w == Weekday::Tuesday))
                && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // Labour Day, May 1st (possibly moved to Monday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::May)
            // Ascension
            || (dd == em + 38)
            // Sir Seretse Khama Day, July 1st (possibly moved to Monday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::July)
            // Presidents' Day (third Monday of July)
            || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::July)
            // Independence Day, September 30th (possibly moved to Monday)
            || ((d == 30 && m == Month::September)
                || (d == 1 && w == Weekday::Monday && m == Month::October))
            // Botswana Day, October 1st (possibly moved to Monday or Tuesday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday) || (d == 3 && w == Weekday::Tuesday))
                && m == Month::October)
            // Christmas
            || (d == 25 && m == Month::December)
            // Boxing Day (possibly moved to Monday)
            || ((d == 26 || (d == 27 && w == Weekday::Monday)) && m == Month::December);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Botswana> for Calendar {
    fn from(c: Botswana) -> Self {
        Self::from_custom(c)
    }
}
