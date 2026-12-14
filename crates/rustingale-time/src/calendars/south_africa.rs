//! South-African calendar matching `ql/time/calendars/southafrica.hpp` and
//! `ql/time/calendars/southafrica.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// South-African calendar (`QuantLib::SouthAfrica`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SouthAfrica;

impl SouthAfrica {
    /// Creates a new `SouthAfrica` calendar.
    pub const fn new() -> Self {
        Self
    }
}

impl CalendarImpl for SouthAfrica {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("South Africa")
    }

    fn is_business_day(&self, date: Date) -> bool {
        const SPECIAL_HOLIDAYS: &[(Day, Month, Year)] = &[
            // Election Days
            (14, Month::April, 2004),
            (22, Month::April, 2009),
            (3, Month::August, 2016),
            (1, Month::November, 2021),
            (29, Month::May, 2024),
            (4, Month::November, 2026),
            // One-shot: in lieu of Christmas falling on Sunday in 2022
            (27, Month::December, 2022),
            // One-shot: special holiday to celebrate winning Rugby World Cup 2023
            (15, Month::December, 2023),
        ];

        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day (possibly moved to Monday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
            // Good Friday
            || dd == em - 3
            // Family Day
            || dd == em
            // Human Rights Day, March 21st (possibly moved to Monday)
            || ((d == 21 || (d == 22 && w == Weekday::Monday)) && m == Month::March)
            // Freedom Day, April 27th (possibly moved to Monday)
            || ((d == 27 || (d == 28 && w == Weekday::Monday)) && m == Month::April)
            // Workers Day, May 1st (possibly moved to Monday)
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::May)
            // Youth Day, June 16th (possibly moved to Monday)
            || ((d == 16 || (d == 17 && w == Weekday::Monday)) && m == Month::June)
            // National Women's Day, August 9th (possibly moved to Monday)
            || ((d == 9 || (d == 10 && w == Weekday::Monday)) && m == Month::August)
            // Heritage Day, September 24th (possibly moved to Monday)
            || ((d == 24 || (d == 25 && w == Weekday::Monday)) && m == Month::September)
            // Day of Reconciliation, December 16th (possibly moved to Monday)
            || ((d == 16 || (d == 17 && w == Weekday::Monday)) && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // Day of Goodwill (possibly moved to Monday)
            || ((d == 26 || (d == 27 && w == Weekday::Monday)) && m == Month::December)
            // Election days and one-off holidays
            || SPECIAL_HOLIDAYS.contains(&(d, m, y))
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<SouthAfrica> for Calendar {
    fn from(c: SouthAfrica) -> Self {
        Self::from_custom(c)
    }
}
