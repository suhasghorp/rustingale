//! Argentinian calendars matching `ql/time/calendars/argentina.hpp` and `argentina.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Argentina`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ArgentinaMarket {
    /// Buenos Aires stock exchange calendar (default).
    #[default]
    Merval,
}

/// Argentinian calendar (`QuantLib::Argentina`).
///
/// Holidays for the Buenos Aires stock exchange (`Merval`):
/// - Saturdays and Sundays
/// - New Year's Day, January 1st
/// - Holy Thursday and Good Friday
/// - Labour Day, May 1st
/// - May Revolution, May 25th
/// - Death of General Manuel Belgrano, third Monday of June
/// - Independence Day, July 9th
/// - Death of General José de San Martín, third Monday of August
/// - Columbus Day, October 12th (moved to preceding/following Monday)
/// - Immaculate Conception, December 8th
/// - Christmas Eve, December 24th
/// - New Year's Eve, December 31st (or Friday December 30th)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Argentina {
    market: ArgentinaMarket,
}

impl Argentina {
    /// Creates an [`Argentina`] calendar for the given `market`.
    pub const fn new(market: ArgentinaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> ArgentinaMarket {
        self.market
    }
}

impl CalendarImpl for Argentina {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            ArgentinaMarket::Merval => "Buenos Aires stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Holy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Labour Day
            || (d == 1 && m == Month::May)
            // May Revolution
            || (d == 25 && m == Month::May)
            // Death of General Manuel Belgrano
            || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::June)
            // Independence Day
            || (d == 9 && m == Month::July)
            // Death of General José de San Martín
            || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::August)
            // Columbus Day
            || (matches!(d, 10 | 11 | 12 | 15 | 16)
                && w == Weekday::Monday
                && m == Month::October)
            // Immaculate Conception
            || (d == 8 && m == Month::December)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // New Year's Eve
            || ((d == 31 || (d == 30 && w == Weekday::Friday)) && m == Month::December);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Argentina> for Calendar {
    fn from(c: Argentina) -> Self {
        Self::from_custom(c)
    }
}
