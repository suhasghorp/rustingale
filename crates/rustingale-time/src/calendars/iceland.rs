//! Icelandic calendar matching `ql/time/calendars/iceland.hpp` and `iceland.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Iceland`] calendar (`QuantLib::Iceland::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IcelandMarket {
    /// Iceland Stock Exchange (default).
    #[default]
    ICEX,
}

/// Icelandic calendar (`QuantLib::Iceland`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Iceland {
    market: IcelandMarket,
}

impl Iceland {
    /// Creates an `Iceland` calendar for the specified `market`.
    pub const fn new(market: IcelandMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> IcelandMarket {
        self.market
    }
}

impl CalendarImpl for Iceland {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            IcelandMarket::ICEX => "Iceland stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Holy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // First day of Summer
            || ((19..=25).contains(&d) && w == Weekday::Thursday && m == Month::April)
            // Ascension Thursday
            || (dd == em + 38)
            // Pentecost Monday
            || (dd == em + 49)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Independence Day
            || (d == 17 && m == Month::June)
            // Commerce Day
            || (d <= 7 && w == Weekday::Monday && m == Month::August)
            // Christmas
            || (d == 25 && m == Month::December)
            // Boxing Day
            || (d == 26 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Iceland> for Calendar {
    fn from(c: Iceland) -> Self {
        Self::from_custom(c)
    }
}
