//! Ukrainian calendars matching `ql/time/calendars/ukraine.hpp` and
//! `ql/time/calendars/ukraine.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, orthodox_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`Ukraine`] calendar (`QuantLib::Ukraine::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UkraineMarket {
    /// Ukrainian stock exchange (`Ukrainian stock exchange`).
    #[default]
    USE,
}

/// Ukrainian calendar (`QuantLib::Ukraine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ukraine {
    market: UkraineMarket,
}

impl Ukraine {
    /// Creates a new `Ukraine` calendar for the given market.
    pub const fn new(market: UkraineMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> UkraineMarket {
        self.market
    }
}

impl CalendarImpl for Ukraine {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            UkraineMarket::USE => "Ukrainian stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = orthodox_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day (possibly moved to Monday)
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::January)
            // Orthodox Christmas
            || ((d == 7 || ((d == 8 || d == 9) && w == Weekday::Monday)) && m == Month::January)
            // Women's Day
            || ((d == 8 || ((d == 9 || d == 10) && w == Weekday::Monday)) && m == Month::March)
            // Orthodox Easter Monday
            || dd == em
            // Holy Trinity Day
            || dd == em + 49
            // Workers' Solidarity Days
            || ((d == 1 || d == 2 || (d == 3 && w == Weekday::Monday)) && m == Month::May)
            // Victory Day
            || ((d == 9 || ((d == 10 || d == 11) && w == Weekday::Monday)) && m == Month::May)
            // Constitution Day
            || (d == 28 && m == Month::June)
            // Independence Day
            || (d == 24 && m == Month::August)
            // Defender's Day (since 2015)
            || (d == 14 && m == Month::October && y >= 2015)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Ukraine> for Calendar {
    fn from(c: Ukraine) -> Self {
        Self::from_custom(c)
    }
}
