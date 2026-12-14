//! Slovenian calendar matching `ql/time/calendars/slovenia.hpp` and `slovenia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Slovenia`] calendar (`QuantLib::Slovenia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SloveniaMarket {
    /// Ljubljana Stock Exchange (default).
    #[default]
    LSE,
}

/// Slovenian calendar (`QuantLib::Slovenia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Slovenia {
    market: SloveniaMarket,
}

impl Slovenia {
    /// Creates a `Slovenia` calendar for the specified `market`.
    pub const fn new(market: SloveniaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> SloveniaMarket {
        self.market
    }
}

impl CalendarImpl for Slovenia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SloveniaMarket::LSE => "Ljubljana stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // New Year's Holiday
            || (d == 2 && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // May Day
            || (d == 1 && m == Month::May)
            // May Day Holiday
            || (d == 2 && m == Month::May)
            // Statehood Day
            || (d == 25 && m == Month::June)
            // Assumption of Mary
            || (d == 15 && m == Month::August)
            // Reformation Day
            || (d == 31 && m == Month::October)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // St. Stephen
            || (d == 26 && m == Month::December)
            // New Year's Eve
            || (d == 31 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Slovenia> for Calendar {
    fn from(c: Slovenia) -> Self {
        Self::from_custom(c)
    }
}
