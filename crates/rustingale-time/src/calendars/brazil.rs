//! Brazilian calendars matching `ql/time/calendars/brazil.hpp` and `brazil.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Brazil`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BrazilMarket {
    /// Generic settlement calendar (default).
    #[default]
    Settlement,
    /// BOVESPA calendar.
    Exchange,
}

/// Brazilian calendar (`QuantLib::Brazil`).
///
/// Supports `Settlement` (`"Brazil"`) and `Exchange` (`"BOVESPA"`) markets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Brazil {
    market: BrazilMarket,
}

impl Brazil {
    /// Creates a [`Brazil`] calendar for the given `market`.
    pub const fn new(market: BrazilMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> BrazilMarket {
        self.market
    }
}

impl CalendarImpl for Brazil {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            BrazilMarket::Settlement => "Brazil",
            BrazilMarket::Exchange => "BOVESPA",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();
        let dd = date.day_of_year();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = match self.market {
            BrazilMarket::Settlement => {
                self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Tiradentes Day
                    || (d == 21 && m == Month::April)
                    // Labor Day
                    || (d == 1 && m == Month::May)
                    // Independence Day
                    || (d == 7 && m == Month::September)
                    // Nossa Sra. Aparecida Day
                    || (d == 12 && m == Month::October)
                    // All Souls Day
                    || (d == 2 && m == Month::November)
                    // Republic Day
                    || (d == 15 && m == Month::November)
                    // Black Awareness Day
                    || (d == 20 && m == Month::November && y >= 2024)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // Passion of Christ
                    || (dd == em - 3)
                    // Carnival
                    || (dd == em - 49 || dd == em - 48)
                    // Corpus Christi
                    || (dd == em + 59)
            }
            BrazilMarket::Exchange => {
                self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Sao Paulo City Day
                    || (d == 25 && m == Month::January && y < 2022)
                    // Tiradentes Day
                    || (d == 21 && m == Month::April)
                    // Labor Day
                    || (d == 1 && m == Month::May)
                    // Revolution Day
                    || (d == 9 && m == Month::July && y < 2022)
                    // Independence Day
                    || (d == 7 && m == Month::September)
                    // Nossa Sra. Aparecida Day
                    || (d == 12 && m == Month::October)
                    // All Souls Day
                    || (d == 2 && m == Month::November)
                    // Republic Day
                    || (d == 15 && m == Month::November)
                    // Black Consciousness Day
                    || (d == 20 && m == Month::November && y >= 2007 && y != 2022 && y != 2023)
                    // Christmas Eve
                    || (d == 24 && m == Month::December)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // Passion of Christ
                    || (dd == em - 3)
                    // Carnival
                    || (dd == em - 49 || dd == em - 48)
                    // Corpus Christi
                    || (dd == em + 59)
                    // Last business day of the year
                    || (m == Month::December && (d == 31 || (d >= 29 && w == Weekday::Friday)))
            }
        };

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Brazil> for Calendar {
    fn from(c: Brazil) -> Self {
        Self::from_repr(CalendarRepr::Brazil(c))
    }
}
