//! German calendars matching `ql/time/calendars/germany.hpp` and `germany.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Germany`] calendar (`QuantLib::Germany::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum GermanyMarket {
    /// Generic German settlement calendar.
    Settlement,
    /// Frankfurt stock exchange (default).
    #[default]
    FrankfurtStockExchange,
    /// Xetra electronic trading system.
    Xetra,
    /// Eurex derivatives exchange.
    Eurex,
    /// Euwax exchange (Boerse Stuttgart).
    Euwax,
}

/// German calendar (`QuantLib::Germany`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Germany {
    market: GermanyMarket,
}

impl Germany {
    /// Creates a `Germany` calendar for the specified `market`.
    pub const fn new(market: GermanyMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> GermanyMarket {
        self.market
    }
}

impl CalendarImpl for Germany {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            GermanyMarket::Settlement => "German settlement",
            GermanyMarket::FrankfurtStockExchange => "Frankfurt stock exchange",
            GermanyMarket::Xetra => "Xetra",
            GermanyMarket::Eurex => "Eurex",
            GermanyMarket::Euwax => "Euwax",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // Boxing Day / Christmas Holiday
            || (d == 26 && m == Month::December)
        {
            return false;
        }

        match self.market {
            GermanyMarket::Settlement => {
                // Ascension Thursday, Whit Monday, Corpus Christi, National Day
                !(dd == em + 38
                    || dd == em + 49
                    || dd == em + 59
                    || (d == 3 && m == Month::October))
            }
            GermanyMarket::FrankfurtStockExchange | GermanyMarket::Xetra => true,
            GermanyMarket::Eurex => {
                // New Year's Eve
                !(d == 31 && m == Month::December)
            }
            GermanyMarket::Euwax => {
                // Whit Monday
                dd != em + 49
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Germany> for Calendar {
    fn from(c: Germany) -> Self {
        Self::from_repr(CalendarRepr::Germany(c))
    }
}
