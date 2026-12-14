//! Mexican calendar matching `ql/time/calendars/mexico.hpp` and `mexico.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Mexico`] calendar (`QuantLib::Mexico::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MexicoMarket {
    /// Mexican Stock Exchange / Bolsa Mexicana de Valores (default).
    #[default]
    BMV,
}

/// Mexican calendar (`QuantLib::Mexico`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mexico {
    market: MexicoMarket,
}

impl Mexico {
    /// Creates a `Mexico` calendar for the specified `market`.
    pub const fn new(market: MexicoMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> MexicoMarket {
        self.market
    }
}

impl CalendarImpl for Mexico {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            MexicoMarket::BMV => "Mexican stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Constitution Day
            || (y <= 2005 && d == 5 && m == Month::February)
            || (y >= 2006 && d <= 7 && w == Weekday::Monday && m == Month::February)
            // Birthday of Benito Juarez
            || (y <= 2005 && d == 21 && m == Month::March)
            || (y >= 2006 && (15..=21).contains(&d) && w == Weekday::Monday && m == Month::March)
            // Holy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Labour Day
            || (d == 1 && m == Month::May)
            // National Day
            || (d == 16 && m == Month::September)
            // Inauguration Day (every sixth year starting 2024)
            || (d == 1 && m == Month::October && y >= 2024 && (y - 2024) % 6 == 0)
            // All Souls Day
            || (d == 2 && m == Month::November)
            // Revolution Day
            || (y <= 2005 && d == 20 && m == Month::November)
            || (y >= 2006
                && (15..=21).contains(&d)
                && w == Weekday::Monday
                && m == Month::November)
            // Our Lady of Guadalupe
            || (d == 12 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Mexico> for Calendar {
    fn from(c: Mexico) -> Self {
        Self::from_custom(c)
    }
}
