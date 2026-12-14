//! Slovak calendar matching `ql/time/calendars/slovakia.hpp` and `slovakia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Slovakia`] calendar (`QuantLib::Slovakia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SlovakiaMarket {
    /// Bratislava Stock Exchange (default).
    #[default]
    BSSE,
}

/// Slovak calendar (`QuantLib::Slovakia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Slovakia {
    market: SlovakiaMarket,
}

impl Slovakia {
    /// Creates a `Slovakia` calendar for the specified `market`.
    pub const fn new(market: SlovakiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> SlovakiaMarket {
        self.market
    }
}

impl CalendarImpl for Slovakia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SlovakiaMarket::BSSE => "Bratislava stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Epiphany
            || (d == 6 && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // May Day
            || (d == 1 && m == Month::May)
            // Liberation of the Republic
            || (d == 8 && m == Month::May)
            // SS. Cyril and Methodius
            || (d == 5 && m == Month::July)
            // Slovak National Uprising
            || (d == 29 && m == Month::August)
            // Constitution of the Slovak Republic
            || (d == 1 && m == Month::September)
            // Our Lady of the Seven Sorrows
            || (d == 15 && m == Month::September)
            // All Saints Day
            || (d == 1 && m == Month::November)
            // Freedom and Democracy of the Slovak Republic
            || (d == 17 && m == Month::November)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // St. Stephen
            || (d == 26 && m == Month::December)
            // Unidentified closing days for stock exchange
            || ((24..=31).contains(&d) && m == Month::December && matches!(y, 2004 | 2005)))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Slovakia> for Calendar {
    fn from(c: Slovakia) -> Self {
        Self::from_custom(c)
    }
}
