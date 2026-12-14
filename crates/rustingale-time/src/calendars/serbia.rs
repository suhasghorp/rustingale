//! Serbian calendar matching `ql/time/calendars/serbia.hpp` and `serbia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Serbia`] calendar (`QuantLib::Serbia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SerbiaMarket {
    /// Belgrade Stock Exchange (default).
    #[default]
    BSE,
}

/// Serbian calendar (`QuantLib::Serbia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Serbia {
    market: SerbiaMarket,
}

impl Serbia {
    /// Creates a `Serbia` calendar for the specified `market`.
    pub const fn new(market: SerbiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> SerbiaMarket {
        self.market
    }
}

impl CalendarImpl for Serbia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SerbiaMarket::BSE => "Belgrade stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year
            || (matches!(d, 1 | 2) && m == Month::January)
            // Serbian Orthodox Christmas
            || (d == 7 && m == Month::January)
            // Serbian Statehood Day
            || (matches!(d, 15 | 16) && m == Month::February)
            // Serbian Statehood Day (observed on Monday Feb 17 when Feb 15-16 fall on Sat-Sun)
            || (d == 17 && m == Month::February && w == Weekday::Monday)
            // Good Friday
            || (dd == em - 3 && y >= 2016)
            // Easter Monday
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Armistice Day in World War I
            || (d == 11 && m == Month::November)
            // Trading system maintenance, statistics and data migration
            || (d == 31 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Serbia> for Calendar {
    fn from(c: Serbia) -> Self {
        Self::from_custom(c)
    }
}
