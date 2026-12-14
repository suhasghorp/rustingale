//! Croatian calendars matching `ql/time/calendars/croatia.hpp` and `croatia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Croatia`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CroatiaMarket {
    /// Zagreb stock exchange (default).
    #[default]
    ZSE,
}

/// Croatian calendar (`QuantLib::Croatia`).
///
/// Holidays for the Zagreb stock exchange (`ZSE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Croatia {
    market: CroatiaMarket,
}

impl Croatia {
    /// Creates a [`Croatia`] calendar for the given `market`.
    pub const fn new(market: CroatiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> CroatiaMarket {
        self.market
    }
}

impl CalendarImpl for Croatia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            CroatiaMarket::ZSE => "Zagreb stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Epiphany
            || (d == 6 && m == Month::January)
            // Good Friday
            || (dd == em - 3 && y >= 2016)
            // Easter Monday
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // National Day
            || (d == 30 && m == Month::May)
            // Corpus Christi
            || (dd == em + 59)
            // Anti-Fascist Struggle Day
            || (d == 22 && m == Month::June)
            // Victory and Homeland Thanksgiving Day and the Day of Croatian Defenders
            || (d == 5 && m == Month::August)
            // Assumption of Mary
            || (d == 15 && m == Month::August)
            // Remembrance Day for the Victims of the Vukovar and Škabrnja War Memorials
            || (d == 18 && m == Month::November)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // St. Stephen
            || (d == 26 && m == Month::December)
            // New Year's Eve
            || (d == 31 && m == Month::December);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Croatia> for Calendar {
    fn from(c: Croatia) -> Self {
        Self::from_custom(c)
    }
}
