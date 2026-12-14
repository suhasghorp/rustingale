//! Austrian calendars matching `ql/time/calendars/austria.hpp` and `austria.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Austria`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AustriaMarket {
    /// Generic settlement calendar (default).
    #[default]
    Settlement,
    /// Vienna stock-exchange calendar.
    Exchange,
}

/// Austrian calendar (`QuantLib::Austria`).
///
/// Supports `Settlement` (`"Austrian settlement"`) and `Exchange` (`"Vienna stock exchange"`)
/// markets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Austria {
    market: AustriaMarket,
}

impl Austria {
    /// Creates an [`Austria`] calendar for the given `market`.
    pub const fn new(market: AustriaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> AustriaMarket {
        self.market
    }
}

impl CalendarImpl for Austria {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            AustriaMarket::Settlement => "Austrian settlement",
            AustriaMarket::Exchange => "Vienna stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = match self.market {
            AustriaMarket::Settlement => {
                self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Epiphany
                    || (d == 6 && m == Month::January)
                    // Easter Monday
                    || (dd == em)
                    // Ascension Thursday
                    || (dd == em + 38)
                    // Whit Monday
                    || (dd == em + 49)
                    // Corpus Christi
                    || (dd == em + 59)
                    // Labour Day
                    || (d == 1 && m == Month::May)
                    // Assumption
                    || (d == 15 && m == Month::August)
                    // National Holiday since 1967
                    || (d == 26 && m == Month::October && y >= 1967)
                    // National Holiday 1919-1934
                    || (d == 12 && m == Month::November && (1919..=1934).contains(&y))
                    // All Saints' Day
                    || (d == 1 && m == Month::November)
                    // Immaculate Conception
                    || (d == 8 && m == Month::December)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // St. Stephen
                    || (d == 26 && m == Month::December)
            }
            AustriaMarket::Exchange => {
                self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Good Friday
                    || (dd == em - 3)
                    // Easter Monday
                    || (dd == em)
                    // Whit Monday
                    || (dd == em + 49)
                    // Labour Day
                    || (d == 1 && m == Month::May)
                    // National Holiday since 1967
                    || (d == 26 && m == Month::October && y >= 1967)
                    // National Holiday 1919-1934
                    || (d == 12 && m == Month::November && (1919..=1934).contains(&y))
                    // Christmas Eve
                    || (d == 24 && m == Month::December)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // St. Stephen
                    || (d == 26 && m == Month::December)
                    // Exchange Holiday
                    || (d == 31 && m == Month::December)
            }
        };

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Austria> for Calendar {
    fn from(c: Austria) -> Self {
        Self::from_custom(c)
    }
}
