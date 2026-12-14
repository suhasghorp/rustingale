//! Romanian calendars matching `ql/time/calendars/romania.hpp` and `romania.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, orthodox_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Romania`] calendar (`QuantLib::Romania::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RomaniaMarket {
    /// Public holidays calendar.
    Public,
    /// Bucharest Stock Exchange (default).
    #[default]
    BVB,
}

/// Romanian calendar (`QuantLib::Romania`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Romania {
    market: RomaniaMarket,
}

impl Romania {
    /// Creates a `Romania` calendar for the specified `market`.
    pub const fn new(market: RomaniaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> RomaniaMarket {
        self.market
    }
}

fn is_public_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();
    let em = orthodox_easter_monday(y).unwrap_or(-100);

    !(is_western_weekend(w)
        // New Year's Day
        || (d == 1 && m == Month::January)
        // Day after New Year's Day
        || (d == 2 && m == Month::January)
        // Unification Day
        || (d == 24 && m == Month::January)
        // Orthodox Easter Monday
        || (dd == em)
        // Labour Day
        || (d == 1 && m == Month::May)
        // Pentecost
        || (dd == em + 49)
        // Children's Day (since 2017)
        || (d == 1 && m == Month::June && y >= 2017)
        // St Mary's Day
        || (d == 15 && m == Month::August)
        // Feast of St Andrew
        || (d == 30 && m == Month::November)
        // National Day
        || (d == 1 && m == Month::December)
        // Christmas
        || (d == 25 && m == Month::December)
        // 2nd Day of Christmas
        || (d == 26 && m == Month::December))
}

impl CalendarImpl for Romania {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            RomaniaMarket::Public => "Romania",
            RomaniaMarket::BVB => "Bucharest stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        if !is_public_business_day(date) {
            return false;
        }
        match self.market {
            RomaniaMarket::Public => true,
            RomaniaMarket::BVB => {
                let (y, m, d) = date.ymd();
                // One-off closing days
                !(matches!(d, 24 | 31) && m == Month::December && y == 2014)
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Romania> for Calendar {
    fn from(c: Romania) -> Self {
        Self::from_custom(c)
    }
}
