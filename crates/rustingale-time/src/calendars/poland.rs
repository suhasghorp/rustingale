//! Polish calendars matching `ql/time/calendars/poland.hpp` and `poland.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Poland`] calendar (`QuantLib::Poland::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PolandMarket {
    /// Generic Polish settlement calendar (default).
    #[default]
    Settlement,
    /// Warsaw Stock Exchange calendar.
    WSE,
}

/// Polish calendar (`QuantLib::Poland`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Poland {
    market: PolandMarket,
}

impl Poland {
    /// Creates a `Poland` calendar for the specified `market`.
    pub const fn new(market: PolandMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> PolandMarket {
        self.market
    }
}

fn is_settlement_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();
    let em = western_easter_monday(y).unwrap_or(-100);

    !(is_western_weekend(w)
        // Easter Monday
        || (dd == em)
        // Corpus Christi
        || (dd == em + 59)
        // New Year's Day
        || (d == 1 && m == Month::January)
        // Epiphany (since 2011)
        || (d == 6 && m == Month::January && y >= 2011)
        // May Day
        || (d == 1 && m == Month::May)
        // Constitution Day
        || (d == 3 && m == Month::May)
        // Assumption of the Blessed Virgin Mary
        || (d == 15 && m == Month::August)
        // All Saints Day
        || (d == 1 && m == Month::November)
        // Independence Day
        || (d == 11 && m == Month::November)
        // Christmas
        || (d == 25 && m == Month::December)
        // 2nd Day of Christmas
        || (d == 26 && m == Month::December))
}

impl CalendarImpl for Poland {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            PolandMarket::Settlement => "Poland Settlement",
            PolandMarket::WSE => "Warsaw stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.market {
            PolandMarket::Settlement => is_settlement_business_day(date),
            PolandMarket::WSE => {
                // Additional holidays for Warsaw Stock Exchange
                let d = date.day_of_month();
                let m = date.month();
                if matches!(d, 24 | 31) && m == Month::December {
                    return false;
                }
                is_settlement_business_day(date)
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Poland> for Calendar {
    fn from(c: Poland) -> Self {
        Self::from_custom(c)
    }
}
