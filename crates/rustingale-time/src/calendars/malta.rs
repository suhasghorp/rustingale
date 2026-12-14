//! Maltese calendar matching `ql/time/calendars/malta.hpp` and `malta.cpp`.

use crate::calendar::{Calendar, CalendarImpl, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Malta`] calendar (`QuantLib::Malta::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MaltaMarket {
    /// Malta Stock Exchange (default).
    #[default]
    MSE,
}

/// Maltese calendar (`QuantLib::Malta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Malta {
    market: MaltaMarket,
}

impl Malta {
    /// Creates a `Malta` calendar for the specified `market`.
    pub const fn new(market: MaltaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> MaltaMarket {
        self.market
    }
}

impl CalendarImpl for Malta {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            MaltaMarket::MSE => "Malta Stock Exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);
        let gf = em - 3;

        !(self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // St. Paul's Shipwreck
            || (d == 10 && m == Month::February)
            // St. Joseph's Day
            || (d == 19 && m == Month::March)
            // Freedom Day
            || (d == 31 && m == Month::March)
            // Good Friday
            || (dd == gf)
            // Easter Monday (exchange holiday)
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Imnarja (Feast of Saints Peter & Paul)
            || (d == 29 && m == Month::June)
            // Assumption of Mary
            || (d == 15 && m == Month::August)
            // Our Lady of Victories (Nativity of Mary)
            || (d == 8 && m == Month::September)
            // Independence Day
            || (d == 21 && m == Month::September)
            // Immaculate Conception
            || (d == 8 && m == Month::December)
            // Republic Day
            || (d == 13 && m == Month::December)
            // Christmas Vigil
            || (d == 24 && m == Month::December)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // Boxing Day (occasionally observed by MSE)
            || (d == 26 && m == Month::December)
            // New Year's Eve (non-trading)
            || (d == 31 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        // Matches QuantLib v1.44 `Malta::MseImpl::isWeekend` verbatim.
        matches!(weekday, Weekday::Friday | Weekday::Saturday)
    }
}

impl From<Malta> for Calendar {
    fn from(c: Malta) -> Self {
        Self::from_custom(c)
    }
}
