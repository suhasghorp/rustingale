//! Uzbekistan calendar matching `ql/time/calendars/uzbekistan.hpp` and
//! `ql/time/calendars/uzbekistan.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::calendars::islamic_holidays::{is_eid_al_adha, is_eid_al_fitr};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`Uzbekistan`] calendar (`QuantLib::Uzbekistan::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UzbekistanMarket {
    /// Uzbekistan Stock Exchange (`Uzbekistan Stock Exchange`).
    #[default]
    UZSE,
}

/// Uzbekistan calendar (`QuantLib::Uzbekistan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Uzbekistan {
    market: UzbekistanMarket,
}

impl Uzbekistan {
    /// Creates a new `Uzbekistan` calendar for the given market.
    pub const fn new(market: UzbekistanMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> UzbekistanMarket {
        self.market
    }
}

impl CalendarImpl for Uzbekistan {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            UzbekistanMarket::UZSE => "Uzbekistan Stock Exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let d = date.day_of_month();
        let m = date.month();

        if self.is_weekend(w)
            || is_eid_al_fitr(date)
            || is_eid_al_adha(date)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // International Women's Day
            || (d == 8 && m == Month::March)
            // Navruz (Persian New Year)
            || (d == 21 && m == Month::March)
            // Day of Remembrance and Honors
            || (d == 9 && m == Month::May)
            // Independence Day
            || (d == 1 && m == Month::September)
            // Teachers' Day
            || (d == 1 && m == Month::October)
            // Constitution Day
            || (d == 8 && m == Month::December)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Uzbekistan> for Calendar {
    fn from(c: Uzbekistan) -> Self {
        Self::from_custom(c)
    }
}
