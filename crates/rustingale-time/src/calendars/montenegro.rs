//! Montenegrin calendar matching `ql/time/calendars/montenegro.hpp` and `montenegro.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Montenegro`] calendar (`QuantLib::Montenegro::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MontenegroMarket {
    /// Montenegro Stock Exchange (default).
    #[default]
    MNSE,
}

/// Montenegrin calendar (`QuantLib::Montenegro`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Montenegro {
    market: MontenegroMarket,
}

impl Montenegro {
    /// Creates a `Montenegro` calendar for the specified `market`.
    pub const fn new(market: MontenegroMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> MontenegroMarket {
        self.market
    }
}

impl CalendarImpl for Montenegro {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            MontenegroMarket::MNSE => "Montenegro Stock Exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let d = date.day_of_month();
        let m = date.month();

        !(self.is_weekend(w)
            // New Year's Day & New Year Holiday
            || ((d == 1 || d == 2) && m == Month::January)
            // Labour Day & Labour Day Holiday
            || ((d == 1 || d == 2) && m == Month::May)
            // Independence Day & Independence Day Holiday
            || ((d == 21 || d == 22) && m == Month::May)
            // Statehood Day & Statehood Day Holiday
            || ((d == 13 || d == 14) && m == Month::July)
            // Njegos Day & Njegos Day Holiday
            || ((d == 13 || d == 14) && m == Month::November))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Montenegro> for Calendar {
    fn from(c: Montenegro) -> Self {
        Self::from_custom(c)
    }
}
