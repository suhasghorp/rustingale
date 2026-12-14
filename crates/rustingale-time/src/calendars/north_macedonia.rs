//! North Macedonian calendar matching `ql/time/calendars/northmacedonia.hpp` and `northmacedonia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, orthodox_easter_monday};
use crate::calendars::islamic_holidays::{is_eid_al_adha, is_eid_al_fitr};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`NorthMacedonia`] calendar (`QuantLib::NorthMacedonia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NorthMacedoniaMarket {
    /// Macedonian Stock Exchange (default).
    #[default]
    MSE,
}

/// North Macedonian calendar (`QuantLib::NorthMacedonia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NorthMacedonia {
    market: NorthMacedoniaMarket,
}

impl NorthMacedonia {
    /// Creates a `NorthMacedonia` calendar for the specified `market`.
    pub const fn new(market: NorthMacedoniaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> NorthMacedoniaMarket {
        self.market
    }
}

impl CalendarImpl for NorthMacedonia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            NorthMacedoniaMarket::MSE => "Macedonian Stock Exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = orthodox_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            || is_eid_al_fitr(date)
            || is_eid_al_adha(date)
            // New Year
            || (d == 1 && m == Month::January)
            // Orthodox Christmas
            || (d == 7 && m == Month::January)
            // Orthodox Easter Monday
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Saints Cyril and Methodius Day
            || (d == 24 && m == Month::May)
            // Republic Day
            || (d == 2 && m == Month::August)
            // Independence Day
            || (d == 8 && m == Month::September)
            // Day of People's Uprising
            || (d == 11 && m == Month::October)
            // Day of the Macedonian Revolutionary Struggle
            || (d == 23 && m == Month::October)
            // Saint Clement of Ohrid Day
            || (d == 8 && m == Month::December))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<NorthMacedonia> for Calendar {
    fn from(c: NorthMacedonia) -> Self {
        Self::from_custom(c)
    }
}
