//! Italian calendars matching `ql/time/calendars/italy.hpp` and `italy.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Italy`] calendar (`QuantLib::Italy::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ItalyMarket {
    /// Italian public holidays / settlement calendar (default).
    #[default]
    Settlement,
    /// Legacy Milan stock exchange calendar (deprecated in QuantLib v1.44; use TARGET instead).
    Exchange,
}

/// Italian calendar (`QuantLib::Italy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Italy {
    market: ItalyMarket,
}

impl Italy {
    /// Creates an `Italy` calendar for the specified `market`.
    pub const fn new(market: ItalyMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> ItalyMarket {
        self.market
    }
}

impl CalendarImpl for Italy {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            ItalyMarket::Settlement => "Italian settlement",
            ItalyMarket::Exchange => "Milan stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        match self.market {
            ItalyMarket::Settlement => {
                !(self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Epiphany
                    || (d == 6 && m == Month::January)
                    // Easter Monday
                    || (dd == em)
                    // Liberation Day
                    || (d == 25 && m == Month::April)
                    // Labour Day
                    || (d == 1 && m == Month::May)
                    // Republic Day
                    || (d == 2 && m == Month::June && y >= 2000)
                    // Assumption
                    || (d == 15 && m == Month::August)
                    // Saint Francis of Assisi
                    || (d == 4 && m == Month::October && y >= 2026)
                    // All Saints' Day
                    || (d == 1 && m == Month::November)
                    // Immaculate Conception
                    || (d == 8 && m == Month::December)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // St. Stephen
                    || (d == 26 && m == Month::December)
                    // December 31st, 1999 only
                    || (d == 31 && m == Month::December && y == 1999))
            }
            ItalyMarket::Exchange => {
                !(self.is_weekend(w)
                    // New Year's Day
                    || (d == 1 && m == Month::January)
                    // Good Friday
                    || (dd == em - 3)
                    // Easter Monday
                    || (dd == em)
                    // Labour Day
                    || (d == 1 && m == Month::May)
                    // Assumption
                    || (d == 15 && m == Month::August)
                    // Christmas' Eve
                    || (d == 24 && m == Month::December)
                    // Christmas
                    || (d == 25 && m == Month::December)
                    // St. Stephen
                    || (d == 26 && m == Month::December)
                    // New Year's Eve
                    || (d == 31 && m == Month::December))
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Italy> for Calendar {
    fn from(c: Italy) -> Self {
        Self::from_repr(CalendarRepr::Italy(c))
    }
}
