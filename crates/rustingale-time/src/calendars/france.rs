//! French calendars matching `ql/time/calendars/france.hpp` and `france.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`France`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FranceMarket {
    /// Generic settlement calendar (default).
    #[default]
    Settlement,
    /// Paris stock-exchange calendar.
    Exchange,
}

/// French calendar (`QuantLib::France`).
///
/// Supports `Settlement` (`"French settlement"`) and `Exchange` (`"Paris stock exchange"`) markets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct France {
    market: FranceMarket,
}

impl France {
    /// Creates a [`France`] calendar for the given `market`.
    pub const fn new(market: FranceMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> FranceMarket {
        self.market
    }
}

impl CalendarImpl for France {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            FranceMarket::Settlement => "French settlement",
            FranceMarket::Exchange => "Paris stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = match self.market {
            FranceMarket::Settlement => {
                self.is_weekend(w)
                    // Jour de l'An
                    || (d == 1 && m == Month::January)
                    // Lundi de Pâques
                    || (dd == em)
                    // Fête du Travail
                    || (d == 1 && m == Month::May)
                    // Victoire 1945
                    || (d == 8 && m == Month::May)
                    // Ascension
                    || (d == 10 && m == Month::May)
                    // Pentecôte
                    || (d == 21 && m == Month::May)
                    // Fête nationale
                    || (d == 14 && m == Month::July)
                    // Assomption
                    || (d == 15 && m == Month::August)
                    // Toussaint
                    || (d == 1 && m == Month::November)
                    // Armistice 1918
                    || (d == 11 && m == Month::November)
                    // Noël
                    || (d == 25 && m == Month::December)
            }
            FranceMarket::Exchange => {
                self.is_weekend(w)
                    // Jour de l'An
                    || (d == 1 && m == Month::January)
                    // Good Friday
                    || (dd == em - 3)
                    // Easter Monday
                    || (dd == em)
                    // Labor Day
                    || (d == 1 && m == Month::May)
                    // Christmas Eve
                    || (d == 24 && m == Month::December)
                    // Christmas Day
                    || (d == 25 && m == Month::December)
                    // Boxing Day
                    || (d == 26 && m == Month::December)
                    // New Year's Eve
                    || (d == 31 && m == Month::December)
            }
        };

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<France> for Calendar {
    fn from(c: France) -> Self {
        Self::from_repr(CalendarRepr::France(c))
    }
}
