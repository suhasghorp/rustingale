//! United Kingdom calendars matching `ql/time/calendars/unitedkingdom.hpp` and
//! `ql/time/calendars/unitedkingdom.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`UnitedKingdom`] calendar (`QuantLib::UnitedKingdom::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnitedKingdomMarket {
    /// Generic settlement calendar (`UK settlement`).
    #[default]
    Settlement,
    /// London stock-exchange calendar (`London stock exchange`).
    Exchange,
    /// London metals-exchange calendar (`London metals exchange`).
    Metals,
}

/// United Kingdom calendar (`QuantLib::UnitedKingdom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitedKingdom {
    market: UnitedKingdomMarket,
}

impl UnitedKingdom {
    /// Creates a new `UnitedKingdom` calendar for the given market.
    pub const fn new(market: UnitedKingdomMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> UnitedKingdomMarket {
        self.market
    }
}

const fn is_bank_holiday(d: Day, w: Weekday, m: Month, y: Year) -> bool {
    // First Monday of May (Early May Bank Holiday), moved to May 8th in 1995 and 2020 for V.E. Day
    (d <= 7 && matches!(w, Weekday::Monday) && matches!(m, Month::May) && y != 1995 && y != 2020)
        || (d == 8 && matches!(m, Month::May) && (y == 1995 || y == 2020))
        // Last Monday of May (Spring Bank Holiday), moved in 2002, 2012, and 2022 for Jubilees
        || (d >= 25
            && matches!(w, Weekday::Monday)
            && matches!(m, Month::May)
            && y != 2002
            && y != 2012
            && y != 2022)
        || ((d == 3 || d == 4) && matches!(m, Month::June) && y == 2002)
        || ((d == 4 || d == 5) && matches!(m, Month::June) && y == 2012)
        || ((d == 2 || d == 3) && matches!(m, Month::June) && y == 2022)
        // Last Monday of August (Summer Bank Holiday)
        || (d >= 25 && matches!(w, Weekday::Monday) && matches!(m, Month::August))
        // April 29th, 2011 only (Royal Wedding Bank Holiday)
        || (d == 29 && matches!(m, Month::April) && y == 2011)
        // September 19th, 2022 only (The Queen's Funeral Bank Holiday)
        || (d == 19 && matches!(m, Month::September) && y == 2022)
        // May 8th, 2023 (King Charles III Coronation Bank Holiday)
        || (d == 8 && matches!(m, Month::May) && y == 2023)
}

impl CalendarImpl for UnitedKingdom {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            UnitedKingdomMarket::Settlement => "UK settlement",
            UnitedKingdomMarket::Exchange => "London stock exchange",
            UnitedKingdomMarket::Metals => "London metals exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day (possibly moved to Monday)
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::January)
            // Good Friday
            || dd == em - 3
            // Easter Monday
            || dd == em
            || is_bank_holiday(d, w, m, y)
            // Christmas (possibly moved to Monday or Tuesday)
            || ((d == 25 || (d == 27 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December)
            // Boxing Day (possibly moved to Monday or Tuesday)
            || ((d == 26 || (d == 28 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December)
            // December 31st, 1999 only
            || (d == 31 && m == Month::December && y == 1999)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<UnitedKingdom> for Calendar {
    fn from(c: UnitedKingdom) -> Self {
        Self::from_repr(CalendarRepr::UnitedKingdom(c))
    }
}
