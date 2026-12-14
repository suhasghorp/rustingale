//! Canadian calendars matching `ql/time/calendars/canada.hpp` and `canada.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Canada`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CanadaMarket {
    /// Generic settlement calendar (default).
    #[default]
    Settlement,
    /// Toronto stock exchange calendar.
    TSX,
}

/// Canadian calendar (`QuantLib::Canada`).
///
/// Supports `Settlement` (`"Canada"`) and `TSX` (`"TSX"`) markets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Canada {
    market: CanadaMarket,
}

impl Canada {
    /// Creates a [`Canada`] calendar for the given `market`.
    pub const fn new(market: CanadaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> CanadaMarket {
        self.market
    }
}

impl CalendarImpl for Canada {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            CanadaMarket::Settlement => "Canada",
            CanadaMarket::TSX => "TSX",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_common_holiday = self.is_weekend(w)
            // New Year's Day (possibly moved to Monday)
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::January)
            // Family Day (third Monday in February, since 2008)
            || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::February && y >= 2008)
            // Good Friday
            || (dd == em - 3)
            // The Monday on or preceding 24 May (Victoria Day)
            || ((18..=24).contains(&d) && w == Weekday::Monday && m == Month::May)
            // July 1st, possibly moved to Monday (Canada Day)
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::July)
            // First Monday of August (Provincial Holiday)
            || (d <= 7 && w == Weekday::Monday && m == Month::August)
            // First Monday of September (Labor Day)
            || (d <= 7 && w == Weekday::Monday && m == Month::September)
            // Second Monday of October (Thanksgiving Day)
            || ((8..=14).contains(&d) && w == Weekday::Monday && m == Month::October)
            // Christmas (possibly moved to Monday or Tuesday)
            || ((d == 25 || (d == 27 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December)
            // Boxing Day (possibly moved to Monday or Tuesday)
            || ((d == 26 || (d == 28 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December);

        if is_common_holiday {
            return false;
        }

        match self.market {
            CanadaMarket::Settlement => {
                let is_settlement_only_holiday =
                    // September 30th, possibly moved to Monday
                    // (National Day for Truth and Reconciliation, since 2021)
                    (((d == 30 && m == Month::September)
                        || (d <= 2 && m == Month::October && w == Weekday::Monday))
                        && y >= 2021)
                    // November 11th (possibly moved to Monday)
                    || ((d == 11 || ((d == 12 || d == 13) && w == Weekday::Monday))
                        && m == Month::November);
                !is_settlement_only_holiday
            }
            CanadaMarket::TSX => true,
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Canada> for Calendar {
    fn from(c: Canada) -> Self {
        Self::from_repr(CalendarRepr::Canada(c))
    }
}
