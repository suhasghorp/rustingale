//! Australian calendars matching `ql/time/calendars/australia.hpp` and `australia.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Australia`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AustraliaMarket {
    /// Generic settlement calendar (default).
    #[default]
    Settlement,
    /// Australia ASX calendar.
    ASX,
}

/// Australian calendar (`QuantLib::Australia`).
///
/// Supports `Settlement` (`"Australia settlement"`) and `ASX` (`"Australia exchange"`) markets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Australia {
    market: AustraliaMarket,
}

impl Australia {
    /// Creates an [`Australia`] calendar for the given `market`.
    pub const fn new(market: AustraliaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> AustraliaMarket {
        self.market
    }
}

impl CalendarImpl for Australia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            AustraliaMarket::Settlement => "Australia settlement",
            AustraliaMarket::ASX => "Australia exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_common_holiday = self.is_weekend(w)
            // New Year's Day (possibly moved to Monday)
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::January)
            // Australia Day, January 26th (possibly moved to Monday)
            || ((d == 26 || ((d == 27 || d == 28) && w == Weekday::Monday)) && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // ANZAC Day, April 25th
            || (d == 25 && m == Month::April)
            // Queen's Birthday, second Monday in June
            || ((8..=14).contains(&d) && w == Weekday::Monday && m == Month::June)
            // Christmas, December 25th (possibly Monday or Tuesday)
            || ((d == 25 || (d == 27 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December)
            // Boxing Day, December 26th (possibly Monday or Tuesday)
            || ((d == 26 || (d == 28 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
                && m == Month::December)
            // National Day of Mourning for Her Majesty, September 22 (only 2022)
            || (d == 22 && m == Month::September && y == 2022);

        if is_common_holiday {
            return false;
        }

        match self.market {
            AustraliaMarket::Settlement => {
                // Bank Holiday (first Monday in August) and Labour Day (first Monday in October)
                !(d <= 7 && w == Weekday::Monday && matches!(m, Month::August | Month::October))
            }
            AustraliaMarket::ASX => true,
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Australia> for Calendar {
    fn from(c: Australia) -> Self {
        Self::from_repr(CalendarRepr::Australia(c))
    }
}
