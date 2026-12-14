//! Czech calendars matching `ql/time/calendars/czechrepublic.hpp` and `czechrepublic.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Month};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`CzechRepublic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CzechRepublicMarket {
    /// Prague stock exchange (default).
    #[default]
    PSE,
}

/// Czech calendar (`QuantLib::CzechRepublic`).
///
/// Holidays for the Prague stock exchange (`PSE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CzechRepublic {
    market: CzechRepublicMarket,
}

impl CzechRepublic {
    /// Creates a [`CzechRepublic`] calendar for the given `market`.
    pub const fn new(market: CzechRepublicMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> CzechRepublicMarket {
        self.market
    }
}

impl CalendarImpl for CzechRepublic {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            CzechRepublicMarket::PSE => "Prague stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Good Friday
            || (dd == em - 3 && y >= 2016)
            // Easter Monday
            || (dd == em)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Liberation Day
            || (d == 8 && m == Month::May)
            // SS. Cyril and Methodius
            || (d == 5 && m == Month::July)
            // Jan Hus Day
            || (d == 6 && m == Month::July)
            // Czech Statehood Day
            || (d == 28 && m == Month::September)
            // Independence Day
            || (d == 28 && m == Month::October)
            // Struggle for Freedom and Democracy Day
            || (d == 17 && m == Month::November)
            // Christmas Eve
            || (d == 24 && m == Month::December)
            // Christmas
            || (d == 25 && m == Month::December)
            // St. Stephen
            || (d == 26 && m == Month::December)
            // Unidentified closing days for stock exchange
            || (d == 2 && m == Month::January && y == 2004)
            || (d == 31 && m == Month::December && y == 2004);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<CzechRepublic> for Calendar {
    fn from(c: CzechRepublic) -> Self {
        Self::from_custom(c)
    }
}
