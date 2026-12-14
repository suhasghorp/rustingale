//! New Zealand calendars matching `ql/time/calendars/newzealand.hpp` and `newzealand.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`NewZealand`] calendar (`QuantLib::NewZealand::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NewZealandMarket {
    /// Wellington regional calendar (default).
    #[default]
    Wellington,
    /// Auckland regional calendar.
    Auckland,
}

/// New Zealand calendar (`QuantLib::NewZealand`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NewZealand {
    market: NewZealandMarket,
}

impl NewZealand {
    /// Creates a `NewZealand` calendar for the specified `market`.
    pub const fn new(market: NewZealandMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> NewZealandMarket {
        self.market
    }
}

/// Returns `true` if `(d, m, y)` is an official Matariki holiday (2022–2052).
const fn is_matariki(d: Day, m: Month, y: Year) -> bool {
    match m {
        Month::June => matches!(
            (d, y),
            (20, 2025)
                | (21, 2030 | 2052)
                | (24, 2022 | 2033 | 2044)
                | (25, 2027 | 2038 | 2049)
                | (28, 2024)
                | (29, 2035 | 2046)
                | (30, 2051)
        ),
        Month::July => matches!(
            (d, y),
            (2, 2032)
                | (3, 2043 | 2048)
                | (6, 2029 | 2040)
                | (7, 2034 | 2045)
                | (10, 2026 | 2037)
                | (11, 2031 | 2042)
                | (14, 2023 | 2028)
                | (15, 2039 | 2050)
                | (18, 2036)
                | (19, 2041 | 2047)
        ),
        _ => false,
    }
}

/// Returns `true` if `date` is a national New Zealand holiday or weekend.
fn is_common_holiday(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();
    let em = western_easter_monday(y).unwrap_or(-100);

    is_western_weekend(w)
        // New Year's Day (possibly moved to Monday or Tuesday)
        || ((d == 1 || (d == 3 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
            && m == Month::January)
        // Day after New Year's Day (possibly moved to Monday or Tuesday)
        || ((d == 2 || (d == 4 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
            && m == Month::January)
        // Waitangi Day, February 6th (possibly moved to Monday since 2013)
        || (d == 6 && m == Month::February)
        || (matches!(d, 7 | 8) && w == Weekday::Monday && m == Month::February && y > 2013)
        // Good Friday
        || (dd == em - 3)
        // Easter Monday
        || (dd == em)
        // ANZAC Day, April 25th (possibly moved to Monday since 2013)
        || (d == 25 && m == Month::April)
        || (matches!(d, 26 | 27) && w == Weekday::Monday && m == Month::April && y > 2013)
        // Queen's Birthday, first Monday in June
        || (d <= 7 && w == Weekday::Monday && m == Month::June)
        // Labour Day, fourth Monday in October
        || ((22..=28).contains(&d) && w == Weekday::Monday && m == Month::October)
        // Christmas, December 25th (possibly Monday or Tuesday)
        || ((d == 25 || (d == 27 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
            && m == Month::December)
        // Boxing Day, December 26th (possibly Monday or Tuesday)
        || ((d == 26 || (d == 28 && matches!(w, Weekday::Monday | Weekday::Tuesday)))
            && m == Month::December)
        // Matariki (official NZ government calendar, 2022–2052)
        || is_matariki(d, m, y)
        // Queen Elizabeth's funeral
        || (d == 26 && m == Month::September && y == 2022)
}

impl CalendarImpl for NewZealand {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            NewZealandMarket::Wellington => "New Zealand (Wellington)",
            NewZealandMarket::Auckland => "New Zealand (Auckland)",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        if is_common_holiday(date) {
            return false;
        }
        let w = date.weekday();
        let d = date.day_of_month();
        let m = date.month();

        match self.market {
            NewZealandMarket::Wellington => {
                // Anniversary Day, Monday nearest January 22nd
                !((19..=25).contains(&d) && w == Weekday::Monday && m == Month::January)
            }
            NewZealandMarket::Auckland => {
                // Anniversary Day, Monday nearest January 29th
                !((d >= 26 && w == Weekday::Monday && m == Month::January)
                    || (d == 1 && w == Weekday::Monday && m == Month::February))
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<NewZealand> for Calendar {
    fn from(c: NewZealand) -> Self {
        Self::from_custom(c)
    }
}
