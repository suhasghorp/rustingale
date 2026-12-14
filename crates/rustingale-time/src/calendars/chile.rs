//! Chilean calendars matching `ql/time/calendars/chile.hpp` and `chile.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`Chile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ChileMarket {
    /// Santiago Stock Exchange (default).
    #[default]
    SSE,
}

/// Chilean calendar (`QuantLib::Chile`).
///
/// Holidays for the Santiago Stock Exchange (`SSE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Chile {
    market: ChileMarket,
}

impl Chile {
    /// Creates a [`Chile`] calendar for the given `market`.
    pub const fn new(market: ChileMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> ChileMarket {
        self.market
    }
}

/// Celebrated on the Winter Solstice day, except in 2021, when it was the day after.
fn is_aboriginal_people_day(d: Day, m: Month, y: Year) -> bool {
    #[rustfmt::skip]
    const ABORIGINAL_PEOPLE_DAY: [u8; 179] = [
            21, 21, 21, 20, 20, 21, 21, 20, 20,   // 2021-2029
        21, 21, 20, 20, 21, 21, 20, 20, 21, 21,   // 2030-2039
        20, 20, 21, 21, 20, 20, 21, 21, 20, 20,   // 2040-2049
        20, 21, 20, 20, 20, 21, 20, 20, 20, 21,   // 2050-2059
        20, 20, 20, 21, 20, 20, 20, 21, 20, 20,   // 2060-2069
        20, 21, 20, 20, 20, 21, 20, 20, 20, 20,   // 2070-2079
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20,   // 2080-2089
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20,   // 2090-2099
        21, 21, 21, 21, 21, 21, 21, 21, 20, 21,   // 2100-2109
        21, 21, 20, 21, 21, 21, 20, 21, 21, 21,   // 2110-2119
        20, 21, 21, 21, 20, 21, 21, 21, 20, 21,   // 2120-2129
        21, 21, 20, 21, 21, 21, 20, 20, 21, 21,   // 2130-2139
        20, 20, 21, 21, 20, 20, 21, 21, 20, 20,   // 2140-2149
        21, 21, 20, 20, 21, 21, 20, 20, 21, 21,   // 2150-2159
        20, 20, 21, 21, 20, 20, 21, 21, 20, 20,   // 2160-2169
        20, 21, 20, 20, 20, 21, 20, 20, 20, 21,   // 2170-2179
        20, 20, 20, 21, 20, 20, 20, 21, 20, 20,   // 2180-2189
        20, 21, 20, 20, 20, 21, 20, 20, 20, 20,   // 2190-2199
    ];
    m == Month::June
        && (2021..=2199).contains(&y)
        && d == Day::from(ABORIGINAL_PEOPLE_DAY[(y - 2021) as usize])
}

impl CalendarImpl for Chile {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            ChileMarket::SSE => "Santiago Stock Exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();
        let dd = date.day_of_year();
        let em = western_easter_monday(y).unwrap_or(-100);

        let is_holiday = self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            || (d == 2 && m == Month::January && w == Weekday::Monday && y > 2016)
            // Papal visit in 2018
            || (d == 16 && m == Month::January && y == 2018)
            // Good Friday
            || (dd == em - 3)
            // Easter Saturday
            || (dd == em - 2)
            // Census Day in 2017
            || (d == 19 && m == Month::April && y == 2017)
            // Labour Day
            || (d == 1 && m == Month::May)
            // Navy Day
            || (d == 21 && m == Month::May)
            // Day of Aboriginal People
            || is_aboriginal_people_day(d, m, y)
            // St. Peter and St. Paul
            || ((26..=29).contains(&d) && m == Month::June && w == Weekday::Monday)
            || (d == 2 && m == Month::July && w == Weekday::Monday)
            // Our Lady of Mount Carmel
            || (d == 16 && m == Month::July)
            // Assumption Day
            || (d == 15 && m == Month::August)
            // Independence Day
            || (d == 16 && m == Month::September && y == 2022)
            || (d == 17
                && m == Month::September
                && ((w == Weekday::Monday && y >= 2007) || (w == Weekday::Friday && y > 2016)))
            || (d == 18 && m == Month::September)
            // Army Day
            || (d == 19 && m == Month::September)
            || (d == 20 && m == Month::September && w == Weekday::Friday && y >= 2007)
            // Discovery of Two Worlds
            || ((9..=12).contains(&d) && m == Month::October && w == Weekday::Monday)
            || (d == 15 && m == Month::October && w == Weekday::Monday)
            // Reformation Day
            || (((d == 27 && m == Month::October && w == Weekday::Friday)
                || (d == 31
                    && m == Month::October
                    && !matches!(w, Weekday::Tuesday | Weekday::Wednesday))
                || (d == 2 && m == Month::November && w == Weekday::Friday))
                && y >= 2008)
            // All Saints' Day
            || (d == 1 && m == Month::November)
            // Immaculate Conception
            || (d == 8 && m == Month::December)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // New Year's Eve
            || (d == 31 && m == Month::December);

        !is_holiday
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Chile> for Calendar {
    fn from(c: Chile) -> Self {
        Self::from_custom(c)
    }
}
