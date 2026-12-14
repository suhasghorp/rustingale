//! South Korean calendars matching `ql/time/calendars/southkorea.hpp` and
//! `ql/time/calendars/southkorea.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`SouthKorea`] calendar (`QuantLib::SouthKorea::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SouthKoreaMarket {
    /// Public holidays (`South-Korean settlement`).
    Settlement,
    /// Korea Exchange (`South-Korea exchange`).
    #[default]
    KRX,
}

/// South Korean calendar (`QuantLib::SouthKorea`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SouthKorea {
    market: SouthKoreaMarket,
}

impl SouthKorea {
    /// Creates a new `SouthKorea` calendar for the given market.
    pub const fn new(market: SouthKoreaMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> SouthKoreaMarket {
        self.market
    }
}

fn is_lunar_new_year(d: Day, m: Month, y: Year) -> bool {
    match y {
        2004 | 2042 => matches!(m, Month::January) && (21..=23).contains(&d),
        2005 => matches!(m, Month::February) && (8..=10).contains(&d),
        2006 | 2025 | 2036 => matches!(m, Month::January) && (28..=30).contains(&d),
        2007 => matches!(m, Month::February) && d == 19,
        2008 => matches!(m, Month::February) && (6..=8).contains(&d),
        2009 => matches!(m, Month::January) && (25..=27).contains(&d),
        2010 | 2048 => matches!(m, Month::February) && (13..=15).contains(&d),
        2011 => matches!(m, Month::February) && (2..=4).contains(&d),
        2012 | 2023 => matches!(m, Month::January) && (23..=24).contains(&d),
        2013 => matches!(m, Month::February) && d == 11,
        2014 => matches!(m, Month::January) && (30..=31).contains(&d),
        2015 => matches!(m, Month::February) && (18..=20).contains(&d),
        2016 => matches!(m, Month::February) && (7..=10).contains(&d),
        2017 => matches!(m, Month::January) && (27..=30).contains(&d),
        2018 => matches!(m, Month::February) && (15..=17).contains(&d),
        2019 => matches!(m, Month::February) && (4..=6).contains(&d),
        2020 => matches!(m, Month::January) && (24..=27).contains(&d),
        2021 => matches!(m, Month::February) && (11..=13).contains(&d),
        2022 | 2033 | 2041 => {
            (matches!(m, Month::January) && d == 31)
                || (matches!(m, Month::February) && (1..=2).contains(&d))
        }
        2024 => matches!(m, Month::February) && (9..=12).contains(&d),
        2026 | 2045 => matches!(m, Month::February) && (16..=18).contains(&d),
        2027 => matches!(m, Month::February) && (8..=9).contains(&d),
        2028 => matches!(m, Month::January) && (26..=28).contains(&d),
        2029 => matches!(m, Month::February) && (12..=14).contains(&d),
        2030 => matches!(m, Month::February) && (4..=5).contains(&d),
        2031 => matches!(m, Month::January) && (22..=24).contains(&d),
        2032 => matches!(m, Month::February) && (10..=12).contains(&d),
        2034 => matches!(m, Month::February) && (20..=21).contains(&d),
        2035 => matches!(m, Month::February) && (7..=9).contains(&d),
        2037 => matches!(m, Month::February) && (16..=17).contains(&d),
        2038 => matches!(m, Month::February) && (3..=5).contains(&d),
        2039 => matches!(m, Month::January) && (24..=26).contains(&d),
        2040 => matches!(m, Month::February) && (13..=14).contains(&d),
        2043 => matches!(m, Month::February) && (9..=11).contains(&d),
        2044 => {
            (matches!(m, Month::January) && (29..=31).contains(&d))
                || (matches!(m, Month::February) && d == 1)
        }
        2046 => matches!(m, Month::February) && (5..=7).contains(&d),
        2047 => matches!(m, Month::January) && (25..=28).contains(&d),
        2049 => matches!(m, Month::February) && (1..=3).contains(&d),
        2050 => matches!(m, Month::January) && (24..=25).contains(&d),
        _ => false,
    }
}

fn is_harvest_moon_day(d: Day, m: Month, y: Year) -> bool {
    match y {
        2004 => matches!(m, Month::September) && (27..=29).contains(&d),
        2005 => matches!(m, Month::September) && (17..=19).contains(&d),
        2006 => matches!(m, Month::October) && (5..=7).contains(&d),
        2007 | 2026 => matches!(m, Month::September) && (24..=26).contains(&d),
        2008 | 2038 => matches!(m, Month::September) && (13..=15).contains(&d),
        2009 => matches!(m, Month::October) && (2..=4).contains(&d),
        2010 | 2048 => matches!(m, Month::September) && (21..=23).contains(&d),
        2011 => matches!(m, Month::September) && (12..=13).contains(&d),
        2012 => matches!(m, Month::October) && d == 1,
        2013 => matches!(m, Month::September) && (18..=20).contains(&d),
        2014 => matches!(m, Month::September) && (8..=10).contains(&d),
        2015 => matches!(m, Month::September) && (28..=29).contains(&d),
        2016 | 2027 => matches!(m, Month::September) && (14..=16).contains(&d),
        2017 => matches!(m, Month::October) && (3..=6).contains(&d),
        2018 => matches!(m, Month::September) && (23..=26).contains(&d),
        2019 => matches!(m, Month::September) && (12..=14).contains(&d),
        2020 | 2031 => {
            (matches!(m, Month::September) && d == 30)
                || (matches!(m, Month::October) && (1..=2).contains(&d))
        }
        2021 | 2040 => matches!(m, Month::September) && (20..=22).contains(&d),
        2022 => matches!(m, Month::September) && (9..=12).contains(&d),
        2023 => matches!(m, Month::September) && (28..=30).contains(&d),
        2024 | 2043 => matches!(m, Month::September) && (16..=18).contains(&d),
        2025 => matches!(m, Month::October) && (6..=8).contains(&d),
        2028 => matches!(m, Month::October) && (2..=5).contains(&d),
        2029 => matches!(m, Month::September) && (21..=24).contains(&d),
        2030 => matches!(m, Month::September) && (11..=13).contains(&d),
        2032 => matches!(m, Month::September) && (20..=21).contains(&d),
        2033 => matches!(m, Month::September) && (7..=9).contains(&d),
        2034 => matches!(m, Month::September) && (26..=28).contains(&d),
        2035 => matches!(m, Month::September) && (17..=18).contains(&d),
        2036 => matches!(m, Month::October) && (3..=7).contains(&d),
        2037 => matches!(m, Month::September) && (23..=25).contains(&d),
        2039 => matches!(m, Month::October) && (3..=5).contains(&d),
        2041 => matches!(m, Month::September) && (9..=11).contains(&d),
        2042 => matches!(m, Month::September) && (29..=30).contains(&d),
        2044 => matches!(m, Month::October) && (4..=6).contains(&d),
        2045 => matches!(m, Month::September) && (25..=27).contains(&d),
        2046 => matches!(m, Month::September) && (14..=17).contains(&d),
        2047 => matches!(m, Month::October) && matches!(d, 4 | 5 | 7),
        2049 => matches!(m, Month::September) && (10..=13).contains(&d),
        2050 => {
            (matches!(m, Month::September) && (29..=30).contains(&d))
                || (matches!(m, Month::October) && d == 1)
        }
        _ => false,
    }
}

fn is_single_day_special_holiday(d: Day, m: Month, y: Year) -> bool {
    const DATES: &[(Day, Month, Year)] = &[
        // Election Days
        (15, Month::April, 2004),    // National Assembly
        (31, Month::May, 2006),      // Regional election
        (19, Month::December, 2007), // Presidency
        (9, Month::April, 2008),     // National Assembly
        (2, Month::June, 2010),      // Local election
        (11, Month::April, 2012),    // National Assembly
        (19, Month::December, 2012), // Presidency
        (4, Month::June, 2014),      // Local election
        (13, Month::April, 2016),    // National Assembly
        (9, Month::May, 2017),       // Presidency
        (13, Month::June, 2018),     // Local election
        (15, Month::April, 2020),    // National Assembly
        (9, Month::March, 2022),     // Presidency
        (1, Month::June, 2022),      // Local election
        (10, Month::April, 2024),    // National Assembly
        // Buddha's Birthday (2004-2050)
        (26, Month::May, 2004),
        (15, Month::May, 2005),
        (5, Month::May, 2006),
        (24, Month::May, 2007),
        (12, Month::May, 2008),
        (2, Month::May, 2009),
        (21, Month::May, 2010),
        (10, Month::May, 2011),
        (28, Month::May, 2012),
        (17, Month::May, 2013),
        (6, Month::May, 2014),
        (25, Month::May, 2015),
        (14, Month::May, 2016),
        (3, Month::May, 2017),
        (22, Month::May, 2018),
        (12, Month::May, 2019),
        (30, Month::April, 2020),
        (19, Month::May, 2021),
        (8, Month::May, 2022),
        (29, Month::May, 2023), // Substitute holiday
        (15, Month::May, 2024),
        (6, Month::May, 2025),
        (25, Month::May, 2026), // Substitute holiday
        (13, Month::May, 2027),
        (2, Month::May, 2028),
        (21, Month::May, 2029), // Substitute holiday
        (9, Month::May, 2030),
        (28, Month::May, 2031),
        (17, Month::May, 2032), // Substitute holiday
        (6, Month::May, 2033),
        (25, Month::May, 2034),
        (15, Month::May, 2035),
        (6, Month::May, 2036), // Substitute holiday
        (22, Month::May, 2037),
        (11, Month::May, 2038),
        (2, Month::May, 2039), // Substitute holiday
        (18, Month::May, 2040),
        (7, Month::May, 2041),
        (26, Month::May, 2042),
        (18, Month::May, 2043), // Substitute holiday
        (6, Month::May, 2044),
        (24, Month::May, 2045),
        (14, Month::May, 2046), // Substitute holiday
        (2, Month::May, 2047),
        (20, Month::May, 2048),
        (10, Month::May, 2049), // Substitute holiday
        (30, Month::May, 2050), // Substitute holiday
        // Special holiday: 70 years from Independence Day
        (14, Month::August, 2015),
        // Special temporary holidays
        (17, Month::August, 2020),
        (2, Month::October, 2023),
        (1, Month::October, 2024),
        (27, Month::January, 2025),
    ];
    DATES.contains(&(d, m, y))
}

fn is_settlement_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    if is_western_weekend(w)
        // New Year's Day
        || (d == 1 && m == Month::January)
        // Independence Day
        || (d == 1 && m == Month::March)
        || (w == Weekday::Monday && (d == 2 || d == 3) && m == Month::March && y > 2021)
        // Arbour Day
        || (d == 5 && m == Month::April && y <= 2005)
        // Labour Day
        || (d == 1 && m == Month::May)
        // Children's Day
        || (d == 5 && m == Month::May)
        || (w == Weekday::Monday && (d == 6 || d == 7) && m == Month::May && y > 2013)
        // Memorial Day
        || (d == 6 && m == Month::June)
        // Constitution Day
        || (d == 17 && m == Month::July && y <= 2007)
        // Liberation Day
        || (d == 15 && m == Month::August)
        || (w == Weekday::Monday && (d == 16 || d == 17) && m == Month::August && y > 2020)
        // National Foundation Day
        || (d == 3 && m == Month::October)
        || (w == Weekday::Monday && (d == 4 || d == 5) && m == Month::October && y > 2020)
        // Christmas Day
        || (d == 25 && m == Month::December)
        || (w == Weekday::Monday && (d == 26 || d == 27) && m == Month::December && y > 2022)
        // Hangul Proclamation of Korea
        || (d == 9 && m == Month::October && y >= 2013)
        || (w == Weekday::Monday && (d == 10 || d == 11) && m == Month::October && y > 2020)
        // Lunar New Year, Harvest Moon Day, Elections, Buddha's Birthday, Special holidays
        || is_lunar_new_year(d, m, y)
        || is_harvest_moon_day(d, m, y)
        || is_single_day_special_holiday(d, m, y)
    {
        return false;
    }
    true
}

impl CalendarImpl for SouthKorea {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SouthKoreaMarket::Settlement => "South-Korean settlement",
            SouthKoreaMarket::KRX => "South-Korea exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        if !is_settlement_business_day(date) {
            return false;
        }
        match self.market {
            SouthKoreaMarket::Settlement => true,
            SouthKoreaMarket::KRX => {
                let d = date.day_of_month();
                let w = date.weekday();
                let m = date.month();
                let y = date.year();

                // Year-end closing
                if (((d == 29 || d == 30) && w == Weekday::Friday) || d == 31)
                    && m == Month::December
                {
                    return false;
                }
                // Occasional closing days (KRX day)
                if (d == 6 && m == Month::May && y == 2016)
                    || (d == 2 && m == Month::October && y == 2017)
                {
                    return false;
                }
                true
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<SouthKorea> for Calendar {
    fn from(c: SouthKorea) -> Self {
        Self::from_custom(c)
    }
}
