//! Taiwanese calendars matching `ql/time/calendars/taiwan.hpp` and
//! `ql/time/calendars/taiwan.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`Taiwan`] calendar (`QuantLib::Taiwan::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TaiwanMarket {
    /// Taiwan stock exchange (`Taiwan stock exchange`).
    #[default]
    TSEC,
}

/// Taiwanese calendar (`QuantLib::Taiwan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Taiwan {
    market: TaiwanMarket,
}

impl Taiwan {
    /// Creates a new `Taiwan` calendar for the given market.
    pub const fn new(market: TaiwanMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> TaiwanMarket {
        self.market
    }
}

fn is_year_holiday_2002_to_2014(d: Day, m: Month, y: Year) -> bool {
    match y {
        2002 => {
            // Chinese Lunar New Year; Tomb Sweeping Day
            ((9..=17).contains(&d) && matches!(m, Month::February))
                || (d == 5 && matches!(m, Month::April))
        }
        2003 => {
            // Chinese Lunar New Year; Dragon Boat Festival; Moon Festival
            (d >= 31 && matches!(m, Month::January))
                || (d <= 5 && matches!(m, Month::February))
                || (d == 4 && matches!(m, Month::June))
                || (d == 11 && matches!(m, Month::September))
        }
        2004 => {
            // Chinese Lunar New Year; Dragon Boat Festival; Moon Festival
            ((21..=26).contains(&d) && matches!(m, Month::January))
                || (d == 22 && matches!(m, Month::June))
                || (d == 28 && matches!(m, Month::September))
        }
        2005 => {
            // Chinese Lunar New Year; Tomb Sweeping Day; make up for Labor Day
            ((6..=13).contains(&d) && matches!(m, Month::February))
                || (d == 5 && matches!(m, Month::April))
                || (d == 2 && matches!(m, Month::May))
        }
        2006 => {
            // Chinese Lunar New Year; Tomb Sweeping Day; Dragon Boat Festival; Moon Festival
            (d >= 28 && matches!(m, Month::January))
                || (d <= 5 && matches!(m, Month::February))
                || (d == 5 && matches!(m, Month::April))
                || (d == 31 && matches!(m, Month::May))
                || (d == 6 && matches!(m, Month::October))
        }
        2007 => {
            // Chinese Lunar New Year; Tomb Sweeping Day & adjusted; Dragon Boat & adjusted; Moon Festival & adjusted
            ((17..=25).contains(&d) && matches!(m, Month::February))
                || ((5..=6).contains(&d) && matches!(m, Month::April))
                || ((18..=19).contains(&d) && matches!(m, Month::June))
                || ((24..=25).contains(&d) && matches!(m, Month::September))
        }
        2008 => {
            // Chinese Lunar New Year; Tomb Sweeping Day
            ((4..=11).contains(&d) && matches!(m, Month::February))
                || (d == 4 && matches!(m, Month::April))
        }
        2009 => {
            // Public holiday; Chinese Lunar New Year; Tomb Sweeping Day; Dragon Boat Festival; Moon Festival
            ((d == 2 || d >= 24) && matches!(m, Month::January))
                || (d == 4 && matches!(m, Month::April))
                || ((28..=29).contains(&d) && matches!(m, Month::May))
                || (d == 3 && matches!(m, Month::October))
        }
        2010 => {
            // Chinese Lunar New Year; Tomb Sweeping Day; Dragon Boat Festival; Moon Festival
            ((13..=21).contains(&d) && matches!(m, Month::January))
                || (d == 5 && matches!(m, Month::April))
                || (d == 16 && matches!(m, Month::May))
                || (d == 22 && matches!(m, Month::September))
        }
        2011 => {
            // Spring Festival; Children's Day; Tomb Sweeping Day; Labour Day; Dragon Boat Festival; Mid-Autumn Festival
            ((2..=7).contains(&d) && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 2 && matches!(m, Month::May))
                || (d == 6 && matches!(m, Month::June))
                || (d == 12 && matches!(m, Month::September))
        }
        2012 => {
            // Spring Festival; Peace Memorial Day; Children's/Tomb Sweeping Day; Labour Day;
            // Dragon Boat Festival; Mid-Autumn Festival; Founding of the Republic of China
            ((23..=27).contains(&d) && matches!(m, Month::January))
                || (d == 27 && matches!(m, Month::February))
                || (d == 4 && matches!(m, Month::April))
                || (d == 1 && matches!(m, Month::May))
                || (d == 23 && matches!(m, Month::June))
                || (d == 30 && matches!(m, Month::September))
                || (d == 31 && matches!(m, Month::December))
        }
        2013 => {
            // Spring Festival; Children's Day; Tomb Sweeping Day; Labour Day; Dragon Boat Festival; Mid-Autumn Festival
            ((10..=15).contains(&d) && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 1 && matches!(m, Month::May))
                || (d == 12 && matches!(m, Month::June))
                || ((19..=20).contains(&d) && matches!(m, Month::September))
        }
        2014 => {
            // Lunar New Year & Spring Festival; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; Mid-Autumn Festival
            ((28..=31).contains(&d) && matches!(m, Month::January))
                || (d <= 4 && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 2 && matches!(m, Month::June))
                || (d == 8 && matches!(m, Month::September))
        }
        _ => false,
    }
}

fn is_year_holiday_2015_to_2026(d: Day, m: Month, y: Year) -> bool {
    match y {
        2015 => {
            // Adjusted holidays and Lunar New Year
            (d == 2 && matches!(m, Month::January))
                || (((18..=23).contains(&d) || d == 27) && matches!(m, Month::February))
                || ((d == 3 || d == 6) && matches!(m, Month::April))
                || (d == 19 && matches!(m, Month::June))
                || (d == 28 && matches!(m, Month::September))
                || (d == 9 && matches!(m, Month::October))
        }
        2016 => {
            // Lunar New Year; Children's Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted holidays
            (((8..=12).contains(&d) || d == 29) && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 2 && matches!(m, Month::May))
                || ((9..=10).contains(&d) && matches!(m, Month::June))
                || ((15..=16).contains(&d) && matches!(m, Month::September))
        }
        2017 => {
            // Lunar New Year; Children's Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted holidays
            ((d == 2 || d >= 27) && matches!(m, Month::January))
                || ((d == 1 || d == 27) && matches!(m, Month::February))
                || ((3..=4).contains(&d) && matches!(m, Month::April))
                || ((29..=30).contains(&d) && matches!(m, Month::May))
                || ((d == 4 || d == 9) && matches!(m, Month::October))
        }
        2018 => {
            // Lunar New Year; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted
            ((15..=20).contains(&d) && matches!(m, Month::February))
                || ((4..=6).contains(&d) && matches!(m, Month::April))
                || (d == 18 && matches!(m, Month::June))
                || (d == 24 && matches!(m, Month::September))
                || (d == 31 && matches!(m, Month::December))
        }
        2019 => {
            // Lunar New Year; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted
            ((4..=8).contains(&d) && matches!(m, Month::February))
                || (d == 1 && matches!(m, Month::March))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 7 && matches!(m, Month::June))
                || (d == 13 && matches!(m, Month::September))
                || (d == 11 && matches!(m, Month::October))
        }
        2020 => {
            // Lunar New Year; Dragon Boat Festival; Mid-Autumn Festival; adjusted holidays
            ((23..=29).contains(&d) && matches!(m, Month::January))
                || ((2..=3).contains(&d) && matches!(m, Month::April))
                || ((25..=26).contains(&d) && matches!(m, Month::June))
                || (matches!(d, 1 | 2 | 9) && matches!(m, Month::October))
        }
        2021 => {
            // Lunar New Year; Children's Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted holidays
            ((10..=16).contains(&d) && matches!(m, Month::February))
                || (d == 1 && matches!(m, Month::March))
                || (matches!(d, 2 | 5 | 30) && matches!(m, Month::April))
                || (d == 14 && matches!(m, Month::June))
                || ((20..=21).contains(&d) && matches!(m, Month::September))
                || (d == 11 && matches!(m, Month::October))
                || (d == 31 && matches!(m, Month::December))
        }
        2022 => {
            // Lunar New Year; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; adjusted holidays
            (d == 31 && matches!(m, Month::January))
                || (d <= 4 && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 2 && matches!(m, Month::May))
                || (d == 3 && matches!(m, Month::June))
                || (d == 9 && matches!(m, Month::September))
        }
        2023 => {
            // Lunar New Year; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted
            ((d == 2 || (20..=27).contains(&d)) && matches!(m, Month::January))
                || (d == 27 && matches!(m, Month::February))
                || ((3..=5).contains(&d) && matches!(m, Month::April))
                || ((22..=23).contains(&d) && matches!(m, Month::June))
                || (d == 29 && matches!(m, Month::September))
                || (d == 9 && matches!(m, Month::October))
        }
        2024 => {
            // Lunar New Year; Children's Day; Tomb Sweeping Day; Dragon Boat Festival; Mid-Autumn Festival; adjusted
            ((8..=14).contains(&d) && matches!(m, Month::February))
                || ((4..=5).contains(&d) && matches!(m, Month::April))
                || (d == 10 && matches!(m, Month::June))
                || (d == 17 && matches!(m, Month::September))
        }
        2025 => {
            // Lunar New Year; Children's Day & Tomb-sweeping Day; Mid-Autumn Festival; adjusted holidays
            (((23..=24).contains(&d) || (27..=31).contains(&d)) && matches!(m, Month::January))
                || ((3..=4).contains(&d) && matches!(m, Month::April))
                || (d == 30 && matches!(m, Month::May))
                || (d == 6 && matches!(m, Month::October))
        }
        2026 => {
            // Lunar New Year; Dragon Boat Festival; Mid-Autumn Festival; adjusted holidays
            (((12..=13).contains(&d) || (16..=20).contains(&d) || d == 27)
                && matches!(m, Month::February))
                || ((d == 3 || d == 6) && matches!(m, Month::April))
                || (d == 19 && matches!(m, Month::June))
                || (d == 25 && matches!(m, Month::September))
                || (d == 9 && matches!(m, Month::October))
        }
        _ => false,
    }
}

impl CalendarImpl for Taiwan {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            TaiwanMarket::TSEC => "Taiwan stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Peace Memorial Day
            || (d == 28 && m == Month::February)
            // Labor Day
            || (d == 1 && m == Month::May)
            // Double Tenth
            || (d == 10 && m == Month::October)
            || is_year_holiday_2002_to_2014(d, m, y)
            || is_year_holiday_2015_to_2026(d, m, y)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Taiwan> for Calendar {
    fn from(c: Taiwan) -> Self {
        Self::from_custom(c)
    }
}
