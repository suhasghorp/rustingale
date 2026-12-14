//! Turkish calendar matching `ql/time/calendars/turkey.hpp` and
//! `ql/time/calendars/turkey.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Turkish calendar (`QuantLib::Turkey`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Turkey;

impl Turkey {
    /// Creates a new `Turkey` calendar.
    pub const fn new() -> Self {
        Self
    }
}

fn is_local_holiday_2004_to_2019(d: Day, m: Month, y: Year) -> bool {
    match y {
        2004 => {
            // Kurban; Ramadan
            (matches!(m, Month::February) && d <= 4)
                || (matches!(m, Month::November) && (14..=16).contains(&d))
        }
        2005 => {
            // Kurban; Ramadan
            (matches!(m, Month::January) && (19..=21).contains(&d))
                || (matches!(m, Month::November) && (2..=5).contains(&d))
        }
        2006 => {
            // Kurban; Ramadan; Kurban
            (matches!(m, Month::January) && (10..=13).contains(&d))
                || (matches!(m, Month::October) && (23..=25).contains(&d))
                || (matches!(m, Month::December) && d == 31)
        }
        2007 => {
            // Kurban; Ramadan; Kurban
            (matches!(m, Month::January) && d <= 3)
                || (matches!(m, Month::October) && (12..=14).contains(&d))
                || (matches!(m, Month::December) && (20..=23).contains(&d))
        }
        2008 => {
            // Ramadan; Kurban
            (matches!(m, Month::September) && d == 30)
                || (matches!(m, Month::October) && d <= 2)
                || (matches!(m, Month::December) && (8..=11).contains(&d))
        }
        2009 => {
            // Ramadan; Kurban
            (matches!(m, Month::September) && (20..=22).contains(&d))
                || (matches!(m, Month::November) && (27..=30).contains(&d))
        }
        2010 => {
            // Ramadan; Kurban
            (matches!(m, Month::September) && (9..=11).contains(&d))
                || (matches!(m, Month::November) && (16..=19).contains(&d))
        }
        2011 => {
            (matches!(m, Month::October) && d == 1)
                || (matches!(m, Month::November) && (9..=13).contains(&d))
        }
        2012 => {
            // Ramadan; Kurban
            (matches!(m, Month::August) && (18..=21).contains(&d))
                || (matches!(m, Month::October) && (24..=28).contains(&d))
        }
        2013 => {
            // Ramadan; Kurban; additional holiday for Republic Day
            (matches!(m, Month::August) && (7..=10).contains(&d))
                || (matches!(m, Month::October) && ((14..=18).contains(&d) || d == 28))
        }
        2014 => {
            // Ramadan; Kurban; additional holiday for Republic Day
            (matches!(m, Month::July) && (27..=30).contains(&d))
                || (matches!(m, Month::October) && ((4..=7).contains(&d) || d == 29))
        }
        2015 => {
            // Ramadan; Kurban
            (matches!(m, Month::July) && (17..=19).contains(&d))
                || (matches!(m, Month::October) && (24..=27).contains(&d))
        }
        2016 => {
            // Ramadan; Kurban
            (matches!(m, Month::July) && (5..=7).contains(&d))
                || (matches!(m, Month::September) && (12..=15).contains(&d))
        }
        2017 => {
            // Ramadan; Kurban
            (matches!(m, Month::June) && (25..=27).contains(&d))
                || (matches!(m, Month::September) && (1..=4).contains(&d))
        }
        2018 => {
            // Ramadan; Kurban
            (matches!(m, Month::June) && (15..=17).contains(&d))
                || (matches!(m, Month::August) && (21..=24).contains(&d))
        }
        2019 => {
            // Ramadan; Kurban
            (matches!(m, Month::June) && (4..=6).contains(&d))
                || (matches!(m, Month::August) && (11..=14).contains(&d))
        }
        _ => false,
    }
}

fn is_local_holiday_2020_to_2034(d: Day, m: Month, y: Year) -> bool {
    match y {
        2020 => {
            // Ramadan; Kurban
            (matches!(m, Month::May) && (24..=26).contains(&d))
                || (matches!(m, Month::July) && d == 31)
                || (matches!(m, Month::August) && (1..=3).contains(&d))
        }
        2021 => {
            // Ramadan; Kurban
            (matches!(m, Month::May) && (13..=15).contains(&d))
                || (matches!(m, Month::July) && (20..=23).contains(&d))
        }
        2022 => {
            // Ramadan; Kurban
            (matches!(m, Month::May) && (2..=4).contains(&d))
                || (matches!(m, Month::July) && (9..=12).contains(&d))
        }
        2023 => {
            // Ramadan; Kurban (July 1 is Saturday)
            (matches!(m, Month::April) && (21..=23).contains(&d))
                || (matches!(m, Month::June) && (28..=30).contains(&d))
        }
        2024 => {
            // Ramadan; Kurban
            (matches!(m, Month::April) && (10..=12).contains(&d))
                || (matches!(m, Month::June) && (17..=19).contains(&d))
        }
        2025 => {
            // Ramadan; Kurban
            (matches!(m, Month::March) && d == 31)
                || (matches!(m, Month::April) && (1..=2).contains(&d))
                || (matches!(m, Month::June) && (6..=9).contains(&d))
        }
        2026 => {
            // Ramadan; Kurban
            (matches!(m, Month::March) && (20..=22).contains(&d))
                || (matches!(m, Month::May) && (26..=29).contains(&d))
        }
        2027 => {
            // Ramadan; Kurban
            (matches!(m, Month::March) && (10..=12).contains(&d))
                || (matches!(m, Month::May) && (16..=19).contains(&d))
        }
        2028 => {
            // Ramadan; Kurban
            (matches!(m, Month::February) && (27..=29).contains(&d))
                || (matches!(m, Month::May) && (4..=7).contains(&d))
        }
        2029 => {
            // Ramadan; Kurban
            (matches!(m, Month::February) && (15..=17).contains(&d))
                || (matches!(m, Month::April) && (23..=26).contains(&d))
        }
        2030 => {
            // Ramadan; Kurban
            (matches!(m, Month::February) && (5..=7).contains(&d))
                || (matches!(m, Month::April) && (13..=16).contains(&d))
        }
        2031 => {
            // Ramadan; Kurban
            (matches!(m, Month::January) && (25..=27).contains(&d))
                || (matches!(m, Month::April) && (2..=5).contains(&d))
        }
        2032 => {
            // Ramadan; Kurban
            (matches!(m, Month::January) && (14..=16).contains(&d))
                || (matches!(m, Month::March) && (21..=24).contains(&d))
        }
        2033 => {
            // Ramadan; Kurban
            (matches!(m, Month::January) && (3..=5).contains(&d))
                || (matches!(m, Month::December) && d == 23)
                || (matches!(m, Month::March) && (11..=14).contains(&d))
        }
        2034 => {
            // Ramadan; Kurban
            (matches!(m, Month::December) && (12..=14).contains(&d))
                || (matches!(m, Month::February) && d == 28)
                || (matches!(m, Month::March) && (1..=3).contains(&d))
        }
        _ => false,
    }
}

impl CalendarImpl for Turkey {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Turkey")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // 23 Nisan / National Sovereignty and Children's Day
            || (d == 23 && m == Month::April)
            // 1 May / Labour and Solidarity Day
            || (d == 1 && m == Month::May)
            // 19 May / Youth and Sports Day
            || (d == 19 && m == Month::May)
            // 15 July / Democracy and National Unity Day (since 2017)
            || (d == 15 && m == Month::July && y >= 2017)
            // 30 August / Victory Day
            || (d == 30 && m == Month::August)
            // 29 Ekim / Republic Day
            || (d == 29 && m == Month::October)
            || is_local_holiday_2004_to_2019(d, m, y)
            || is_local_holiday_2020_to_2034(d, m, y)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Turkey> for Calendar {
    fn from(c: Turkey) -> Self {
        Self::from_custom(c)
    }
}
