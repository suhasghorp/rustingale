//! Philippine calendar matching `ql/time/calendars/philippines.hpp` and `philippines.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Philippines`] calendar (`QuantLib::Philippines::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PhilippinesMarket {
    /// Philippine Stock Exchange (default).
    #[default]
    PSE,
}

/// Philippine calendar (`QuantLib::Philippines`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Philippines {
    market: PhilippinesMarket,
}

impl Philippines {
    /// Creates a `Philippines` calendar for the specified `market`.
    pub const fn new(market: PhilippinesMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> PhilippinesMarket {
        self.market
    }
}

/// Tabulated holidays that cannot be derived from a rule (2020–2027), sorted by `(year, month, day)`.
const TABULATED_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2020
    (2020, Month::January, 25),  // Chinese New Year
    (2020, Month::February, 25), // EDSA People Power Revolution Anniversary
    (2020, Month::March, 17),    // COVID-19 trading suspension
    (2020, Month::March, 18),    // Market Holiday
    (2020, Month::May, 25),      // Eid'l Fitr
    (2020, Month::July, 31),     // Eid'l Adha
    (2020, Month::November, 2),  // All Souls' Day
    (2020, Month::November, 12), // No Trading
    (2020, Month::December, 24), // Christmas Eve
    // 2021
    (2021, Month::February, 12), // Chinese New Year
    (2021, Month::February, 25), // EDSA People Power Revolution Anniversary
    (2021, Month::May, 13),      // Eid'l Fitr
    (2021, Month::July, 20),     // Eid'l Adha
    // 2022
    (2022, Month::February, 1),   // Chinese New Year
    (2022, Month::February, 25),  // EDSA People Power Revolution Anniversary
    (2022, Month::May, 3),        // Eid'l Fitr
    (2022, Month::May, 9),        // National and local elections
    (2022, Month::July, 10),      // Eid'l Adha
    (2022, Month::September, 26), // No Trading
    (2022, Month::October, 31),   // Additional special (non-working) day
    (2022, Month::December, 26),  // Additional special (non-working) day
    // 2023
    (2023, Month::January, 2),   // Additional special (non-working) day
    (2023, Month::February, 24), // EDSA anniversary, in lieu of February 25th
    (2023, Month::April, 10),    // Araw ng Kagitingan, in lieu of April 9th
    (2023, Month::April, 21),    // Eid'l Fitr
    (2023, Month::June, 28),     // Eid'l Adha
    (2023, Month::October, 30),  // Barangay and Sangguniang Kabataan elections
    (2023, Month::November, 2),  // All Souls' Day
    (2023, Month::November, 27), // Bonifacio Day, in lieu of November 30th
    (2023, Month::December, 26), // Additional special (non-working) day
    // 2024
    (2024, Month::February, 9),  // Additional special (non-working) day
    (2024, Month::February, 10), // Chinese New Year
    (2024, Month::April, 10),    // Eid'l Fitr
    (2024, Month::June, 17),     // Eid'l Adha
    (2024, Month::July, 24),     // Closed - Typhoon
    (2024, Month::August, 23),   // Ninoy Aquino Day, in lieu of August 21st
    (2024, Month::November, 2),  // All Souls' Day
    (2024, Month::December, 24), // Christmas Eve
    // 2025
    (2025, Month::January, 29),  // Chinese New Year
    (2025, Month::April, 1),     // Eid'l Fitr
    (2025, Month::May, 12),      // National and local elections
    (2025, Month::June, 6),      // Eid'l Adha
    (2025, Month::July, 27),     // Founding anniversary of the Iglesia ni Cristo
    (2025, Month::October, 31),  // Additional special (non-working) day
    (2025, Month::December, 24), // Christmas Eve
    // 2026
    (2026, Month::February, 17), // Chinese New Year
    (2026, Month::March, 20),    // Eid'l Fitr
    (2026, Month::May, 27),      // Eid'l Adha
    (2026, Month::November, 2),  // All Souls' Day
    (2026, Month::December, 24), // Christmas Eve
    // 2027
    (2027, Month::February, 6), // Chinese New Year
    (2027, Month::March, 10),   // Eid'l Fitr
    (2027, Month::May, 17),     // Eid'l Adha
];

/// Rule-based holidays moved to another date or turned into a special working day.
const WITHDRAWN_HOLIDAYS: &[(Year, Month, Day)] = &[
    (2021, Month::December, 31), // declared a special working day
    (2023, Month::November, 30), // Bonifacio Day moved to November 27th
    (2024, Month::August, 21),   // Ninoy Aquino Day moved to August 23rd
];

fn is_tabulated_holiday(y: Year, m: Month, d: Day) -> bool {
    TABULATED_HOLIDAYS.binary_search(&(y, m, d)).is_ok()
}

fn is_withdrawn_holiday(y: Year, m: Month, d: Day) -> bool {
    WITHDRAWN_HOLIDAYS.binary_search(&(y, m, d)).is_ok()
}

impl CalendarImpl for Philippines {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            PhilippinesMarket::PSE => "Philippine stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w) {
            return false;
        }

        if is_withdrawn_holiday(y, m, d) {
            return true;
        }

        if (d == 1 && m == Month::January)
            // Maundy Thursday
            || (dd == em - 4)
            // Good Friday
            || (dd == em - 3)
            // Araw ng Kagitingan (Day of Valor)
            || (d == 9 && m == Month::April)
            // Labor Day
            || (d == 1 && m == Month::May)
            // Independence Day
            || (d == 12 && m == Month::June)
            // Ninoy Aquino Day (a special non-working day since RA 9256)
            || (d == 21 && m == Month::August && y >= 2004)
            // National Heroes Day (the last Monday of August)
            || (d >= 25 && m == Month::August && w == Weekday::Monday)
            // All Saints' Day
            || (d == 1 && m == Month::November)
            // Bonifacio Day
            || (d == 30 && m == Month::November)
            // Feast of the Immaculate Conception (since RA 10966)
            || (d == 8 && m == Month::December && y >= 2018)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // Rizal Day
            || (d == 30 && m == Month::December)
            // Last Day of the Year
            || (d == 31 && m == Month::December)
        {
            return false;
        }

        !is_tabulated_holiday(y, m, d)
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Philippines> for Calendar {
    fn from(c: Philippines) -> Self {
        Self::from_custom(c)
    }
}
