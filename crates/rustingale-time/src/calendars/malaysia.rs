//! Malaysian calendar matching `ql/time/calendars/malaysia.hpp` and `malaysia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Malaysia`] calendar (`QuantLib::Malaysia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MalaysiaMarket {
    /// Kuala Lumpur Stock Exchange / Bursa Malaysia (default).
    #[default]
    KLSE,
}

/// Malaysian calendar (`QuantLib::Malaysia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Malaysia {
    market: MalaysiaMarket,
}

impl Malaysia {
    /// Creates a `Malaysia` calendar for the specified `market`.
    pub const fn new(market: MalaysiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> MalaysiaMarket {
        self.market
    }
}

/// Chronologically sorted tabulated Malaysian holidays (2015–2027) from QuantLib v1.44.
const KLSE_TABULATED_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2015
    (2015, Month::January, 3),    // Maulidur Rasul
    (2015, Month::February, 2),   // Federal Territory Day
    (2015, Month::February, 3),   // Thaipusam
    (2015, Month::February, 19),  // Chinese New Year
    (2015, Month::February, 20),  // Chinese New Year
    (2015, Month::May, 4),        // Wesak Day
    (2015, Month::June, 6),       // Agong's Birthday
    (2015, Month::July, 4),       // Nuzul Al-Quran
    (2015, Month::July, 17),      // Hari Raya Aidilfitri
    (2015, Month::July, 18),      // Hari Raya Aidilfitri
    (2015, Month::September, 24), // Hari Raya Haji
    (2015, Month::October, 14),   // Awal Muharram
    (2015, Month::November, 10),  // Deepavali
    (2015, Month::December, 24),  // Maulidur Rasul
    // 2016
    (2016, Month::January, 24),   // Thaipusam
    (2016, Month::January, 25),   // Thaipusam
    (2016, Month::February, 8),   // Chinese New Year
    (2016, Month::February, 9),   // Chinese New Year
    (2016, Month::May, 2),        // Labour Day
    (2016, Month::May, 21),       // Wesak Day
    (2016, Month::June, 4),       // Agong's Birthday
    (2016, Month::June, 22),      // Nuzul Al-Quran
    (2016, Month::July, 6),       // Hari Raya Aidilfitri
    (2016, Month::July, 7),       // Hari Raya Aidilfitri
    (2016, Month::September, 12), // Hari Raya Haji
    (2016, Month::October, 2),    // Awal Muharram
    (2016, Month::October, 3),    // Awal Muharram
    (2016, Month::October, 29),   // Deepavali
    (2016, Month::December, 12),  // Maulidur Rasul
    (2016, Month::December, 26),  // Christmas Day (in lieu)
    // 2017
    (2017, Month::January, 2),    // New Year's Day (in lieu)
    (2017, Month::January, 28),   // Chinese New Year
    (2017, Month::January, 29),   // Chinese New Year
    (2017, Month::January, 30),   // Chinese New Year
    (2017, Month::February, 9),   // Thaipusam
    (2017, Month::February, 11),  // Thaipusam
    (2017, Month::April, 24),     // Installation of the 15th Yang di-Pertuan Agong
    (2017, Month::May, 10),       // Wesak Day
    (2017, Month::June, 3),       // Agong's Birthday
    (2017, Month::June, 11),      // Nuzul Al-Quran
    (2017, Month::June, 12),      // Nuzul Al-Quran
    (2017, Month::June, 25),      // Hari Raya Aidilfitri
    (2017, Month::June, 26),      // Hari Raya Aidilfitri
    (2017, Month::June, 27),      // Hari Raya Aidilfitri
    (2017, Month::September, 1),  // Hari Raya Haji
    (2017, Month::September, 4),  // Special holiday, 29th SEA Games
    (2017, Month::September, 22), // Awal Muharram
    (2017, Month::October, 18),   // Deepavali
    (2017, Month::December, 1),   // Maulidur Rasul
    // 2018
    (2018, Month::January, 31),   // Thaipusam
    (2018, Month::February, 16),  // Chinese New Year
    (2018, Month::February, 17),  // Chinese New Year
    (2018, Month::May, 9),        // GE14 polling day
    (2018, Month::May, 10),       // Special Holiday
    (2018, Month::May, 11),       // Special Holiday
    (2018, Month::May, 29),       // Wesak Day
    (2018, Month::June, 2),       // Nuzul Al-Quran
    (2018, Month::June, 15),      // Hari Raya Aidilfitri
    (2018, Month::June, 16),      // Hari Raya Aidilfitri
    (2018, Month::August, 22),    // Hari Raya Haji
    (2018, Month::September, 10), // Agong's Birthday
    (2018, Month::September, 11), // Awal Muharram
    (2018, Month::September, 17), // Malaysia Day (in lieu)
    (2018, Month::November, 6),   // Deepavali
    (2018, Month::November, 20),  // Maulidur Rasul
    // 2019
    (2019, Month::January, 21),  // Thaipusam
    (2019, Month::February, 5),  // Chinese New Year
    (2019, Month::February, 6),  // Chinese New Year
    (2019, Month::May, 20),      // Wesak Day
    (2019, Month::May, 22),      // Nuzul Al-Quran
    (2019, Month::June, 5),      // Hari Raya Aidilfitri
    (2019, Month::June, 6),      // Hari Raya Aidilfitri (in lieu)
    (2019, Month::July, 30),     // Installation of the 16th Yang di-Pertuan Agong
    (2019, Month::August, 11),   // Hari Raya Haji
    (2019, Month::August, 12),   // Hari Raya Haji (in lieu)
    (2019, Month::September, 1), // Awal Muharram
    (2019, Month::September, 2), // Awal Muharram (in lieu)
    (2019, Month::September, 9), // Agong's Birthday
    (2019, Month::October, 27),  // Deepavali
    (2019, Month::October, 28),  // Deepavali (in lieu)
    (2019, Month::November, 9),  // Maulidur Rasul
    // 2020
    (2020, Month::January, 25),  // Chinese New Year
    (2020, Month::January, 26),  // Chinese New Year
    (2020, Month::January, 27),  // Chinese New Year
    (2020, Month::February, 9),  // Thaipusam
    (2020, Month::May, 7),       // Wesak Day
    (2020, Month::May, 10),      // Nuzul Al-Quran
    (2020, Month::May, 11),      // Nuzul Al-Quran (in lieu)
    (2020, Month::May, 24),      // Hari Raya Aidilfitri
    (2020, Month::May, 25),      // Hari Raya Aidilfitri (in lieu)
    (2020, Month::May, 26),      // Hari Raya Aidilfitri (in lieu)
    (2020, Month::June, 8),      // Agong's Birthday
    (2020, Month::July, 31),     // Hari Raya Haji
    (2020, Month::August, 20),   // Awal Muharram
    (2020, Month::October, 29),  // Maulidur Rasul
    (2020, Month::November, 14), // Deepavali
    // 2021
    (2021, Month::January, 28),  // Thaipusam
    (2021, Month::February, 12), // Chinese New Year
    (2021, Month::February, 13), // Chinese New Year
    (2021, Month::April, 29),    // Nuzul Al-Quran
    (2021, Month::May, 13),      // Hari Raya Aidilfitri
    (2021, Month::May, 14),      // Hari Raya Aidilfitri (in lieu)
    (2021, Month::May, 26),      // Wesak Day
    (2021, Month::June, 7),      // Agong's Birthday
    (2021, Month::July, 20),     // Hari Raya Haji
    (2021, Month::August, 10),   // Awal Muharram
    (2021, Month::October, 19),  // Maulidur Rasul
    (2021, Month::November, 4),  // Deepavali
    (2021, Month::December, 3),  // Special Holiday (Federal Territories)
    // 2022
    (2022, Month::January, 18),  // Thaipusam
    (2022, Month::February, 1),  // Chinese New Year
    (2022, Month::February, 2),  // Chinese New Year
    (2022, Month::February, 3),  // Federal Territory Day (in lieu)
    (2022, Month::April, 19),    // Nuzul Al-Quran
    (2022, Month::May, 2),       // Hari Raya Aidilfitri
    (2022, Month::May, 3),       // Hari Raya Aidilfitri (in lieu)
    (2022, Month::May, 4),       // Labour Day (in lieu)
    (2022, Month::May, 15),      // Wesak Day
    (2022, Month::May, 16),      // Wesak Day (in lieu)
    (2022, Month::June, 6),      // Agong's Birthday
    (2022, Month::July, 10),     // Hari Raya Haji
    (2022, Month::July, 11),     // Hari Raya Haji (in lieu)
    (2022, Month::July, 30),     // Awal Muharram
    (2022, Month::October, 9),   // Maulidur Rasul
    (2022, Month::October, 10),  // Maulidur Rasul (in lieu)
    (2022, Month::October, 24),  // Deepavali
    (2022, Month::November, 18), // Special days
    (2022, Month::November, 28), // Special Bank Holiday
    (2022, Month::December, 26), // Christmas Day (in lieu)
    // 2023
    (2023, Month::January, 2),    // New Year's Day (in lieu)
    (2023, Month::January, 22),   // Chinese New Year
    (2023, Month::January, 23),   // Chinese New Year
    (2023, Month::January, 24),   // Chinese New Year
    (2023, Month::February, 5),   // Thaipusam
    (2023, Month::February, 6),   // Thaipusam (in lieu)
    (2023, Month::April, 8),      // Nuzul Al-Quran
    (2023, Month::April, 21),     // Hari Raya Aidilfitri (in lieu)
    (2023, Month::April, 22),     // Hari Raya Aidilfitri
    (2023, Month::April, 23),     // Hari Raya Aidilfitri (in lieu)
    (2023, Month::April, 24),     // Hari Raya Aidilfitri (in lieu)
    (2023, Month::May, 4),        // Wesak Day
    (2023, Month::June, 5),       // Agong's Birthday
    (2023, Month::June, 29),      // Hari Raya Haji
    (2023, Month::July, 19),      // Awal Muharram
    (2023, Month::September, 28), // Maulidur Rasul
    (2023, Month::November, 12),  // Deepavali
    (2023, Month::November, 13),  // Deepavali (in lieu)
    // 2024
    (2024, Month::January, 25),   // Thaipusam
    (2024, Month::February, 10),  // Chinese New Year
    (2024, Month::February, 11),  // Chinese New Year
    (2024, Month::February, 12),  // Chinese New Year
    (2024, Month::March, 28),     // Nuzul Al-Quran
    (2024, Month::April, 10),     // Hari Raya Aidilfitri
    (2024, Month::April, 11),     // Hari Raya Aidilfitri
    (2024, Month::May, 22),       // Wesak Day
    (2024, Month::June, 3),       // Agong's Birthday
    (2024, Month::June, 17),      // Hari Raya Haji
    (2024, Month::July, 7),       // Awal Muharram
    (2024, Month::July, 8),       // Awal Muharram
    (2024, Month::September, 16), // Maulidur Rasul
    (2024, Month::October, 31),   // Deepavali
    // 2025
    (2025, Month::January, 29),   // Chinese New Year
    (2025, Month::January, 30),   // Chinese New Year
    (2025, Month::February, 11),  // Thaipusam
    (2025, Month::March, 18),     // Nuzul Al-Quran
    (2025, Month::March, 30),     // Hari Raya Aidilfitri (in lieu)
    (2025, Month::March, 31),     // Hari Raya Aidilfitri
    (2025, Month::April, 1),      // Hari Raya Aidilfitri (in lieu)
    (2025, Month::May, 12),       // Wesak Day
    (2025, Month::June, 2),       // Agong's Birthday
    (2025, Month::June, 7),       // Hari Raya Haji
    (2025, Month::June, 27),      // Awal Muharram
    (2025, Month::September, 1),  // National Day (in lieu)
    (2025, Month::September, 5),  // Maulidur Rasul
    (2025, Month::September, 15), // Malaysia Day (in lieu)
    (2025, Month::October, 20),   // Deepavali
    // 2026
    (2026, Month::February, 1),  // Thaipusam
    (2026, Month::February, 2),  // Thaipusam (in lieu)
    (2026, Month::February, 17), // Chinese New Year
    (2026, Month::February, 18), // Chinese New Year
    (2026, Month::March, 7),     // Nuzul Al-Quran
    (2026, Month::March, 20),    // Hari Raya Aidilfitri (in lieu)
    (2026, Month::March, 21),    // Hari Raya Aidilfitri
    (2026, Month::March, 22),    // Hari Raya Aidilfitri (in lieu)
    (2026, Month::March, 23),    // Hari Raya Aidilfitri (in lieu)
    (2026, Month::May, 27),      // Hari Raya Haji
    (2026, Month::May, 31),      // Wesak Day
    (2026, Month::June, 1),      // Agong's Birthday
    (2026, Month::June, 17),     // Awal Muharram
    (2026, Month::August, 25),   // Maulidur Rasul
    (2026, Month::November, 8),  // Deepavali
    (2026, Month::November, 9),  // Deepavali (in lieu)
    // 2027
    (2027, Month::January, 22),  // Thaipusam
    (2027, Month::February, 6),  // Chinese New Year
    (2027, Month::February, 7),  // Chinese New Year
    (2027, Month::February, 24), // Nuzul Al-Quran
    (2027, Month::March, 10),    // Hari Raya Aidilfitri
    (2027, Month::March, 11),    // Hari Raya Aidilfitri (in lieu)
    (2027, Month::May, 17),      // Hari Raya Haji (in lieu)
    (2027, Month::May, 20),      // Wesak Day
    (2027, Month::June, 5),      // Agong's Birthday
    (2027, Month::June, 6),      // Awal Muharram
    (2027, Month::August, 15),   // Maulidur Rasul
    (2027, Month::October, 30),  // Deepavali
];

impl CalendarImpl for Malaysia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            MalaysiaMarket::KLSE => "Kuala Lumpur stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Federal Territory Day
            || (d == 1 && m == Month::February)
            // Labour Day
            || (d == 1 && m == Month::May)
            // National Day
            || (d == 31 && m == Month::August)
            // Malaysia Day (a federal holiday since 2010)
            || (d == 16 && m == Month::September && y >= 2010)
            // Christmas Day
            || (d == 25 && m == Month::December)
        {
            return false;
        }

        KLSE_TABULATED_HOLIDAYS.binary_search(&(y, m, d)).is_err()
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Malaysia> for Calendar {
    fn from(c: Malaysia) -> Self {
        Self::from_custom(c)
    }
}
