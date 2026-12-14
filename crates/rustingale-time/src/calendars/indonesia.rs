//! Indonesian calendar matching `ql/time/calendars/indonesia.hpp` and `indonesia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Indonesia`] calendar (`QuantLib::Indonesia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IndonesiaMarket {
    /// Jakarta Stock Exchange (merged into IDX).
    BEJ,
    /// Jakarta Stock Exchange (merged into IDX).
    JSX,
    /// Indonesia Stock Exchange (default).
    #[default]
    IDX,
}

/// Indonesian calendar (`QuantLib::Indonesia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Indonesia {
    market: IndonesiaMarket,
}

impl Indonesia {
    /// Creates an `Indonesia` calendar for the specified `market`.
    pub const fn new(market: IndonesiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> IndonesiaMarket {
        self.market
    }
}

/// Chronologically sorted Indonesian movable/special holidays (2005–2026) from QuantLib v1.44.
const IDX_SPECIAL_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2005
    (2005, Month::January, 21),  // Idul Adha
    (2005, Month::February, 9),  // Imlek
    (2005, Month::February, 10), // Moslem's New Year Day
    (2005, Month::March, 11),    // Nyepi
    (2005, Month::April, 22),    // Birthday of Prophet Muhammad SAW
    (2005, Month::May, 24),      // Waisak
    (2005, Month::September, 2), // Ascension of Prophet Muhammad SAW
    (2005, Month::November, 2),  // National leave
    (2005, Month::November, 3),  // Idul Fitri
    (2005, Month::November, 4),  // Idul Fitri
    (2005, Month::November, 7),  // National leave
    (2005, Month::November, 8),  // National leave
    (2005, Month::December, 26), // National leave
    // 2006
    (2006, Month::January, 10), // Idul Adha
    (2006, Month::January, 31), // Moslem's New Year Day
    (2006, Month::March, 30),   // Nyepi
    (2006, Month::April, 10),   // Birthday of Prophet Muhammad SAW
    (2006, Month::August, 21),  // Ascension of Prophet Muhammad SAW
    (2006, Month::October, 23), // National leave
    (2006, Month::October, 24), // Idul Fitri
    (2006, Month::October, 25), // Idul Fitri
    (2006, Month::October, 26), // National leave
    (2006, Month::October, 27), // National leave
    // 2007
    (2007, Month::March, 19),    // Nyepi
    (2007, Month::May, 18),      // National leave
    (2007, Month::June, 1),      // Waisak
    (2007, Month::October, 12),  // National leave
    (2007, Month::October, 15),  // National leave
    (2007, Month::October, 16),  // National leave
    (2007, Month::October, 21),  // National leave
    (2007, Month::October, 24),  // National leave
    (2007, Month::December, 20), // Ied Adha
    // 2008
    (2008, Month::January, 10),   // Islamic New Year
    (2008, Month::January, 11),   // Islamic New Year
    (2008, Month::February, 7),   // Chinese New Year
    (2008, Month::February, 8),   // Chinese New Year
    (2008, Month::March, 7),      // Saka's New Year
    (2008, Month::March, 20),     // Birthday of the prophet Muhammad SAW
    (2008, Month::May, 20),       // Vesak Day
    (2008, Month::July, 30),      // Isra' Mi'raj of the prophet Muhammad SAW
    (2008, Month::August, 18),    // National leave
    (2008, Month::September, 30), // Ied Fitr
    (2008, Month::October, 1),    // Ied Fitr
    (2008, Month::October, 2),    // Ied Fitr
    (2008, Month::October, 3),    // Ied Fitr
    (2008, Month::December, 8),   // Ied Adha
    (2008, Month::December, 29),  // Islamic New Year
    (2008, Month::December, 31),  // New Year's Eve
    // 2009
    (2009, Month::January, 2),    // Public holiday
    (2009, Month::January, 26),   // Chinese New Year
    (2009, Month::March, 9),      // Birthday of the prophet Muhammad SAW
    (2009, Month::March, 26),     // Saka's New Year
    (2009, Month::April, 9),      // National leave
    (2009, Month::July, 20),      // Isra' Mi'raj of the prophet Muhammad SAW
    (2009, Month::September, 18), // Ied Fitr
    (2009, Month::September, 19), // Ied Fitr
    (2009, Month::September, 20), // Ied Fitr
    (2009, Month::September, 21), // Ied Fitr
    (2009, Month::September, 22), // Ied Fitr
    (2009, Month::September, 23), // Ied Fitr
    (2009, Month::November, 27),  // Ied Adha
    (2009, Month::December, 18),  // Islamic New Year
    (2009, Month::December, 24),  // Public Holiday
    (2009, Month::December, 31),  // Trading holiday
    // 2010
    (2010, Month::February, 26),  // Birthday of the prophet Muhammad SAW
    (2010, Month::March, 16),     // Saka's New Year
    (2010, Month::May, 28),       // Birth of Buddha
    (2010, Month::September, 8),  // Ied Fitr
    (2010, Month::September, 9),  // Ied Fitr
    (2010, Month::September, 10), // Ied Fitr
    (2010, Month::September, 11), // Ied Fitr
    (2010, Month::September, 12), // Ied Fitr
    (2010, Month::September, 13), // Ied Fitr
    (2010, Month::September, 14), // Ied Fitr
    (2010, Month::November, 17),  // Ied Adha
    (2010, Month::December, 7),   // Islamic New Year
    (2010, Month::December, 24),  // Public Holiday
    (2010, Month::December, 31),  // Trading holiday
    // 2011
    (2011, Month::February, 3),  // Chinese New Year
    (2011, Month::February, 15), // Birthday of the prophet Muhammad SAW
    (2011, Month::May, 17),      // Birth of Buddha
    (2011, Month::June, 29),     // Isra' Mi'raj of the prophet Muhammad SAW
    (2011, Month::August, 29),   // Ied Fitr
    (2011, Month::August, 30),   // Ied Fitr
    (2011, Month::August, 31),   // Ied Fitr
    (2011, Month::September, 1), // Ied Fitr
    (2011, Month::September, 2), // Ied Fitr
    (2011, Month::December, 26), // Public Holiday
    // 2012
    (2012, Month::January, 23),  // Chinese New Year
    (2012, Month::March, 23),    // Saka New Year
    (2012, Month::August, 20),   // Ied ul-Fitr
    (2012, Month::August, 21),   // Ied ul-Fitr
    (2012, Month::August, 22),   // Ied ul-Fitr
    (2012, Month::October, 26),  // Eid ul-Adha
    (2012, Month::November, 15), // Islamic New Year
    (2012, Month::November, 16), // Islamic New Year
    (2012, Month::December, 24), // Public Holiday
    (2012, Month::December, 31), // Trading Holiday
    // 2013
    (2013, Month::January, 24),  // Birthday of the prophet Muhammad SAW
    (2013, Month::March, 12),    // Saka New Year
    (2013, Month::June, 6),      // Isra' Mi'raj of the prophet Muhammad SAW
    (2013, Month::August, 5),    // Ied ul-Fitr
    (2013, Month::August, 6),    // Ied ul-Fitr
    (2013, Month::August, 7),    // Ied ul-Fitr
    (2013, Month::August, 8),    // Ied ul-Fitr
    (2013, Month::August, 9),    // Ied ul-Fitr
    (2013, Month::October, 14),  // Eid ul-Adha
    (2013, Month::October, 15),  // Eid ul-Adha
    (2013, Month::November, 5),  // Islamic New Year
    (2013, Month::December, 26), // Public Holiday
    (2013, Month::December, 31), // Trading Holiday
    // 2014
    (2014, Month::January, 14),  // Birthday of the prophet Muhammad SAW
    (2014, Month::January, 31),  // Chinese New Year
    (2014, Month::March, 31),    // Saka New Year
    (2014, Month::May, 15),      // Birth of Buddha
    (2014, Month::May, 27),      // Isra' Mi'raj of the prophet Muhammad SAW
    (2014, Month::May, 29),      // Ascension Day of Jesus Christ
    (2014, Month::July, 28),     // Ied ul-Fitr
    (2014, Month::July, 29),     // Ied ul-Fitr
    (2014, Month::July, 30),     // Ied ul-Fitr
    (2014, Month::July, 31),     // Ied ul-Fitr
    (2014, Month::August, 1),    // Ied ul-Fitr
    (2014, Month::December, 26), // Public Holiday
    (2014, Month::December, 31), // Trading Holiday
    // 2015
    (2015, Month::February, 19),  // Chinese New Year
    (2015, Month::June, 2),       // Birth of Buddha
    (2015, Month::July, 16),      // Ied ul-Fitr
    (2015, Month::July, 17),      // Ied ul-Fitr
    (2015, Month::July, 20),      // Ied ul-Fitr
    (2015, Month::July, 21),      // Ied ul-Fitr
    (2015, Month::September, 24), // Eid ul-Adha
    (2015, Month::October, 14),   // Islamic New Year
    (2015, Month::December, 9),   // Regional elections
    (2015, Month::December, 24),  // Birthday of the prophet Muhammad SAW
    (2015, Month::December, 31),  // Trading Holiday
    // 2016
    (2016, Month::February, 8),   // Chinese New Year
    (2016, Month::March, 9),      // Saka New Year
    (2016, Month::May, 6),        // Isra' Mi'raj of the prophet Muhammad SAW
    (2016, Month::July, 4),       // Ied ul-Fitr
    (2016, Month::July, 5),       // Ied ul-Fitr
    (2016, Month::July, 6),       // Ied ul-Fitr
    (2016, Month::July, 7),       // Ied ul-Fitr
    (2016, Month::July, 8),       // Ied ul-Fitr
    (2016, Month::September, 12), // Eid ul-Adha
    (2016, Month::December, 12),  // Birthday of the prophet Muhammad SAW
    (2016, Month::December, 26),  // National leave
    // 2017
    (2017, Month::January, 2),    // National leave
    (2017, Month::February, 15),  // Regional elections
    (2017, Month::March, 28),     // Saka New Year
    (2017, Month::April, 19),     // Regional elections (Jakarta runoff)
    (2017, Month::April, 24),     // Isra' Mi'raj of the prophet Muhammad SAW
    (2017, Month::May, 11),       // Birth of Buddha
    (2017, Month::June, 23),      // Ied ul-Fitr
    (2017, Month::June, 26),      // Ied ul-Fitr
    (2017, Month::June, 27),      // Ied ul-Fitr
    (2017, Month::June, 28),      // Ied ul-Fitr
    (2017, Month::June, 29),      // Ied ul-Fitr
    (2017, Month::June, 30),      // Ied ul-Fitr
    (2017, Month::September, 1),  // Eid ul-Adha
    (2017, Month::September, 21), // Islamic New Year
    (2017, Month::December, 1),   // Birthday of the prophet Muhammad SAW
    (2017, Month::December, 26),  // National leave
    // 2018
    (2018, Month::February, 16),  // Chinese New Year
    (2018, Month::May, 29),       // Birth of Buddha
    (2018, Month::June, 11),      // Ied ul-Fitr
    (2018, Month::June, 12),      // Ied ul-Fitr
    (2018, Month::June, 13),      // Ied ul-Fitr
    (2018, Month::June, 14),      // Ied ul-Fitr
    (2018, Month::June, 15),      // Ied ul-Fitr
    (2018, Month::June, 18),      // Ied ul-Fitr
    (2018, Month::June, 19),      // Ied ul-Fitr
    (2018, Month::August, 22),    // Eid ul-Adha
    (2018, Month::September, 11), // Islamic New Year
    (2018, Month::November, 20),  // Birthday of the prophet Muhammad SAW
    (2018, Month::December, 24),  // National leave
    (2018, Month::December, 31),  // Trading Holiday
    // 2019
    (2019, Month::February, 5),  // Chinese New Year
    (2019, Month::March, 7),     // Saka New Year
    (2019, Month::April, 3),     // Isra' Mi'raj of the prophet Muhammad SAW
    (2019, Month::April, 17),    // General elections
    (2019, Month::June, 3),      // Ied ul-Fitr
    (2019, Month::June, 4),      // Ied ul-Fitr
    (2019, Month::June, 5),      // Ied ul-Fitr
    (2019, Month::June, 6),      // Ied ul-Fitr
    (2019, Month::June, 7),      // Ied ul-Fitr
    (2019, Month::December, 24), // National leave
    (2019, Month::December, 31), // Trading Holiday
    // 2020
    (2020, Month::March, 25),    // Saka New Year
    (2020, Month::May, 7),       // Birth of Buddha
    (2020, Month::May, 22),      // Ied ul-Fitr
    (2020, Month::May, 25),      // Ied ul-Fitr
    (2020, Month::July, 31),     // Eid ul-Adha
    (2020, Month::August, 20),   // Islamic New Year
    (2020, Month::August, 21),   // National leave
    (2020, Month::October, 28),  // National leave
    (2020, Month::October, 29),  // Birthday of the prophet Muhammad SAW
    (2020, Month::October, 30),  // National leave
    (2020, Month::December, 9),  // Regional elections
    (2020, Month::December, 24), // National leave
    (2020, Month::December, 31), // Ied ul-Fitr / Trading Holiday
    // 2021
    (2021, Month::February, 12), // Chinese New Year
    (2021, Month::March, 11),    // Isra' Mi'raj of the prophet Muhammad SAW
    (2021, Month::May, 12),      // Ied ul-Fitr
    (2021, Month::May, 14),      // Ied ul-Fitr
    (2021, Month::May, 26),      // Birth of Buddha
    (2021, Month::July, 20),     // Eid ul-Adha
    (2021, Month::August, 11),   // Islamic New Year
    (2021, Month::October, 20),  // Birthday of the prophet Muhammad SAW
    (2021, Month::December, 31), // Trading Holiday
    // 2022
    (2022, Month::February, 1),  // Chinese New Year
    (2022, Month::February, 28), // Isra' Mi'raj of the prophet Muhammad SAW
    (2022, Month::March, 3),     // Saka New Year
    (2022, Month::May, 2),       // Ied ul-Fitr
    (2022, Month::May, 3),       // Ied ul-Fitr
    (2022, Month::May, 16),      // Birth of Buddha
    // 2023
    (2023, Month::January, 23),   // National leave
    (2023, Month::March, 22),     // Saka New Year
    (2023, Month::March, 23),     // National leave
    (2023, Month::April, 19),     // Ied ul-Fitr
    (2023, Month::April, 20),     // Ied ul-Fitr
    (2023, Month::April, 21),     // Ied ul-Fitr
    (2023, Month::April, 24),     // Ied ul-Fitr
    (2023, Month::April, 25),     // Ied ul-Fitr
    (2023, Month::June, 2),       // National leave
    (2023, Month::June, 28),      // National leave
    (2023, Month::June, 29),      // Eid ul-Adha
    (2023, Month::June, 30),      // National leave
    (2023, Month::July, 19),      // Islamic New Year
    (2023, Month::September, 28), // Birthday of the prophet Muhammad SAW
    (2023, Month::December, 26),  // National leave
    // 2024
    (2024, Month::February, 8), // Isra' Mi'raj of the prophet Muhammad SAW
    (2024, Month::February, 9), // National leave
    (2024, Month::February, 14), // General elections
    (2024, Month::March, 11),   // Saka New Year
    (2024, Month::March, 12),   // National leave
    (2024, Month::April, 8),    // Ied ul-Fitr
    (2024, Month::April, 9),    // Ied ul-Fitr
    (2024, Month::April, 10),   // Ied ul-Fitr
    (2024, Month::April, 11),   // Ied ul-Fitr
    (2024, Month::April, 12),   // Ied ul-Fitr
    (2024, Month::April, 15),   // Ied ul-Fitr
    (2024, Month::May, 10),     // National leave
    (2024, Month::May, 23),     // Birth of Buddha
    (2024, Month::May, 24),     // National leave
    (2024, Month::June, 17),    // Eid ul-Adha
    (2024, Month::June, 18),    // National leave
    (2024, Month::September, 16), // Birthday of the prophet Muhammad SAW
    (2024, Month::November, 27), // Regional elections
    (2024, Month::December, 26), // National leave
    (2024, Month::December, 31), // Trading Holiday
    // 2025
    (2025, Month::January, 27), // Isra' Mi'raj of the prophet Muhammad SAW
    (2025, Month::January, 28), // National leave
    (2025, Month::January, 29), // Chinese New Year
    (2025, Month::March, 28),   // National leave
    (2025, Month::March, 31),   // Ied ul-Fitr
    (2025, Month::April, 1),    // Ied ul-Fitr
    (2025, Month::April, 2),    // Ied ul-Fitr
    (2025, Month::April, 3),    // Ied ul-Fitr
    (2025, Month::April, 4),    // Ied ul-Fitr
    (2025, Month::April, 7),    // Ied ul-Fitr
    (2025, Month::May, 12),     // Birth of Buddha
    (2025, Month::May, 13),     // National leave
    (2025, Month::May, 30),     // National leave
    (2025, Month::June, 6),     // Eid ul-Adha
    (2025, Month::June, 9),     // National leave
    (2025, Month::June, 27),    // Islamic New Year
    (2025, Month::September, 5), // Birthday of the prophet Muhammad SAW
    (2025, Month::December, 26), // National leave
    (2025, Month::December, 31), // Trading Holiday
    // 2026
    (2026, Month::January, 16), // Isra' Mi'raj of the prophet Muhammad SAW
    (2026, Month::February, 16), // National leave
    (2026, Month::February, 17), // Chinese New Year
    (2026, Month::March, 18),   // National leave
    (2026, Month::March, 19),   // Saka New Year
    (2026, Month::March, 20),   // Ied ul-Fitr
    (2026, Month::March, 23),   // Ied ul-Fitr
    (2026, Month::March, 24),   // Ied ul-Fitr
    (2026, Month::May, 15),     // National leave
    (2026, Month::May, 27),     // Eid ul-Adha
    (2026, Month::May, 28),     // National leave
    (2026, Month::June, 16),    // Islamic New Year
    (2026, Month::August, 25),  // Birthday of the prophet Muhammad SAW
    (2026, Month::December, 24), // National leave
    (2026, Month::December, 31), // Trading Holiday
];

impl CalendarImpl for Indonesia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Jakarta stock exchange")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();
        let dd = date.day_of_year();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day
            || (d == 1 && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Ascension Thursday
            || (dd == em + 38)
            // Labour Day (national holiday since 2014)
            || (d == 1 && m == Month::May && y >= 2014)
            // Pancasila Day (national holiday since 2017)
            || (d == 1 && m == Month::June && y >= 2017)
            // Independence Day
            || (d == 17 && m == Month::August)
            // Christmas
            || (d == 25 && m == Month::December)
        {
            return false;
        }

        IDX_SPECIAL_HOLIDAYS.binary_search(&(y, m, d)).is_err()
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Indonesia> for Calendar {
    fn from(c: Indonesia) -> Self {
        Self::from_custom(c)
    }
}
