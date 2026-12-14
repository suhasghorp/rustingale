//! Singapore calendar matching `ql/time/calendars/singapore.hpp` and `singapore.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Singapore`] calendar (`QuantLib::Singapore::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SingaporeMarket {
    /// Singapore Exchange (default).
    #[default]
    SGX,
}

/// Singapore calendar (`QuantLib::Singapore`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Singapore {
    market: SingaporeMarket,
}

impl Singapore {
    /// Creates a `Singapore` calendar for the specified `market`.
    pub const fn new(market: SingaporeMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> SingaporeMarket {
        self.market
    }
}

/// Variable Singapore exchange holidays (2004–2010, 2012–2014, 2019–2027), sorted by `(year, month, day)`.
const TABULATED_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2004
    (2004, Month::January, 22),  // Chinese New Year
    (2004, Month::January, 23),  // Chinese New Year
    (2004, Month::February, 1),  // Hari Raya Haji
    (2004, Month::February, 2),  // Hari Raya Haji
    (2004, Month::June, 2),      // Vesak Poya Day
    (2004, Month::November, 11), // Deepavali
    (2004, Month::November, 14), // Hari Raya Puasa
    (2004, Month::November, 15), // Hari Raya Puasa
    // 2005
    (2005, Month::January, 21),  // Hari Raya Haji
    (2005, Month::February, 9),  // Chinese New Year
    (2005, Month::February, 10), // Chinese New Year
    (2005, Month::May, 22),      // Vesak Poya Day
    (2005, Month::November, 1),  // Diwali
    (2005, Month::November, 3),  // Hari Raya Puasa
    // 2006
    (2006, Month::January, 10), // Hari Raya Haji
    (2006, Month::January, 30), // Chinese New Year
    (2006, Month::January, 31), // Chinese New Year
    (2006, Month::May, 12),     // Vesak Poya Day
    (2006, Month::October, 24), // Hari Raya Puasa
    // 2007
    (2007, Month::January, 2),   // Hari Raya Haji
    (2007, Month::February, 19), // Chinese New Year
    (2007, Month::February, 20), // Chinese New Year
    (2007, Month::May, 31),      // Vesak Poya Day
    (2007, Month::October, 13),  // Hari Raya Puasa
    (2007, Month::November, 8),  // Deepavali
    (2007, Month::December, 20), // Hari Raya Haji
    // 2008
    (2008, Month::February, 7), // Chinese New Year
    (2008, Month::February, 8), // Chinese New Year
    (2008, Month::May, 18),     // Vesak Poya Day
    (2008, Month::October, 1),  // Hari Raya Puasa
    (2008, Month::October, 28), // Deepavali
    (2008, Month::December, 8), // Hari Raya Haji
    // 2009
    (2009, Month::January, 26),   // Chinese New Year
    (2009, Month::January, 27),   // Chinese New Year
    (2009, Month::May, 9),        // Vesak Poya Day
    (2009, Month::September, 21), // Hari Raya Puasa
    (2009, Month::November, 16),  // Deepavali
    (2009, Month::November, 27),  // Hari Raya Haji
    // 2010
    (2010, Month::January, 15),   // Chinese New Year
    (2010, Month::January, 16),   // Chinese New Year
    (2010, Month::May, 28),       // Vesak Poya Day
    (2010, Month::September, 10), // Hari Raya Puasa
    (2010, Month::November, 5),   // Deepavali
    (2010, Month::November, 17),  // Hari Raya Haji
    // 2012
    (2012, Month::January, 23),  // Chinese New Year
    (2012, Month::January, 24),  // Chinese New Year
    (2012, Month::May, 5),       // Vesak Poya Day
    (2012, Month::August, 20),   // Hari Raya Puasa
    (2012, Month::October, 26),  // Hari Raya Haji
    (2012, Month::November, 13), // Deepavali
    // 2013
    (2013, Month::February, 11), // Chinese New Year
    (2013, Month::February, 12), // Chinese New Year
    (2013, Month::May, 24),      // Vesak Poya Day
    (2013, Month::August, 8),    // Hari Raya Puasa
    (2013, Month::October, 15),  // Hari Raya Haji
    (2013, Month::November, 2),  // Deepavali
    // 2014
    (2014, Month::January, 31), // Chinese New Year
    (2014, Month::February, 1), // Chinese New Year
    (2014, Month::May, 13),     // Vesak Poya Day
    (2014, Month::July, 28),    // Hari Raya Puasa
    (2014, Month::October, 6),  // Hari Raya Haji
    (2014, Month::October, 23), // Deepavali
    // 2019
    (2019, Month::February, 5), // Chinese New Year
    (2019, Month::February, 6), // Chinese New Year
    (2019, Month::May, 20),     // Vesak Poya Day
    (2019, Month::June, 5),     // Hari Raya Puasa
    (2019, Month::August, 12),  // Hari Raya Haji
    (2019, Month::October, 28), // Deepavali
    // 2020
    (2020, Month::January, 27),  // Chinese New Year
    (2020, Month::May, 7),       // Vesak Poya Day
    (2020, Month::May, 25),      // Hari Raya Puasa
    (2020, Month::July, 31),     // Hari Raya Haji
    (2020, Month::November, 14), // Deepavali
    // 2021
    (2021, Month::February, 12), // Chinese New Year
    (2021, Month::May, 13),      // Hari Raya Puasa
    (2021, Month::May, 26),      // Vesak Poya Day
    (2021, Month::July, 20),     // Hari Raya Haji
    (2021, Month::November, 4),  // Deepavali
    // 2022
    (2022, Month::February, 1),  // Chinese New Year
    (2022, Month::February, 2),  // Chinese New Year
    (2022, Month::May, 2),       // Labour Day
    (2022, Month::May, 3),       // Hari Raya Puasa
    (2022, Month::May, 16),      // Vesak Poya Day
    (2022, Month::July, 11),     // Hari Raya Haji
    (2022, Month::October, 24),  // Deepavali
    (2022, Month::December, 26), // Christmas Day
    // 2023
    (2023, Month::January, 23),  // Chinese New Year
    (2023, Month::January, 24),  // Chinese New Year
    (2023, Month::April, 22),    // Hari Raya Puasa
    (2023, Month::June, 2),      // Vesak Poya Day
    (2023, Month::June, 29),     // Hari Raya Haji
    (2023, Month::September, 1), // Public holiday on polling day
    (2023, Month::November, 13), // Deepavali
    // 2024
    (2024, Month::February, 12), // Chinese New Year
    (2024, Month::April, 10),    // Hari Raya Puasa
    (2024, Month::May, 22),      // Vesak Poya Day
    (2024, Month::June, 17),     // Hari Raya Haji
    (2024, Month::October, 31),  // Deepavali
    // 2025
    (2025, Month::January, 29), // Chinese New Year
    (2025, Month::January, 30), // Chinese New Year
    (2025, Month::March, 31),   // Hari Raya Puasa
    (2025, Month::May, 12),     // Vesak Poya Day
    (2025, Month::October, 20), // Deepavali
    // 2026
    (2026, Month::February, 17), // Chinese New Year
    (2026, Month::February, 18), // Chinese New Year
    (2026, Month::March, 20),    // Hari Raya Puasa
    (2026, Month::May, 27),      // Hari Raya Haji
    (2026, Month::June, 1),      // Vesak Day (observed)
    (2026, Month::November, 9),  // Deepavali (observed)
    // 2027
    (2027, Month::February, 8), // Chinese New Year (observed)
    (2027, Month::March, 10),   // Hari Raya Puasa
    (2027, Month::May, 17),     // Hari Raya Haji
    (2027, Month::May, 20),     // Vesak Day
    (2027, Month::October, 28), // Deepavali
];

fn is_tabulated_holiday(y: Year, m: Month, d: Day) -> bool {
    TABULATED_HOLIDAYS.binary_search(&(y, m, d)).is_ok()
}

impl CalendarImpl for Singapore {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SingaporeMarket::SGX => "Singapore exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        !(self.is_weekend(w)
            // New Year's Day
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Labor Day
            || (d == 1 && m == Month::May)
            // National Day
            || ((d == 9 || (d == 10 && w == Weekday::Monday)) && m == Month::August)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // Variable tabulated holidays
            || is_tabulated_holiday(y, m, d))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Singapore> for Calendar {
    fn from(c: Singapore) -> Self {
        Self::from_custom(c)
    }
}
