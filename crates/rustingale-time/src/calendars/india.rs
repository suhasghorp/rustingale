//! Indian calendar matching `ql/time/calendars/india.hpp` and `india.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`India`] calendar (`QuantLib::India::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IndiaMarket {
    /// National Stock Exchange of India (default).
    #[default]
    NSE,
}

/// Indian calendar (`QuantLib::India`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct India {
    market: IndiaMarket,
}

impl India {
    /// Creates an `India` calendar for the specified `market`.
    pub const fn new(market: IndiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> IndiaMarket {
        self.market
    }
}

/// Chronologically sorted NSE movable/special holidays (2005–2014, 2019–2026) from QuantLib v1.44.
const NSE_SPECIAL_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2005
    (2005, Month::January, 21),  // Bakri Id
    (2005, Month::September, 7), // Ganesh Chaturthi
    (2005, Month::October, 12),  // Dasara
    (2005, Month::November, 1),  // Laxmi Puja
    (2005, Month::November, 3),  // Bhaubeej
    (2005, Month::November, 15), // Guru Nanak Jayanti
    // 2006
    (2006, Month::January, 11), // Bakri Id
    (2006, Month::February, 9), // Moharram
    (2006, Month::March, 15),   // Holi
    (2006, Month::April, 6),    // Ram Navami
    (2006, Month::April, 11),   // Mahavir Jayanti
    (2006, Month::May, 1),      // Maharashtra Day
    (2006, Month::October, 24), // Bhaubeej
    (2006, Month::October, 25), // Ramzan Id
    // 2007
    (2007, Month::January, 1),   // Bakri Id
    (2007, Month::January, 30),  // Moharram
    (2007, Month::February, 16), // Mahashivratri
    (2007, Month::March, 27),    // Ram Navami
    (2007, Month::May, 1),       // Maharashtra Day
    (2007, Month::May, 2),       // Buddha Pournima
    (2007, Month::November, 9),  // Laxmi Puja
    (2007, Month::December, 21), // Bakri Id (again)
    // 2008
    (2008, Month::March, 6),     // Mahashivratri
    (2008, Month::March, 20),    // Id-E-Milad
    (2008, Month::April, 18),    // Mahavir Jayanti
    (2008, Month::May, 1),       // Maharashtra Day
    (2008, Month::May, 19),      // Buddha Pournima
    (2008, Month::September, 3), // Ganesh Chaturthi
    (2008, Month::October, 2),   // Ramzan Id
    (2008, Month::October, 9),   // Dasara
    (2008, Month::October, 28),  // Laxmi Puja
    (2008, Month::October, 30),  // Bhau bhij
    (2008, Month::November, 13), // Gurunanak Jayanti
    (2008, Month::December, 9),  // Bakri Id
    // 2009
    (2009, Month::January, 8),    // Moharram
    (2009, Month::February, 23),  // Mahashivratri
    (2009, Month::March, 10),     // Id-E-Milad
    (2009, Month::March, 11),     // Holi
    (2009, Month::April, 3),      // Ram Navmi
    (2009, Month::April, 7),      // Mahavir Jayanti
    (2009, Month::May, 1),        // Maharashtra Day
    (2009, Month::September, 21), // Ramzan Id
    (2009, Month::September, 28), // Dasara
    (2009, Month::October, 19),   // Bhau Bhij
    (2009, Month::November, 2),   // Gurunanak Jayanti
    (2009, Month::December, 28),  // Moharram (again)
    // 2010
    (2010, Month::January, 1),    // New Year's Day
    (2010, Month::February, 12),  // Mahashivratri
    (2010, Month::March, 1),      // Holi
    (2010, Month::March, 24),     // Ram Navmi
    (2010, Month::September, 10), // Ramzan Id
    (2010, Month::November, 5),   // Laxmi Puja
    (2010, Month::November, 17),  // Bakri Id
    (2010, Month::December, 17),  // Moharram
    // 2011
    (2011, Month::March, 2),     // Mahashivratri
    (2011, Month::April, 12),    // Ram Navmi
    (2011, Month::August, 31),   // Ramzan Id
    (2011, Month::September, 1), // Ganesh Chaturthi
    (2011, Month::October, 6),   // Dasara
    (2011, Month::October, 26),  // Laxmi Puja
    (2011, Month::October, 27),  // Diwali - Balipratipada
    (2011, Month::November, 7),  // Bakri Id
    (2011, Month::November, 10), // Gurunanak Jayanti
    (2011, Month::December, 6),  // Moharram
    // 2012
    (2012, Month::February, 20),  // Mahashivratri
    (2012, Month::March, 8),      // Holi
    (2012, Month::April, 5),      // Mahavir Jayanti
    (2012, Month::August, 20),    // Ramzan Id
    (2012, Month::September, 19), // Ganesh Chaturthi
    (2012, Month::October, 24),   // Dasara
    (2012, Month::November, 14),  // Diwali - Balipratipada
    (2012, Month::November, 28),  // Gurunanak Jayanti
    // 2013
    (2013, Month::March, 27),    // Holi
    (2013, Month::April, 19),    // Ram Navmi
    (2013, Month::April, 24),    // Mahavir Jayanti
    (2013, Month::August, 9),    // Ramzan Id
    (2013, Month::September, 9), // Ganesh Chaturthi
    (2013, Month::October, 16),  // Bakri Id
    (2013, Month::November, 4),  // Diwali - Balipratipada
    (2013, Month::November, 14), // Moharram
    // 2014
    (2014, Month::February, 27), // Mahashivratri
    (2014, Month::March, 17),    // Holi
    (2014, Month::April, 8),     // Ram Navmi
    (2014, Month::July, 29),     // Ramzan Id
    (2014, Month::August, 29),   // Ganesh Chaturthi
    (2014, Month::October, 3),   // Dasera
    (2014, Month::October, 6),   // Bakri Id
    (2014, Month::October, 24),  // Diwali - Balipratipada
    (2014, Month::November, 4),  // Moharram
    (2014, Month::November, 6),  // Gurunanak Jayanti
    // 2019
    (2019, Month::February, 19),  // Chatrapati Shivaji Jayanti
    (2019, Month::March, 4),      // Mahashivratri
    (2019, Month::March, 21),     // Holi
    (2019, Month::April, 1),      // Annual Bank Closing
    (2019, Month::April, 17),     // Mahavir Jayanti
    (2019, Month::April, 29),     // Parliamentary Elections
    (2019, Month::June, 5),       // Ramzan Id
    (2019, Month::August, 12),    // Bakri Id
    (2019, Month::September, 2),  // Ganesh Chaturthi
    (2019, Month::September, 10), // Moharram
    (2019, Month::October, 8),    // Dasera
    (2019, Month::October, 21),   // General Assembly Elections in Maharashtra
    (2019, Month::October, 28),   // Diwali - Balipratipada
    (2019, Month::November, 12),  // Gurunanak Jayanti
    // 2020
    (2020, Month::February, 19), // Chatrapati Shivaji Jayanti
    (2020, Month::February, 21), // Mahashivratri
    (2020, Month::March, 10),    // Holi
    (2020, Month::March, 25),    // Gudi Padwa
    (2020, Month::April, 1),     // Annual Bank Closing
    (2020, Month::April, 2),     // Ram Navami
    (2020, Month::April, 6),     // Mahavir Jayanti
    (2020, Month::May, 7),       // Buddha Pournima
    (2020, Month::May, 25),      // Ramzan Id
    (2020, Month::October, 30),  // Id-E-Milad
    (2020, Month::November, 16), // Diwali - Balipratipada
    (2020, Month::November, 30), // Gurunanak Jayanti
    // 2021
    (2021, Month::February, 19),  // Chatrapati Shivaji Jayanti
    (2021, Month::March, 11),     // Mahashivratri
    (2021, Month::March, 29),     // Holi
    (2021, Month::April, 13),     // Gudi Padwa
    (2021, Month::April, 14),     // Mahavir Jayanti
    (2021, Month::April, 21),     // Ram Navami
    (2021, Month::May, 26),       // Buddha Pournima
    (2021, Month::July, 21),      // Bakri Id
    (2021, Month::September, 10), // Ganesh Chaturthi
    (2021, Month::October, 15),   // Dasera
    (2021, Month::October, 19),   // Id-E-Milad
    (2021, Month::November, 5),   // Diwali - Balipratipada
    (2021, Month::November, 19),  // Gurunanak Jayanti
    // 2022
    (2022, Month::March, 1),    // Mahashivratri
    (2022, Month::March, 18),   // Holi
    (2022, Month::May, 3),      // Ramzan Id
    (2022, Month::May, 16),     // Buddha Pournima
    (2022, Month::August, 31),  // Ganesh Chaturthi
    (2022, Month::October, 5),  // Dasera
    (2022, Month::October, 26), // Diwali - Balipratipada
    (2022, Month::November, 8), // Gurunanak Jayanti
    // 2023
    (2023, Month::March, 7),      // Holi
    (2023, Month::March, 22),     // Gudi Padwa
    (2023, Month::March, 30),     // Ram Navami
    (2023, Month::April, 4),      // Mahavir Jayanti
    (2023, Month::May, 5),        // Buddha Pournima
    (2023, Month::June, 29),      // Bakri Id
    (2023, Month::August, 16),    // Parsi New year
    (2023, Month::September, 19), // Ganesh Chaturthi
    (2023, Month::September, 29), // Id-E-Milad (moved to Friday 29th)
    (2023, Month::October, 24),   // Dasera
    (2023, Month::November, 14),  // Diwali - Balipratipada
    (2023, Month::November, 27),  // Gurunanak Jayanti
    // 2024
    (2024, Month::January, 22),   // Special holiday
    (2024, Month::February, 19),  // Chatrapati Shivaji Jayanti
    (2024, Month::March, 8),      // Mahashivratri
    (2024, Month::March, 25),     // Holi
    (2024, Month::April, 1),      // Annual Bank Closing
    (2024, Month::April, 9),      // Gudi Padwa
    (2024, Month::April, 11),     // Id-Ul-Fitr (Ramadan Eid)
    (2024, Month::April, 17),     // Ram Navami
    (2024, Month::April, 21),     // Mahavir Jayanti
    (2024, Month::May, 20),       // General Parliamentary Elections
    (2024, Month::May, 23),       // Buddha Pournima
    (2024, Month::June, 17),      // Bakri Eid
    (2024, Month::July, 17),      // Moharram
    (2024, Month::September, 16), // Eid-E-Milad
    (2024, Month::November, 1),   // Diwali-Laxmi Pujan
    (2024, Month::November, 15),  // Gurunanak Jayanti
    // 2025
    (2025, Month::February, 19), // Chatrapati Shivaji Jayanti
    (2025, Month::February, 26), // Mahashivratri
    (2025, Month::March, 14),    // Holi
    (2025, Month::March, 31),    // Ramzan Id
    (2025, Month::April, 10),    // Mahavir Jayanti
    (2025, Month::May, 12),      // Buddha Pournima
    (2025, Month::September, 5), // Id-E-Milad
    (2025, Month::October, 22),  // Diwali - Balipratipada
    (2025, Month::November, 5),  // Gurunanak Jayanti
    // 2026
    (2026, Month::January, 15), // Municipal Corporation Election - Maharashtra
    (2026, Month::February, 19), // Chatrapati Shivaji Jayanti
    (2026, Month::March, 3),    // Holi
    (2026, Month::March, 19),   // Gudi Padwa
    (2026, Month::March, 26),   // Ram Navami
    (2026, Month::March, 31),   // Mahavir Jayanti
    (2026, Month::April, 1),    // Annual Bank Closing
    (2026, Month::May, 28),     // Bakri Id
    (2026, Month::June, 26),    // Moharram
    (2026, Month::August, 26),  // Id-E-Milad
    (2026, Month::September, 14), // Ganesh Chaturthi
    (2026, Month::October, 20), // Dussehra
    (2026, Month::November, 10), // Diwali - Balipratipada
    (2026, Month::November, 24), // Gurunanak Jayanti
];

impl CalendarImpl for India {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            IndiaMarket::NSE => "National Stock Exchange of India",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();
        let dd = date.day_of_year();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // Republic Day
            || (d == 26 && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Ambedkar Jayanti
            || (d == 14 && m == Month::April)
            // May Day
            || (d == 1 && m == Month::May)
            // Independence Day
            || (d == 15 && m == Month::August)
            // Gandhi Jayanti
            || (d == 2 && m == Month::October)
            // Christmas
            || (d == 25 && m == Month::December)
        {
            return false;
        }

        NSE_SPECIAL_HOLIDAYS.binary_search(&(y, m, d)).is_err()
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<India> for Calendar {
    fn from(c: India) -> Self {
        Self::from_custom(c)
    }
}
