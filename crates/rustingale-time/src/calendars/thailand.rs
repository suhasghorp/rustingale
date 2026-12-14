//! Thailand calendar matching `ql/time/calendars/thailand.hpp` and
//! `ql/time/calendars/thailand.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Thailand stock exchange calendar (`QuantLib::Thailand`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Thailand;

impl Thailand {
    /// Creates a new `Thailand` calendar.
    pub const fn new() -> Self {
        Self
    }
}

const YEAR_SPECIFIC_HOLIDAYS: &[(Day, Month, Year)] = &[
    // 2000
    (21, Month::February, 2000), // Makha Bucha Day (Substitution Day)
    (5, Month::May, 2000),       // Coronation Day
    (17, Month::May, 2000),      // Wisakha Bucha Day
    (17, Month::July, 2000),     // Buddhist Lent Day
    (23, Month::October, 2000),  // Chulalongkorn Day
    // 2001
    (8, Month::February, 2001), // Makha Bucha Day
    (7, Month::May, 2001),      // Wisakha Bucha Day
    (8, Month::May, 2001),      // Coronation Day (Substitution Day)
    (6, Month::July, 2001),     // Buddhist Lent Day
    (23, Month::October, 2001), // Chulalongkorn Day
    // 2002, 2003, and 2004 are missing in QuantLib
    // 2005
    (23, Month::February, 2005), // Makha Bucha Day
    (5, Month::May, 2005),       // Coronation Day
    (23, Month::May, 2005),      // Wisakha Bucha Day (Substitution Day)
    (1, Month::July, 2005),      // Mid Year Closing Day
    (22, Month::July, 2005),     // Buddhist Lent Day
    (24, Month::October, 2005),  // Chulalongkorn Day (Substitution Day)
    // 2006
    (13, Month::February, 2006), // Makha Bucha Day
    (19, Month::April, 2006),    // Special Holiday
    (5, Month::May, 2006),       // Coronation Day
    (12, Month::May, 2006),      // Wisakha Bucha Day
    (12, Month::June, 2006),     // Special Holiday (60th Anniversary Accession)
    (13, Month::June, 2006),     // Special Holiday (60th Anniversary Accession)
    (11, Month::July, 2006),     // Buddhist Lent Day
    (23, Month::October, 2006),  // Chulalongkorn Day
    // 2007
    (5, Month::March, 2007),     // Makha Bucha Day (Substitution Day)
    (7, Month::May, 2007),       // Coronation Day (Substitution Day)
    (31, Month::May, 2007),      // Wisakha Bucha Day
    (30, Month::July, 2007),     // Asarnha Bucha Day (Substitution Day)
    (23, Month::October, 2007),  // Chulalongkorn Day
    (24, Month::December, 2007), // Special Holiday
    // 2008
    (21, Month::February, 2008), // Makha Bucha Day
    (5, Month::May, 2008),       // Coronation Day
    (19, Month::May, 2008),      // Wisakha Bucha Day
    (1, Month::July, 2008),      // Mid Year Closing Day
    (17, Month::July, 2008),     // Asarnha Bucha Day
    (23, Month::October, 2008),  // Chulalongkorn Day
    // 2009
    (2, Month::January, 2009),  // Special Holiday
    (9, Month::February, 2009), // Makha Bucha Day
    (5, Month::May, 2009),      // Coronation Day
    (8, Month::May, 2009),      // Wisakha Bucha Day
    (1, Month::July, 2009),     // Mid Year Closing Day
    (6, Month::July, 2009),     // Special Holiday
    (7, Month::July, 2009),     // Asarnha Bucha Day
    (23, Month::October, 2009), // Chulalongkorn Day
    // 2010
    (1, Month::March, 2010),    // Substitution for Makha Bucha Day
    (5, Month::May, 2010),      // Coronation Day
    (20, Month::May, 2010),     // Special Holiday
    (21, Month::May, 2010),     // Special Holiday
    (28, Month::May, 2010),     // Wisakha Bucha Day
    (1, Month::July, 2010),     // Mid Year Closing Day
    (26, Month::July, 2010),    // Asarnha Bucha Day
    (13, Month::August, 2010),  // Special Holiday
    (25, Month::October, 2010), // Substitution for Chulalongkorn Day
    // 2011
    (18, Month::February, 2011), // Makha Bucha Day
    (5, Month::May, 2011),       // Coronation Day
    (16, Month::May, 2011),      // Special Holiday
    (17, Month::May, 2011),      // Wisakha Bucha Day
    (1, Month::July, 2011),      // Mid Year Closing Day
    (15, Month::July, 2011),     // Asarnha Bucha Day
    (24, Month::October, 2011),  // Substitution for Chulalongkorn Day
    // 2012
    (3, Month::January, 2012),  // Special Holiday
    (7, Month::March, 2012),    // Makha Bucha Day
    (9, Month::April, 2012),    // Special Holiday
    (7, Month::May, 2012),      // Substitution for Coronation Day
    (4, Month::June, 2012),     // Wisakha Bucha Day
    (2, Month::August, 2012),   // Asarnha Bucha Day
    (23, Month::October, 2012), // Chulalongkorn Day
    // 2013
    (25, Month::February, 2013), // Makha Bucha Day
    (6, Month::May, 2013),       // Substitution for Coronation Day
    (24, Month::May, 2013),      // Wisakha Bucha Day
    (1, Month::July, 2013),      // Mid Year Closing Day
    (22, Month::July, 2013),     // Asarnha Bucha Day
    (23, Month::October, 2013),  // Chulalongkorn Day
    (30, Month::December, 2013), // Special Holiday
    // 2014
    (14, Month::February, 2014), // Makha Bucha Day
    (5, Month::May, 2014),       // Coronation Day
    (13, Month::May, 2014),      // Wisakha Bucha Day
    (1, Month::July, 2014),      // Mid Year Closing Day
    (11, Month::July, 2014),     // Asarnha Bucha Day
    (11, Month::August, 2014),   // Special Holiday
    (23, Month::October, 2014),  // Chulalongkorn Day
    // 2015
    (2, Month::January, 2015),  // Special Holiday
    (4, Month::March, 2015),    // Makha Bucha Day
    (4, Month::May, 2015),      // Special Holiday
    (5, Month::May, 2015),      // Coronation Day
    (1, Month::June, 2015),     // Wisakha Bucha Day
    (1, Month::July, 2015),     // Mid Year Closing Day
    (30, Month::July, 2015),    // Asarnha Bucha Day
    (23, Month::October, 2015), // Chulalongkorn Day
    // 2016
    (22, Month::February, 2016), // Makha Bucha Day
    (5, Month::May, 2016),       // Coronation Day
    (6, Month::May, 2016),       // Special Holiday
    (20, Month::May, 2016),      // Wisakha Bucha Day
    (1, Month::July, 2016),      // Mid Year Closing Day
    (18, Month::July, 2016),     // Special Holiday
    (19, Month::July, 2016),     // Asarnha Bucha Day
    (24, Month::October, 2016),  // Substitution for Chulalongkorn Day
    // 2017
    (13, Month::February, 2017), // Makha Bucha Day
    (10, Month::May, 2017),      // Wisakha Bucha Day
    (10, Month::July, 2017),     // Asarnha Bucha Day
    (23, Month::October, 2017),  // Chulalongkorn Day
    (26, Month::October, 2017),  // Special Holiday
    // 2018
    (1, Month::March, 2018),    // Makha Bucha Day
    (29, Month::May, 2018),     // Wisakha Bucha Day
    (27, Month::July, 2018),    // Asarnha Bucha Day
    (23, Month::October, 2018), // Chulalongkorn Day
    // 2019
    (19, Month::February, 2019), // Makha Bucha Day
    (6, Month::May, 2019),       // Special Holiday
    (20, Month::May, 2019),      // Wisakha Bucha Day
    (16, Month::July, 2019),     // Asarnha Bucha Day
    // 2020
    (10, Month::February, 2020), // Makha Bucha Day
    (6, Month::May, 2020),       // Wisakha Bucha Day
    (6, Month::July, 2020),      // Asarnha Bucha Day
    (27, Month::July, 2020),     // Substitution for Songkran Festival
    (4, Month::September, 2020), // Substitution for Songkran Festival
    (7, Month::September, 2020), // Substitution for Songkran Festival
    (11, Month::December, 2020), // Special Holiday
    // 2021
    (12, Month::February, 2021),  // Special Holiday
    (26, Month::February, 2021),  // Makha Bucha Day
    (26, Month::May, 2021),       // Wisakha Bucha Day
    (26, Month::July, 2021),      // Substitution for Asarnha Bucha Day
    (24, Month::September, 2021), // Special Holiday
    (22, Month::October, 2021),   // Substitution for Chulalongkorn Day
    // 2022
    (16, Month::February, 2022), // Makha Bucha Day
    (16, Month::May, 2022),      // Substitution for Wisakha Bucha Day
    (13, Month::July, 2022),     // Asarnha Bucha Day
    (29, Month::July, 2022),     // Additional special holiday
    (14, Month::October, 2022),  // Additional special holiday
    (24, Month::October, 2022),  // Substitution for Chulalongkorn Day
    // 2023
    (6, Month::March, 2023),     // Makha Bucha Day
    (5, Month::May, 2023),       // Additional special holiday
    (5, Month::June, 2023),      // Substitution for H.M. Queen's birthday and Wisakha Bucha Day
    (1, Month::August, 2023),    // Asarnha Bucha Day
    (23, Month::October, 2023),  // Chulalongkorn Day
    (29, Month::December, 2023), // Substitution for New Year's Eve
    // 2024
    (26, Month::February, 2024), // Substitution for Makha Bucha Day
    (8, Month::April, 2024),     // Substitution for Chakri Memorial Day
    (12, Month::April, 2024),    // Additional holiday for Songkran festival
    (6, Month::May, 2024),       // Substitution for Coronation Day
    (22, Month::May, 2024),      // Wisakha Bucha Day
    (22, Month::July, 2024),     // Substitution for Asarnha Bucha Day
    (23, Month::October, 2024),  // Chulalongkorn Day
    // 2025
    (12, Month::February, 2025), // Makha Bucha Day
    (7, Month::April, 2025),     // Substitution for Chakri Memorial Day
    (5, Month::May, 2025),       // Substitution for Coronation Day
    (12, Month::May, 2025),      // Wisakha Bucha Day
    (10, Month::July, 2025),     // Asarnha Bucha Day
    (23, Month::October, 2025),  // Chulalongkorn Day
];

fn is_year_specific_holiday(d: Day, m: Month, y: Year) -> bool {
    YEAR_SPECIFIC_HOLIDAYS.contains(&(d, m, y))
}

impl CalendarImpl for Thailand {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Thailand stock exchange")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();

        if self.is_weekend(w)
            // New Year's Day
            || ((d == 1 || (d == 3 && w == Weekday::Monday)) && m == Month::January)
            // Chakri Memorial Day
            || ((d == 6 || ((d == 7 || d == 8) && w == Weekday::Monday)) && m == Month::April)
            // Songkran Festival (cancelled in 2020 due to Covid-19)
            || ((13..=15).contains(&d) && m == Month::April && y != 2020)
            // Substitution Songkran Festival (cancelled in 2020 due to Covid-19)
            || (d == 16 && matches!(w, Weekday::Monday | Weekday::Tuesday) && m == Month::April && y != 2020)
            // Labor Day
            || ((d == 1 || ((d == 2 || d == 3) && w == Weekday::Monday)) && m == Month::May)
            // Coronation Day
            || ((d == 4 || ((d == 5 || d == 6) && w == Weekday::Monday)) && m == Month::May && y >= 2019)
            // H.M. Queen Suthida's Birthday
            || ((d == 3 || ((d == 4 || d == 5) && w == Weekday::Monday)) && m == Month::June && y >= 2019)
            // H.M. King Maha Vajiralongkorn's Birthday
            || ((d == 28 || ((d == 29 || d == 30) && w == Weekday::Monday)) && m == Month::July && y >= 2017)
            // H.M. Queen Sirikit The Queen Mother's Birthday / Mother's Day
            || ((d == 12 || ((d == 13 || d == 14) && w == Weekday::Monday)) && m == Month::August)
            // H.M. King Bhumibol Adulyadej The Great Memorial Day
            || ((d == 13 || ((d == 14 || d == 15) && w == Weekday::Monday)) && m == Month::October && y >= 2017)
            // Chulalongkorn Day (moved in 2021)
            || ((d == 23 || ((d == 24 || d == 25) && w == Weekday::Monday)) && m == Month::October && y != 2021)
            // H.M. King Bhumibol Adulyadej The Great's Birthday / National Day / Father's Day
            || ((d == 5 || ((d == 6 || d == 7) && w == Weekday::Monday)) && m == Month::December)
            // Constitution Day
            || ((d == 10 || ((d == 11 || d == 12) && w == Weekday::Monday)) && m == Month::December)
            // New Year's Eve (moved in 2024)
            || ((d == 31 && m == Month::December)
                || (d == 2 && w == Weekday::Monday && m == Month::January && y != 2024))
            || is_year_specific_holiday(d, m, y)
        {
            return false;
        }
        true
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Thailand> for Calendar {
    fn from(c: Thailand) -> Self {
        Self::from_custom(c)
    }
}
