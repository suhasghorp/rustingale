//! Hong Kong calendar matching `ql/time/calendars/hongkong.hpp` and `hongkong.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`HongKong`] calendar (`QuantLib::HongKong::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HongKongMarket {
    /// Hong Kong Stock Exchange (default).
    #[default]
    HKEx,
}

/// Hong Kong calendar (`QuantLib::HongKong`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HongKong {
    market: HongKongMarket,
}

impl HongKong {
    /// Creates a `HongKong` calendar for the specified `market`.
    pub const fn new(market: HongKongMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> HongKongMarket {
        self.market
    }
}

/// Chronologically sorted lunar/movable Hong Kong holidays (2004–2026) from QuantLib v1.44.
const HKEX_SPECIAL_HOLIDAYS: &[(Year, Month, Day)] = &[
    // 2004
    (2004, Month::January, 22),   // Lunar New Year
    (2004, Month::January, 23),   // Lunar New Year
    (2004, Month::January, 24),   // Lunar New Year
    (2004, Month::April, 5),      // Ching Ming Festival
    (2004, Month::May, 26),       // Buddha's birthday
    (2004, Month::June, 22),      // Tuen Ng festival
    (2004, Month::September, 29), // Mid-autumn festival
    (2004, Month::October, 22),   // Chung Yeung
    // 2005
    (2005, Month::February, 9),   // Lunar New Year
    (2005, Month::February, 10),  // Lunar New Year
    (2005, Month::February, 11),  // Lunar New Year
    (2005, Month::April, 5),      // Ching Ming Festival
    (2005, Month::May, 16),       // Buddha's birthday
    (2005, Month::June, 11),      // Tuen Ng festival
    (2005, Month::September, 19), // Mid-autumn festival
    (2005, Month::October, 11),   // Chung Yeung festival
    // 2006
    (2006, Month::January, 28), // Lunar New Year
    (2006, Month::January, 29), // Lunar New Year
    (2006, Month::January, 30), // Lunar New Year
    (2006, Month::January, 31), // Lunar New Year
    (2006, Month::April, 5),    // Ching Ming Festival
    (2006, Month::May, 5),      // Buddha's birthday
    (2006, Month::May, 31),     // Tuen Ng festival
    (2006, Month::October, 7),  // Mid-autumn festival
    (2006, Month::October, 30), // Chung Yeung festival
    // 2007
    (2007, Month::February, 17),  // Lunar New Year
    (2007, Month::February, 18),  // Lunar New Year
    (2007, Month::February, 19),  // Lunar New Year
    (2007, Month::February, 20),  // Lunar New Year
    (2007, Month::April, 5),      // Ching Ming Festival
    (2007, Month::May, 24),       // Buddha's birthday
    (2007, Month::June, 19),      // Tuen Ng festival
    (2007, Month::September, 26), // Mid-autumn festival
    (2007, Month::October, 19),   // Chung Yeung festival
    // 2008
    (2008, Month::February, 7),   // Lunar New Year
    (2008, Month::February, 8),   // Lunar New Year
    (2008, Month::February, 9),   // Lunar New Year
    (2008, Month::April, 4),      // Ching Ming Festival
    (2008, Month::May, 12),       // Buddha's birthday
    (2008, Month::June, 9),       // Tuen Ng festival
    (2008, Month::September, 15), // Mid-autumn festival
    (2008, Month::October, 7),    // Chung Yeung festival
    // 2009
    (2009, Month::January, 26), // Lunar New Year
    (2009, Month::January, 27), // Lunar New Year
    (2009, Month::January, 28), // Lunar New Year
    (2009, Month::April, 4),    // Ching Ming Festival
    (2009, Month::May, 2),      // Buddha's birthday
    (2009, Month::May, 28),     // Tuen Ng festival
    (2009, Month::October, 3),  // Mid-autumn festival
    (2009, Month::October, 26), // Chung Yeung festival
    // 2010
    (2010, Month::February, 15),  // Lunar New Year
    (2010, Month::February, 16),  // Lunar New Year
    (2010, Month::April, 6),      // Ching Ming Festival
    (2010, Month::May, 21),       // Buddha's birthday
    (2010, Month::June, 16),      // Tuen Ng festival
    (2010, Month::September, 23), // Mid-autumn festival
    // 2011
    (2011, Month::February, 3),   // Lunar New Year
    (2011, Month::February, 4),   // Lunar New Year
    (2011, Month::April, 5),      // Ching Ming Festival
    (2011, Month::May, 10),       // Buddha's birthday
    (2011, Month::June, 6),       // Tuen Ng festival
    (2011, Month::September, 13), // Mid-autumn festival
    (2011, Month::October, 5),    // Chung Yeung festival
    (2011, Month::December, 27),  // Second day after Christmas
    // 2012
    (2012, Month::January, 23), // Lunar New Year
    (2012, Month::January, 24), // Lunar New Year
    (2012, Month::January, 25), // Lunar New Year
    (2012, Month::April, 4),    // Ching Ming Festival
    (2012, Month::May, 10),     // Buddha's birthday
    (2012, Month::October, 1),  // Mid-autumn festival
    (2012, Month::October, 23), // Chung Yeung festival
    // 2013
    (2013, Month::February, 11),  // Lunar New Year
    (2013, Month::February, 12),  // Lunar New Year
    (2013, Month::February, 13),  // Lunar New Year
    (2013, Month::April, 4),      // Ching Ming Festival
    (2013, Month::May, 17),       // Buddha's birthday
    (2013, Month::June, 12),      // Tuen Ng festival
    (2013, Month::September, 20), // Mid-autumn festival
    (2013, Month::October, 14),   // Chung Yeung festival
    // 2014
    (2014, Month::January, 31),  // Lunar New Year
    (2014, Month::February, 1),  // Lunar New Year
    (2014, Month::February, 2),  // Lunar New Year
    (2014, Month::February, 3),  // Lunar New Year
    (2014, Month::May, 6),       // Buddha's birthday
    (2014, Month::June, 2),      // Tuen Ng festival
    (2014, Month::September, 9), // Mid-autumn festival
    (2014, Month::October, 2),   // Chung Yeung festival
    // 2015
    (2015, Month::February, 19),  // Lunar New Year
    (2015, Month::February, 20),  // Lunar New Year
    (2015, Month::April, 7),      // The day following Easter Monday
    (2015, Month::May, 25),       // Buddha's birthday
    (2015, Month::June, 20),      // Tuen Ng festival
    (2015, Month::September, 3), // 70th anniversary of victory of Chinese people's war of resistance
    (2015, Month::September, 28), // Mid-autumn festival
    (2015, Month::October, 21),  // Chung Yeung festival
    // 2016
    (2016, Month::February, 8),   // Lunar New Year
    (2016, Month::February, 9),   // Lunar New Year
    (2016, Month::February, 10),  // Lunar New Year
    (2016, Month::April, 4),      // Ching Ming Festival
    (2016, Month::June, 9),       // Tuen Ng festival
    (2016, Month::September, 16), // Mid-autumn festival
    (2016, Month::October, 10),   // Chung Yeung festival
    (2016, Month::December, 27),  // Second day after Christmas
    // 2017
    (2017, Month::January, 30), // Lunar New Year
    (2017, Month::January, 31), // Lunar New Year
    (2017, Month::April, 4),    // Ching Ming Festival
    (2017, Month::May, 3),      // Buddha's birthday
    (2017, Month::May, 30),     // Tuen Ng festival
    (2017, Month::October, 5),  // Mid-autumn festival
    // 2018
    (2018, Month::February, 16),  // Lunar New Year
    (2018, Month::February, 19),  // Lunar New Year
    (2018, Month::April, 5),      // Ching Ming Festival
    (2018, Month::May, 22),       // Buddha's birthday
    (2018, Month::June, 18),      // Tuen Ng festival
    (2018, Month::September, 25), // Mid-autumn festival
    (2018, Month::October, 17),   // Chung Yeung festival
    // 2019
    (2019, Month::February, 5), // Lunar New Year
    (2019, Month::February, 6), // Lunar New Year
    (2019, Month::February, 7), // Lunar New Year
    (2019, Month::April, 5),    // Ching Ming Festival
    (2019, Month::June, 7),     // Tuen Ng festival
    (2019, Month::October, 7),  // Chung Yeung festival
    // 2020
    (2020, Month::January, 27), // Lunar New Year
    (2020, Month::January, 28), // Lunar New Year
    (2020, Month::April, 4),    // Ching Ming Festival
    (2020, Month::April, 30),   // Buddha's birthday
    (2020, Month::June, 25),    // Tuen Ng festival
    (2020, Month::October, 2),  // Mid-autumn festival
    (2020, Month::October, 26), // Chung Yeung festival
    // 2021
    (2021, Month::February, 12),  // Lunar New Year
    (2021, Month::February, 15),  // Lunar New Year
    (2021, Month::April, 5),      // Ching Ming Festival
    (2021, Month::May, 19),       // Buddha's birthday
    (2021, Month::June, 14),      // Tuen Ng festival
    (2021, Month::September, 22), // Mid-autumn festival
    (2021, Month::October, 14),   // Chung Yeung festival
    // 2022
    (2022, Month::February, 1),   // Lunar New Year
    (2022, Month::February, 2),   // Lunar New Year
    (2022, Month::February, 3),   // Lunar New Year
    (2022, Month::April, 5),      // Ching Ming Festival
    (2022, Month::May, 9),        // Buddha's birthday
    (2022, Month::June, 3),       // Tuen Ng festival
    (2022, Month::September, 12), // Mid-autumn festival
    (2022, Month::October, 4),    // Chung Yeung festival
    // 2023
    (2023, Month::January, 23), // Lunar New Year
    (2023, Month::January, 24), // Lunar New Year
    (2023, Month::January, 25), // Lunar New Year
    (2023, Month::April, 5),    // Ching Ming Festival
    (2023, Month::May, 26),     // Buddha's birthday
    (2023, Month::June, 22),    // Tuen Ng festival
    (2023, Month::October, 23), // Chung Yeung festival
    // 2024
    (2024, Month::February, 12),  // Lunar New Year
    (2024, Month::February, 13),  // Lunar New Year
    (2024, Month::April, 4),      // Ching Ming Festival
    (2024, Month::May, 15),       // Buddha's birthday
    (2024, Month::June, 10),      // Tuen Ng festival
    (2024, Month::September, 18), // Mid-autumn festival
    (2024, Month::October, 11),   // Chung Yeung festival
    // 2025
    (2025, Month::January, 29), // Lunar New Year
    (2025, Month::January, 30), // Lunar New Year
    (2025, Month::January, 31), // Lunar New Year
    (2025, Month::April, 4),    // Ching Ming Festival
    (2025, Month::May, 5),      // Buddha's birthday
    (2025, Month::October, 7),  // Mid-autumn festival
    (2025, Month::October, 29), // Chung Yeung festival
    // 2026
    (2026, Month::February, 17), // Lunar New Year
    (2026, Month::February, 18), // Lunar New Year
    (2026, Month::February, 19), // Lunar New Year
    (2026, Month::April, 7),     // The day following Easter Monday
    (2026, Month::May, 25),      // Buddha's birthday
    (2026, Month::June, 19),     // Tuen Ng festival
    (2026, Month::October, 19),  // Chung Yeung festival
];

impl CalendarImpl for HongKong {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            HongKongMarket::HKEx => "Hong Kong stock exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d, dd) = date.ymd_doy();
        let em = western_easter_monday(y).unwrap_or(-100);

        if self.is_weekend(w)
            // New Year's Day
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
            // Good Friday
            || (dd == em - 3)
            // Easter Monday
            || (dd == em)
            // Labor Day
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::May)
            // SAR Establishment Day
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::July)
            // National Day
            || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::October)
            // Christmas Day
            || (d == 25 && m == Month::December)
            // Boxing Day
            || (d == 26 && m == Month::December)
        {
            return false;
        }

        HKEX_SPECIAL_HOLIDAYS.binary_search(&(y, m, d)).is_err()
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<HongKong> for Calendar {
    fn from(c: HongKong) -> Self {
        Self::from_custom(c)
    }
}
