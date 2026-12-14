//! Chinese calendars matching `ql/time/calendars/china.hpp` and `china.cpp`.

use crate::calendar::{Calendar, CalendarImpl, CalendarRepr, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for [`China`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ChinaMarket {
    /// Shanghai stock exchange (default).
    #[default]
    SSE,
    /// China interbank market calendar.
    IB,
}

/// Chinese calendar (`QuantLib::China`).
///
/// Supports `SSE` (`"Shanghai stock exchange"`) and `IB` (`"China inter bank market"`) markets.
/// The `IB` market treats all `SSE` business days plus official working weekends as business days.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct China {
    market: ChinaMarket,
}

impl China {
    /// Creates a [`China`] calendar for the given `market`.
    pub const fn new(market: ChinaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> ChinaMarket {
        self.market
    }
}

fn is_new_years_day(y: Year, m: Month, d: Day) -> bool {
    (d == 1 && m == Month::January)
        || (y == 2005 && d == 3 && m == Month::January)
        || (y == 2006 && (d == 2 || d == 3) && m == Month::January)
        || (y == 2007 && d <= 3 && m == Month::January)
        || (y == 2007 && d == 31 && m == Month::December)
        || (y == 2009 && d == 2 && m == Month::January)
        || (y == 2011 && d == 3 && m == Month::January)
        || (y == 2012 && (d == 2 || d == 3) && m == Month::January)
        || (y == 2013 && d <= 3 && m == Month::January)
        || (y == 2014 && d == 1 && m == Month::January)
        || (y == 2015 && d <= 3 && m == Month::January)
        || (y == 2017 && d == 2 && m == Month::January)
        || (y == 2018 && d == 1 && m == Month::January)
        || (y == 2018 && d == 31 && m == Month::December)
        || (y == 2019 && d == 1 && m == Month::January)
        || (y == 2020 && d == 1 && m == Month::January)
        || (y == 2021 && d == 1 && m == Month::January)
        || (y == 2022 && d == 3 && m == Month::January)
        || (y == 2023 && d == 2 && m == Month::January)
        || (y == 2026 && (d == 1 || d == 2) && m == Month::January)
}

fn is_chinese_new_year(y: Year, m: Month, d: Day) -> bool {
    match y {
        2004 => (19..=28).contains(&d) && m == Month::January,
        2005 => (7..=15).contains(&d) && m == Month::February,
        2006 => (d >= 26 && m == Month::January) || (d <= 3 && m == Month::February),
        2007 => (17..=25).contains(&d) && m == Month::February,
        2008 => (6..=12).contains(&d) && m == Month::February,
        2009 => (26..=30).contains(&d) && m == Month::January,
        2010 => (15..=19).contains(&d) && m == Month::February,
        2011 => (2..=8).contains(&d) && m == Month::February,
        2012 => (23..=28).contains(&d) && m == Month::January,
        2013 => (11..=15).contains(&d) && m == Month::February,
        2014 => (d >= 31 && m == Month::January) || (d <= 6 && m == Month::February),
        2015 => (18..=24).contains(&d) && m == Month::February,
        2016 => (8..=12).contains(&d) && m == Month::February,
        2017 => (d >= 27 && m == Month::January) || (d <= 2 && m == Month::February),
        2018 => (15..=21).contains(&d) && m == Month::February,
        2019 => (4..=8).contains(&d) && m == Month::February,
        2020 => (d == 24 || (27..=31).contains(&d)) && m == Month::January,
        2021 => matches!(d, 11 | 12 | 15 | 16 | 17) && m == Month::February,
        2022 => (d == 31 && m == Month::January) || (d <= 4 && m == Month::February),
        2023 => (23..=27).contains(&d) && m == Month::January,
        2024 => (d == 9 || (12..=16).contains(&d)) && m == Month::February,
        2025 => {
            ((28..=31).contains(&d) && m == Month::January)
                || ((3..=4).contains(&d) && m == Month::February)
        }
        2026 => ((16..=20).contains(&d) || d == 23) && m == Month::February,
        _ => false,
    }
}

fn is_ching_ming_festival(y: Year, m: Month, d: Day) -> bool {
    if m != Month::April {
        return false;
    }
    match y {
        ..=2008 | 2016 | 2025 => d == 4,
        2009 | 2020 | 2026 => d == 6,
        2010 | 2019 | 2021 | 2023 => d == 5,
        2011 => (3..=5).contains(&d),
        2012 => (2..=4).contains(&d),
        2013 | 2022 | 2024 => (4..=5).contains(&d),
        2014 => d == 7,
        2015 | 2018 => (5..=6).contains(&d),
        2017 => (3..=4).contains(&d),
        _ => false,
    }
}

fn is_labor_day(y: Year, m: Month, d: Day) -> bool {
    match y {
        ..=2007 => (1..=7).contains(&d) && m == Month::May,
        2008 | 2016 => (1..=2).contains(&d) && m == Month::May,
        2009 | 2015 | 2017 => d == 1 && m == Month::May,
        2010 => d == 3 && m == Month::May,
        2011 => d == 2 && m == Month::May,
        2012 | 2018 => (d == 30 && m == Month::April) || (d == 1 && m == Month::May),
        2013 => (d >= 29 && m == Month::April) || (d == 1 && m == Month::May),
        2014 | 2019 | 2023 | 2024 => (1..=3).contains(&d) && m == Month::May,
        2020 | 2026 => matches!(d, 1 | 4 | 5) && m == Month::May,
        2021 => matches!(d, 3..=5) && m == Month::May,
        2022 => (2..=4).contains(&d) && m == Month::May,
        2025 => matches!(d, 1 | 2 | 5) && m == Month::May,
        _ => false,
    }
}

fn is_tuen_ng_festival(y: Year, m: Month, d: Day) -> bool {
    match y {
        ..=2008 => d == 9 && m == Month::June,
        2009 => (d == 28 || d == 29) && m == Month::May,
        2010 => (14..=16).contains(&d) && m == Month::June,
        2011 => (4..=6).contains(&d) && m == Month::June,
        2012 => (22..=24).contains(&d) && m == Month::June,
        2013 => (10..=12).contains(&d) && m == Month::June,
        2014 | 2025 => d == 2 && m == Month::June,
        2015 => d == 22 && m == Month::June,
        2016 => (9..=10).contains(&d) && m == Month::June,
        2017 => (29..=30).contains(&d) && m == Month::May,
        2018 => d == 18 && m == Month::June,
        2019 => d == 7 && m == Month::June,
        2020 => (25..=26).contains(&d) && m == Month::June,
        2021 => d == 14 && m == Month::June,
        2022 => d == 3 && m == Month::June,
        2023 => (22..=23).contains(&d) && m == Month::June,
        2024 => d == 10 && m == Month::June,
        2026 => d == 19 && m == Month::June,
        _ => false,
    }
}

fn is_mid_autumn_festival(y: Year, m: Month, d: Day) -> bool {
    if m != Month::September {
        return false;
    }
    match y {
        ..=2008 => d == 15,
        2010 => (22..=24).contains(&d),
        2011 => (10..=12).contains(&d),
        2012 => d == 30,
        2013 => (19..=20).contains(&d),
        2014 => d == 8,
        2015 => d == 27,
        2016 => (15..=16).contains(&d),
        2018 => d == 24,
        2019 => d == 13,
        2021 => d == 20 || d == 21,
        2022 => d == 12,
        2023 => d == 29,
        2024 => (16..=17).contains(&d),
        2026 => d == 25,
        _ => false,
    }
}

fn is_national_day(y: Year, m: Month, d: Day) -> bool {
    match y {
        ..=2007 | 2010..=2015 | 2019 => (1..=7).contains(&d) && m == Month::October,
        2008 => (d >= 29 && m == Month::September) || (d <= 3 && m == Month::October),
        2009 => (1..=8).contains(&d) && m == Month::October,
        2016 | 2022 => (3..=7).contains(&d) && m == Month::October,
        2017 | 2023 => (2..=6).contains(&d) && m == Month::October,
        2018 => (1..=5).contains(&d) && m == Month::October,
        2020 => ((1..=2).contains(&d) || (5..=8).contains(&d)) && m == Month::October,
        2021 => matches!(d, 1 | 4..=7) && m == Month::October,
        2024 => ((1..=4).contains(&d) || d == 7) && m == Month::October,
        2025 => ((1..=3).contains(&d) || (6..=8).contains(&d)) && m == Month::October,
        2026 => ((1..=2).contains(&d) || (5..=7).contains(&d)) && m == Month::October,
        _ => false,
    }
}

fn is_sse_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    let is_holiday = is_western_weekend(w)
        || is_new_years_day(y, m, d)
        || is_chinese_new_year(y, m, d)
        || is_ching_ming_festival(y, m, d)
        || is_labor_day(y, m, d)
        || is_tuen_ng_festival(y, m, d)
        || is_mid_autumn_festival(y, m, d)
        || is_national_day(y, m, d)
        // 70th anniversary of the victory of anti-Japanese war
        || (y == 2015 && (3..=4).contains(&d) && m == Month::September);

    !is_holiday
}

/// Official interbank working weekends (sorted chronologically for binary search).
const IB_WORKING_WEEKENDS: &[(Year, Month, Day)] = &[
    // 2005
    (2005, Month::February, 5),
    (2005, Month::February, 6),
    (2005, Month::April, 30),
    (2005, Month::May, 8),
    (2005, Month::October, 8),
    (2005, Month::October, 9),
    (2005, Month::December, 31),
    // 2006
    (2006, Month::January, 28),
    (2006, Month::April, 29),
    (2006, Month::April, 30),
    (2006, Month::September, 30),
    (2006, Month::December, 30),
    (2006, Month::December, 31),
    // 2007
    (2007, Month::February, 17),
    (2007, Month::February, 25),
    (2007, Month::April, 28),
    (2007, Month::April, 29),
    (2007, Month::September, 29),
    (2007, Month::September, 30),
    (2007, Month::December, 29),
    // 2008
    (2008, Month::February, 2),
    (2008, Month::February, 3),
    (2008, Month::May, 4),
    (2008, Month::September, 27),
    (2008, Month::September, 28),
    // 2009
    (2009, Month::January, 4),
    (2009, Month::January, 24),
    (2009, Month::February, 1),
    (2009, Month::May, 31),
    (2009, Month::September, 27),
    (2009, Month::October, 10),
    // 2010
    (2010, Month::February, 20),
    (2010, Month::February, 21),
    (2010, Month::June, 12),
    (2010, Month::June, 13),
    (2010, Month::September, 19),
    (2010, Month::September, 25),
    (2010, Month::September, 26),
    (2010, Month::October, 9),
    // 2011
    (2011, Month::January, 30),
    (2011, Month::February, 12),
    (2011, Month::April, 2),
    (2011, Month::October, 8),
    (2011, Month::October, 9),
    (2011, Month::December, 31),
    // 2012
    (2012, Month::January, 21),
    (2012, Month::January, 29),
    (2012, Month::March, 31),
    (2012, Month::April, 1),
    (2012, Month::April, 28),
    (2012, Month::September, 29),
    // 2013
    (2013, Month::January, 5),
    (2013, Month::January, 6),
    (2013, Month::February, 16),
    (2013, Month::February, 17),
    (2013, Month::April, 7),
    (2013, Month::April, 27),
    (2013, Month::April, 28),
    (2013, Month::June, 8),
    (2013, Month::June, 9),
    (2013, Month::September, 22),
    (2013, Month::September, 29),
    (2013, Month::October, 12),
    // 2014
    (2014, Month::January, 26),
    (2014, Month::February, 8),
    (2014, Month::May, 4),
    (2014, Month::September, 28),
    (2014, Month::October, 11),
    // 2015
    (2015, Month::January, 4),
    (2015, Month::February, 15),
    (2015, Month::February, 28),
    (2015, Month::September, 6),
    (2015, Month::October, 10),
    // 2016
    (2016, Month::February, 6),
    (2016, Month::February, 14),
    (2016, Month::June, 12),
    (2016, Month::September, 18),
    (2016, Month::October, 8),
    (2016, Month::October, 9),
    // 2017
    (2017, Month::January, 22),
    (2017, Month::February, 4),
    (2017, Month::April, 1),
    (2017, Month::May, 27),
    (2017, Month::September, 30),
    // 2018
    (2018, Month::February, 11),
    (2018, Month::February, 24),
    (2018, Month::April, 8),
    (2018, Month::April, 28),
    (2018, Month::September, 29),
    (2018, Month::September, 30),
    (2018, Month::December, 29),
    // 2019
    (2019, Month::February, 2),
    (2019, Month::February, 3),
    (2019, Month::April, 28),
    (2019, Month::May, 5),
    (2019, Month::September, 29),
    (2019, Month::October, 12),
    // 2020
    (2020, Month::January, 19),
    (2020, Month::April, 26),
    (2020, Month::May, 9),
    (2020, Month::June, 28),
    (2020, Month::September, 27),
    (2020, Month::October, 10),
    // 2021
    (2021, Month::February, 7),
    (2021, Month::February, 20),
    (2021, Month::April, 25),
    (2021, Month::May, 8),
    (2021, Month::September, 18),
    (2021, Month::September, 26),
    (2021, Month::October, 9),
    // 2022
    (2022, Month::January, 29),
    (2022, Month::January, 30),
    (2022, Month::April, 2),
    (2022, Month::April, 24),
    (2022, Month::May, 7),
    (2022, Month::October, 8),
    (2022, Month::October, 9),
    // 2023
    (2023, Month::January, 28),
    (2023, Month::January, 29),
    (2023, Month::April, 23),
    (2023, Month::May, 6),
    (2023, Month::June, 25),
    (2023, Month::October, 7),
    (2023, Month::October, 8),
    // 2024
    (2024, Month::February, 4),
    (2024, Month::February, 9),
    (2024, Month::February, 18),
    (2024, Month::April, 7),
    (2024, Month::April, 28),
    (2024, Month::May, 11),
    (2024, Month::September, 14),
    (2024, Month::September, 29),
    (2024, Month::October, 12),
    // 2025
    (2025, Month::January, 26),
    (2025, Month::February, 8),
    (2025, Month::April, 27),
    (2025, Month::September, 28),
    (2025, Month::October, 11),
    // 2026
    (2026, Month::January, 4),
    (2026, Month::February, 14),
    (2026, Month::February, 28),
    (2026, Month::May, 9),
    (2026, Month::September, 20),
    (2026, Month::October, 10),
];

fn is_ib_working_weekend(date: Date) -> bool {
    IB_WORKING_WEEKENDS
        .binary_search(&(date.year(), date.month(), date.day_of_month()))
        .is_ok()
}

impl CalendarImpl for China {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            ChinaMarket::SSE => "Shanghai stock exchange",
            ChinaMarket::IB => "China inter bank market",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.market {
            ChinaMarket::SSE => is_sse_business_day(date),
            ChinaMarket::IB => is_sse_business_day(date) || is_ib_working_weekend(date),
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<China> for Calendar {
    fn from(c: China) -> Self {
        Self::from_repr(CalendarRepr::China(c))
    }
}
