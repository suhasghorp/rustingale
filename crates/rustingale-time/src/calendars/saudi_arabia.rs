//! Saudi Arabian calendar matching `ql/time/calendars/saudiarabia.hpp` and `saudiarabia.cpp`.

use crate::calendar::{Calendar, CalendarImpl};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`SaudiArabia`] calendar (`QuantLib::SaudiArabia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SaudiArabiaMarket {
    /// Tadawul financial market (default).
    #[default]
    Tadawul,
}

/// Saudi Arabian calendar (`QuantLib::SaudiArabia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SaudiArabia {
    market: SaudiArabiaMarket,
}

impl SaudiArabia {
    /// Creates a `SaudiArabia` calendar for the specified `market`.
    pub const fn new(market: SaudiArabiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> SaudiArabiaMarket {
        self.market
    }
}

/// Inclusive `(year, month, day)` date windows for Tadawul Eid Al-Adha holidays (1998–2029).
type Ymd = (Year, Month, Day);
type DateRange = (Ymd, Ymd);

const EID_AL_ADHA_RANGES: &[DateRange] = &[
    ((1998, Month::April, 6), (1998, Month::April, 11)),
    ((1999, Month::March, 26), (1999, Month::March, 31)),
    ((2000, Month::March, 15), (2000, Month::March, 20)),
    ((2001, Month::March, 4), (2001, Month::March, 9)),
    ((2002, Month::February, 22), (2002, Month::February, 27)),
    ((2003, Month::February, 11), (2003, Month::February, 16)),
    ((2004, Month::January, 31), (2004, Month::February, 5)),
    ((2005, Month::January, 20), (2005, Month::January, 25)),
    ((2006, Month::January, 9), (2006, Month::January, 14)),
    ((2006, Month::December, 30), (2007, Month::January, 4)),
    ((2007, Month::December, 19), (2007, Month::December, 24)),
    ((2008, Month::December, 7), (2008, Month::December, 12)),
    ((2009, Month::November, 26), (2009, Month::December, 1)),
    ((2010, Month::November, 15), (2010, Month::November, 20)),
    ((2011, Month::November, 5), (2011, Month::November, 10)),
    ((2012, Month::October, 25), (2012, Month::November, 3)),
    ((2013, Month::October, 11), (2013, Month::October, 19)),
    ((2014, Month::October, 3), (2014, Month::October, 11)),
    ((2015, Month::September, 22), (2015, Month::September, 27)),
    ((2016, Month::September, 10), (2016, Month::September, 15)),
    ((2017, Month::August, 31), (2017, Month::September, 5)),
    ((2018, Month::August, 22), (2018, Month::August, 27)),
    ((2019, Month::August, 11), (2019, Month::August, 16)),
    ((2020, Month::July, 30), (2020, Month::August, 4)),
    ((2021, Month::July, 19), (2021, Month::July, 24)),
    ((2022, Month::July, 9), (2022, Month::July, 14)),
    ((2023, Month::June, 23), (2023, Month::July, 1)),
    ((2024, Month::June, 14), (2024, Month::June, 22)),
    ((2025, Month::June, 5), (2025, Month::June, 10)),
    ((2026, Month::May, 22), (2026, Month::May, 30)),
    ((2027, Month::May, 16), (2027, Month::May, 20)),
    ((2028, Month::May, 3), (2028, Month::May, 9)),
    ((2029, Month::April, 22), (2029, Month::April, 26)),
];

/// Inclusive `(year, month, day)` date windows for Tadawul Eid Al-Fitr holidays (2001–2029).
const EID_AL_FITR_RANGES: &[DateRange] = &[
    ((2001, Month::December, 15), (2001, Month::December, 20)),
    ((2002, Month::December, 4), (2002, Month::December, 9)),
    ((2003, Month::November, 24), (2003, Month::November, 29)),
    ((2004, Month::November, 12), (2004, Month::November, 17)),
    ((2005, Month::November, 2), (2005, Month::November, 7)),
    ((2006, Month::October, 22), (2006, Month::October, 27)),
    ((2007, Month::October, 11), (2007, Month::October, 16)),
    ((2008, Month::September, 29), (2008, Month::October, 4)),
    ((2009, Month::September, 19), (2009, Month::September, 24)),
    ((2010, Month::September, 9), (2010, Month::September, 14)),
    ((2011, Month::August, 29), (2011, Month::September, 3)),
    ((2012, Month::August, 16), (2012, Month::August, 24)),
    ((2013, Month::August, 6), (2013, Month::August, 12)),
    ((2014, Month::July, 25), (2014, Month::August, 3)),
    ((2015, Month::July, 18), (2015, Month::July, 21)),
    ((2016, Month::July, 5), (2016, Month::July, 10)),
    ((2017, Month::June, 24), (2017, Month::June, 29)),
    ((2018, Month::June, 14), (2018, Month::June, 19)),
    ((2019, Month::June, 3), (2019, Month::June, 8)),
    ((2020, Month::May, 23), (2020, Month::May, 28)),
    ((2021, Month::May, 12), (2021, Month::May, 17)),
    ((2022, Month::May, 1), (2022, Month::May, 6)),
    ((2023, Month::April, 17), (2023, Month::April, 25)),
    ((2024, Month::April, 4), (2024, Month::April, 14)),
    ((2025, Month::March, 27), (2025, Month::April, 2)),
    ((2026, Month::March, 17), (2026, Month::March, 23)),
    ((2027, Month::March, 7), (2027, Month::March, 11)),
    ((2028, Month::February, 27), (2028, Month::March, 2)),
    ((2029, Month::February, 12), (2029, Month::February, 18)),
];

fn is_true_weekend(date: Date) -> bool {
    // The Saudi weekend changed from Thursday/Friday to Friday/Saturday on 29 June 2013.
    let w = date.weekday();
    let ymd = (date.year(), date.month(), date.day_of_month());
    if ymd < (2013, Month::June, 29) {
        matches!(w, Weekday::Thursday | Weekday::Friday)
    } else {
        matches!(w, Weekday::Friday | Weekday::Saturday)
    }
}

fn is_in_ranges(ymd: (Year, Month, Day), ranges: &[DateRange]) -> bool {
    ranges
        .iter()
        .any(|&(start, end)| (start..=end).contains(&ymd))
}

impl CalendarImpl for SaudiArabia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            SaudiArabiaMarket::Tadawul => "Tadawul",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        let (y, m, d) = date.ymd();
        let w = date.weekday();
        let ymd = (y, m, d);

        !(is_true_weekend(date)
            || is_in_ranges(ymd, EID_AL_ADHA_RANGES)
            || is_in_ranges(ymd, EID_AL_FITR_RANGES)
            // National Day
            || (d == 23 && m == Month::September)
            // Founding Day (from 2022; rolls to the following Sunday when on Fri/Sat)
            || ((d == 22 || (matches!(d, 23 | 24) && w == Weekday::Sunday))
                && m == Month::February
                && y >= 2022)
            // One-shot holidays
            || (d == 26 && m == Month::February && y == 2011)
            || (d == 19 && m == Month::March && y == 2011))
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        matches!(weekday, Weekday::Friday | Weekday::Saturday)
    }
}

impl From<SaudiArabia> for Calendar {
    fn from(c: SaudiArabia) -> Self {
        Self::from_custom(c)
    }
}
