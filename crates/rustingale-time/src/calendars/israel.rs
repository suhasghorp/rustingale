//! Israeli calendar matching `ql/time/calendars/israel.hpp` and `israel.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend, western_easter_monday};
use crate::date::{Date, Day, Month, SerialNumber, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Israel`] calendar (`QuantLib::Israel::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IsraelMarket {
    /// Generic settlement calendar (deprecated in QuantLib v1.43; uses [`Self::TASE`]).
    Settlement,
    /// Tel Aviv Stock Exchange calendar (Fri/Sat weekends before 2026-01-05, Sat/Sun afterwards; default).
    #[default]
    TASE,
    /// SHIR fixing calendar (Sat/Sun weekends).
    SHIR,
    /// Telbor fixing calendar (Sat/Sun weekends).
    Telbor,
}

/// Israeli calendar (`QuantLib::Israel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Israel {
    market: IsraelMarket,
}

impl Israel {
    /// Creates an `Israel` calendar for the specified `market`.
    pub const fn new(market: IsraelMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> IsraelMarket {
        self.market
    }
}

const PURIM_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::March, 21),
    (2001, Month::March, 9),
    (2002, Month::February, 26),
    (2003, Month::March, 18),
    (2004, Month::March, 7),
    (2005, Month::March, 25),
    (2006, Month::March, 14),
    (2007, Month::March, 4),
    (2008, Month::March, 21),
    (2009, Month::March, 10),
    (2010, Month::February, 28),
    (2011, Month::March, 20),
    (2012, Month::March, 8),
    (2013, Month::February, 24),
    (2014, Month::March, 16),
    (2015, Month::March, 5),
    (2016, Month::March, 24),
    (2017, Month::March, 12),
    (2018, Month::March, 1),
    (2019, Month::March, 21),
    (2020, Month::March, 10),
    (2021, Month::February, 26),
    (2022, Month::March, 17),
    (2023, Month::March, 7),
    (2024, Month::March, 24),
    (2025, Month::March, 14),
    (2026, Month::March, 3),
    (2027, Month::March, 23),
    (2028, Month::March, 12),
    (2029, Month::March, 1),
    (2030, Month::March, 19),
    (2031, Month::March, 9),
    (2032, Month::February, 26),
    (2033, Month::March, 15),
    (2034, Month::March, 5),
    (2035, Month::March, 25),
    (2036, Month::March, 13),
    (2037, Month::March, 1),
    (2038, Month::March, 21),
    (2039, Month::March, 10),
    (2040, Month::February, 28),
    (2041, Month::March, 17),
    (2042, Month::March, 6),
    (2043, Month::March, 26),
    (2044, Month::March, 13),
    (2045, Month::March, 3),
    (2046, Month::March, 22),
    (2047, Month::March, 12),
    (2048, Month::February, 28),
    (2049, Month::March, 18),
    (2050, Month::March, 8),
];

const PASSOVER_1ST_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::April, 20),
    (2001, Month::April, 8),
    (2002, Month::March, 28),
    (2003, Month::April, 17),
    (2004, Month::April, 6),
    (2005, Month::April, 24),
    (2006, Month::April, 13),
    (2007, Month::April, 3),
    (2008, Month::April, 20),
    (2009, Month::April, 9),
    (2010, Month::March, 30),
    (2011, Month::April, 19),
    (2012, Month::April, 7),
    (2013, Month::March, 26),
    (2014, Month::April, 15),
    (2015, Month::April, 4),
    (2016, Month::April, 23),
    (2017, Month::April, 11),
    (2018, Month::March, 31),
    (2019, Month::April, 20),
    (2020, Month::April, 9),
    (2021, Month::March, 28),
    (2022, Month::April, 16),
    (2023, Month::April, 6),
    (2024, Month::April, 23),
    (2025, Month::April, 13),
    (2026, Month::April, 2),
    (2027, Month::April, 22),
    (2028, Month::April, 11),
    (2029, Month::March, 31),
    (2030, Month::April, 18),
    (2031, Month::April, 8),
    (2032, Month::March, 27),
    (2033, Month::April, 14),
    (2034, Month::April, 4),
    (2035, Month::April, 24),
    (2036, Month::April, 12),
    (2037, Month::March, 31),
    (2038, Month::April, 20),
    (2039, Month::April, 9),
    (2040, Month::March, 29),
    (2041, Month::April, 16),
    (2042, Month::April, 5),
    (2043, Month::April, 25),
    (2044, Month::April, 12),
    (2045, Month::April, 2),
    (2046, Month::April, 21),
    (2047, Month::April, 11),
    (2048, Month::March, 29),
    (2049, Month::April, 17),
    (2050, Month::April, 7),
];

const INDEPENDENCE_DAY_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::May, 10),
    (2001, Month::April, 26),
    (2002, Month::April, 17),
    (2003, Month::May, 7),
    (2004, Month::April, 27),
    (2005, Month::May, 12),
    (2006, Month::May, 3),
    (2007, Month::April, 24),
    (2008, Month::May, 8),
    (2009, Month::April, 29),
    (2010, Month::April, 20),
    (2011, Month::May, 10),
    (2012, Month::April, 26),
    (2013, Month::April, 16),
    (2014, Month::May, 6),
    (2015, Month::April, 23),
    (2016, Month::May, 12),
    (2017, Month::May, 2),
    (2018, Month::April, 19),
    (2019, Month::May, 9),
    (2020, Month::April, 29),
    (2021, Month::April, 15),
    (2022, Month::May, 5),
    (2023, Month::April, 26),
    (2024, Month::May, 14),
    (2025, Month::May, 1),
    (2026, Month::April, 22),
    (2027, Month::May, 12),
    (2028, Month::May, 2),
    (2029, Month::April, 19),
    (2030, Month::May, 8),
    (2031, Month::April, 29),
    (2032, Month::April, 15),
    (2033, Month::May, 4),
    (2034, Month::April, 25),
    (2035, Month::May, 15),
    (2036, Month::May, 1),
    (2037, Month::April, 21),
    (2038, Month::May, 10),
    (2039, Month::April, 28),
    (2040, Month::April, 18),
    (2041, Month::May, 7),
    (2042, Month::April, 24),
    (2043, Month::May, 14),
    (2044, Month::May, 3),
    (2045, Month::April, 20),
    (2046, Month::May, 10),
    (2047, Month::May, 1),
    (2048, Month::April, 16),
    (2049, Month::May, 6),
    (2050, Month::April, 27),
];

const SHAVUOT_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::June, 9),
    (2001, Month::May, 28),
    (2002, Month::May, 17),
    (2003, Month::June, 6),
    (2004, Month::May, 26),
    (2005, Month::June, 13),
    (2006, Month::June, 2),
    (2007, Month::May, 23),
    (2008, Month::June, 9),
    (2009, Month::May, 29),
    (2010, Month::May, 19),
    (2011, Month::June, 8),
    (2012, Month::May, 27),
    (2013, Month::May, 15),
    (2014, Month::June, 4),
    (2015, Month::May, 24),
    (2016, Month::June, 12),
    (2017, Month::May, 31),
    (2018, Month::May, 20),
    (2019, Month::June, 9),
    (2020, Month::May, 29),
    (2021, Month::May, 17),
    (2022, Month::June, 5),
    (2023, Month::May, 26),
    (2024, Month::June, 12),
    (2025, Month::June, 2),
    (2026, Month::May, 22),
    (2027, Month::June, 11),
    (2028, Month::May, 31),
    (2029, Month::May, 20),
    (2030, Month::June, 7),
    (2031, Month::May, 28),
    (2032, Month::May, 16),
    (2033, Month::June, 3),
    (2034, Month::May, 24),
    (2035, Month::June, 13),
    (2036, Month::June, 1),
    (2037, Month::May, 20),
    (2038, Month::June, 9),
    (2039, Month::May, 29),
    (2040, Month::May, 18),
    (2041, Month::June, 5),
    (2042, Month::May, 25),
    (2043, Month::June, 14),
    (2044, Month::June, 1),
    (2045, Month::May, 22),
    (2046, Month::June, 10),
    (2047, Month::May, 31),
    (2048, Month::May, 18),
    (2049, Month::June, 6),
    (2050, Month::May, 27),
];

const FAST_DAY_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::August, 10),
    (2001, Month::July, 29),
    (2002, Month::July, 18),
    (2003, Month::August, 7),
    (2004, Month::July, 27),
    (2005, Month::August, 14),
    (2006, Month::August, 3),
    (2007, Month::July, 24),
    (2008, Month::August, 10),
    (2009, Month::July, 30),
    (2010, Month::July, 20),
    (2011, Month::August, 9),
    (2012, Month::July, 29),
    (2013, Month::July, 16),
    (2014, Month::August, 5),
    (2015, Month::July, 26),
    (2016, Month::August, 14),
    (2017, Month::August, 1),
    (2018, Month::July, 22),
    (2019, Month::August, 11),
    (2020, Month::July, 30),
    (2021, Month::July, 18),
    (2022, Month::August, 7),
    (2023, Month::July, 27),
    (2024, Month::August, 13),
    (2025, Month::August, 3),
    (2026, Month::July, 23),
    (2027, Month::August, 12),
    (2028, Month::August, 1),
    (2029, Month::July, 22),
    (2030, Month::August, 8),
    (2031, Month::July, 29),
    (2032, Month::July, 18),
    (2033, Month::August, 4),
    (2034, Month::July, 25),
    (2035, Month::August, 14),
    (2036, Month::August, 3),
    (2037, Month::July, 21),
    (2038, Month::August, 10),
    (2039, Month::July, 31),
    (2040, Month::July, 19),
    (2041, Month::August, 6),
    (2042, Month::July, 27),
    (2043, Month::August, 16),
    (2044, Month::August, 2),
    (2045, Month::July, 23),
    (2046, Month::August, 12),
    (2047, Month::August, 1),
    (2048, Month::July, 19),
    (2049, Month::August, 8),
    (2050, Month::July, 28),
];

const NEW_YEARS_DAY_DATES: &[(Year, Month, Day)] = &[
    (2000, Month::September, 30),
    (2001, Month::September, 17),
    (2002, Month::September, 7),
    (2003, Month::September, 27),
    (2004, Month::September, 16),
    (2005, Month::October, 4),
    (2006, Month::September, 23),
    (2007, Month::September, 13),
    (2008, Month::September, 30),
    (2009, Month::September, 19),
    (2010, Month::September, 9),
    (2011, Month::September, 29),
    (2012, Month::September, 17),
    (2013, Month::September, 5),
    (2014, Month::September, 25),
    (2015, Month::September, 14),
    (2016, Month::October, 3),
    (2017, Month::September, 21),
    (2018, Month::September, 10),
    (2019, Month::September, 30),
    (2020, Month::September, 19),
    (2021, Month::September, 7),
    (2022, Month::September, 26),
    (2023, Month::September, 16),
    (2024, Month::October, 3),
    (2025, Month::September, 23),
    (2026, Month::September, 12),
    (2027, Month::October, 2),
    (2028, Month::September, 21),
    (2029, Month::September, 10),
    (2030, Month::September, 28),
    (2031, Month::September, 18),
    (2032, Month::September, 6),
    (2033, Month::September, 24),
    (2034, Month::September, 14),
    (2035, Month::October, 4),
    (2036, Month::September, 22),
    (2037, Month::September, 10),
    (2038, Month::September, 30),
    (2039, Month::September, 19),
    (2040, Month::September, 8),
    (2041, Month::September, 26),
    (2042, Month::September, 15),
    (2043, Month::October, 5),
    (2044, Month::September, 22),
    (2045, Month::September, 12),
    (2046, Month::October, 1),
    (2047, Month::September, 21),
    (2048, Month::September, 8),
    (2049, Month::September, 27),
    (2050, Month::September, 17),
];

fn in_table(table: &[(Year, Month, Day)], d: Date) -> bool {
    table
        .binary_search(&(d.year(), d.month(), d.day_of_month()))
        .is_ok()
}

fn shift_matches(d: Date, days: SerialNumber, pred: fn(Date) -> bool) -> bool {
    d.checked_add_days(days).is_ok_and(pred)
}

fn is_purim(d: Date) -> bool {
    in_table(PURIM_DATES, d)
}

fn is_passover_1st(d: Date) -> bool {
    in_table(PASSOVER_1ST_DATES, d)
}

fn is_independence_day(d: Date) -> bool {
    in_table(INDEPENDENCE_DAY_DATES, d)
}

fn is_memorial_day(d: Date) -> bool {
    shift_matches(d, 1, is_independence_day)
}

fn is_shavuot(d: Date) -> bool {
    in_table(SHAVUOT_DATES, d)
}

fn is_fast_day(d: Date) -> bool {
    in_table(FAST_DAY_DATES, d)
}

fn is_new_years_day(d: Date) -> bool {
    in_table(NEW_YEARS_DAY_DATES, d)
}

fn is_yom_kippur(d: Date) -> bool {
    shift_matches(d, -9, is_new_years_day)
}

fn is_sukkot(d: Date) -> bool {
    shift_matches(d, -5, is_yom_kippur)
}

fn is_simchat_torah(d: Date) -> bool {
    shift_matches(d, -7, is_sukkot)
}

fn is_tel_aviv_business_day(date: Date) -> bool {
    let w = date.weekday();
    let y = date.year();
    let m = date.month();
    let d = date.day_of_month();

    // TASE switched from Fri/Sat weekends to Sat/Sun on January 5th, 2026.
    let weekend = if (y, m, d) >= (2026, Month::January, 5) {
        matches!(w, Weekday::Saturday | Weekday::Sunday)
    } else {
        matches!(w, Weekday::Friday | Weekday::Saturday)
    };

    !(weekend
        || is_purim(date)
        || (y <= 2020 && shift_matches(date, 1, is_passover_1st)) // Eve of Passover, until 2020
        || is_passover_1st(date)
        || shift_matches(date, -5, is_passover_1st) // Eve of Passover VII
        || shift_matches(date, -6, is_passover_1st) // Passover VII
        || is_memorial_day(date)
        || is_independence_day(date)
        || (y <= 2020 && shift_matches(date, 1, is_shavuot)) // Eve of Shavuot, until 2020
        || is_shavuot(date)
        || is_fast_day(date)
        || (y <= 2019 && shift_matches(date, 1, is_new_years_day)) // Eve of new year, until 2019
        || is_new_years_day(date)
        || shift_matches(date, -1, is_new_years_day) // 2nd day of new year
        || shift_matches(date, 1, is_yom_kippur) // Eve of Yom Kippur
        || is_yom_kippur(date)
        || shift_matches(date, 1, is_sukkot) // Eve of Sukkot
        || is_sukkot(date)
        || shift_matches(date, 1, is_simchat_torah) // Eve of Simchat Torah
        || is_simchat_torah(date))
}

fn is_telbor_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    !(is_western_weekend(w)
        // New Year's Day
        || (d == 1 && m == Month::January)
        // General Elections
        || (((d == 9 && m == Month::April) || (d == 17 && m == Month::September)) && y == 2019)
        || (d == 2 && m == Month::March && y == 2020)
        // Holiday abroad
        || (((d == 22 && m == Month::April) || (d == 27 && m == Month::May)) && y == 2019)
        || ((((d == 10 || d == 13) && m == Month::April)
            || ((d == 8 || d == 25) && m == Month::May))
            && y == 2020)
        // Purim and Shushan Purim
        || is_purim(date)
        || shift_matches(date, -1, is_purim)
        // Passover Eve, I and VII
        || shift_matches(date, 1, is_passover_1st)
        || is_passover_1st(date)
        || shift_matches(date, -6, is_passover_1st)
        // Israel Independence Day
        || is_independence_day(date)
        // Feast of Shavuot (Pentecost)
        || is_shavuot(date)
        // Fast of Ninth of Av
        || is_fast_day(date)
        // Jewish New Year (Rosh Hashanah) I and II
        || is_new_years_day(date)
        || shift_matches(date, -1, is_new_years_day)
        // Day of Atonement (Yom Kippur)
        || is_yom_kippur(date)
        // First Day of Sukkot (Tabernacles)
        || is_sukkot(date)
        // Rejoicing of the Law Festival (Simchat Torah)
        || is_simchat_torah(date)
        // Last Monday of May (Spring Bank Holiday)
        || (d >= 25 && w == Weekday::Monday && m == Month::May && y != 2002 && y != 2012)
        // Christmas
        || (d == 25 && m == Month::December)
        // Day of Goodwill (Boxing Day)
        || (d == 26 && m == Month::December && y >= 2000 && y != 2020))
}

fn is_shir_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();

    !(is_western_weekend(w)
        || is_purim(date)
        || shift_matches(date, -1, is_purim) // Purim (Jerusalem)
        || shift_matches(date, 1, is_passover_1st) // Eve of Passover
        || is_passover_1st(date)
        || shift_matches(date, -6, is_passover_1st) // Last day of Passover
        || is_independence_day(date)
        || is_shavuot(date)
        || is_fast_day(date)
        || shift_matches(date, 1, is_new_years_day) // Eve of new year
        || is_new_years_day(date)
        || shift_matches(date, -1, is_new_years_day) // 2nd day of new year
        || shift_matches(date, 1, is_yom_kippur) // Eve of Yom Kippur
        || is_yom_kippur(date)
        || is_sukkot(date)
        || is_simchat_torah(date)
        // One-off closings (Municipal elections)
        || (d == 27 && m == Month::February && y == 2024)
        // Holidays abroad
        || (d == 1 && m == Month::January) // Western New Year's day
        || (dd == western_easter_monday(y).unwrap_or(-100) - 3) // Good Friday
        || (d >= 25 && w == Weekday::Monday && m == Month::May && y != 2022) // Spring Bank Holiday
        || (d == 3 && m == Month::June && y == 2022)
        || (d == 25 && m == Month::December) // Christmas
        || (d == 26 && m == Month::December) // Boxing day
        // Other days when fixings were not published
        || (d == 1 && m == Month::November && y == 2022)
        || (d == 2 && m == Month::January && y == 2023)
        || (d == 10 && m == Month::April && y == 2023))
}

impl CalendarImpl for Israel {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            IsraelMarket::Settlement | IsraelMarket::TASE => "Tel Aviv stock exchange",
            IsraelMarket::Telbor => "Telbor fixing calendar",
            IsraelMarket::SHIR => "SHIR fixing calendar",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.market {
            IsraelMarket::Settlement | IsraelMarket::TASE => is_tel_aviv_business_day(date),
            IsraelMarket::Telbor => is_telbor_business_day(date),
            IsraelMarket::SHIR => is_shir_business_day(date),
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Israel> for Calendar {
    fn from(c: Israel) -> Self {
        Self::from_custom(c)
    }
}
