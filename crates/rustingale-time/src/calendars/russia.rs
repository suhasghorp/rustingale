//! Russian calendars matching `ql/time/calendars/russia.hpp` and `russia.cpp`.

use crate::calendar::{Calendar, CalendarImpl, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Market variants for the [`Russia`] calendar (`QuantLib::Russia::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RussiaMarket {
    /// Generic Russian settlement calendar (default).
    #[default]
    Settlement,
    /// Moscow Exchange calendar.
    MOEX,
}

/// Russian calendar (`QuantLib::Russia`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Russia {
    market: RussiaMarket,
}

impl Russia {
    /// Creates a `Russia` calendar for the specified `market`.
    pub const fn new(market: RussiaMarket) -> Self {
        Self { market }
    }

    /// Returns the market variant of this calendar.
    pub const fn market(self) -> RussiaMarket {
        self.market
    }
}

const fn is_extra_holiday_settlement(d: Day, month: Month, year: Year) -> bool {
    match year {
        2017 => matches!(
            (month, d),
            (Month::February, 24) | (Month::May, 8) | (Month::November, 6)
        ),
        2018 => matches!(
            (month, d),
            (Month::March, 9)
                | (Month::April, 30)
                | (Month::May, 2)
                | (Month::June, 11)
                | (Month::December, 31)
        ),
        2019 => matches!(month, Month::May) && matches!(d, 2 | 3 | 10),
        2020 => matches!(
            (month, d),
            (Month::March, 30 | 31) | (Month::April, 1..=3) | (Month::May, 4 | 5)
        ),
        _ => false,
    }
}

const fn is_working_weekend(d: Day, month: Month, year: Year) -> bool {
    match year {
        2012 => matches!(
            (month, d),
            (Month::March, 11) | (Month::April, 28) | (Month::May, 5 | 12) | (Month::June, 9)
        ),
        2016 => matches!(month, Month::February) && d == 20,
        2018 => matches!(
            (month, d),
            (Month::April, 28) | (Month::June, 9) | (Month::December, 29)
        ),
        _ => false,
    }
}

const fn is_extra_holiday_exchange(d: Day, month: Month, year: Year) -> bool {
    match year {
        2012 => matches!(
            (month, d),
            (Month::January, 2) | (Month::March, 9) | (Month::April, 30) | (Month::June, 11)
        ),
        2013 => matches!(month, Month::January) && matches!(d, 1..=4 | 7),
        2014 => matches!(month, Month::January) && matches!(d, 1..=3 | 7),
        2015 => matches!(month, Month::January) && matches!(d, 1 | 2 | 7),
        2016 => matches!(
            (month, d),
            (Month::January, 1 | 7 | 8)
                | (Month::May, 2 | 3)
                | (Month::June, 13)
                | (Month::December, 30)
        ),
        2017 => matches!((month, d), (Month::January, 2) | (Month::May, 8)),
        2018 => matches!(
            (month, d),
            (Month::January, 1 | 2 | 8) | (Month::December, 31)
        ),
        2019 => matches!(
            (month, d),
            (Month::January, 1 | 2 | 7) | (Month::December, 31)
        ),
        2020 => matches!(
            (month, d),
            (Month::January, 1 | 2 | 7) | (Month::February | Month::June, 24) | (Month::July, 1)
        ),
        _ => false,
    }
}

fn is_settlement_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    if is_western_weekend(w)
        // New Year's holidays
        || (y <= 2005 && d <= 2 && m == Month::January)
        || (y >= 2005 && d <= 5 && m == Month::January)
        // In 2012, the 6th was also a holiday
        || (y == 2012 && d == 6 && m == Month::January)
        // Christmas (possibly moved to Monday)
        || ((d == 7 || (matches!(d, 8 | 9) && w == Weekday::Monday)) && m == Month::January)
        // Defender of the Fatherland Day (possibly moved to Monday)
        || ((d == 23 || (matches!(d, 24 | 25) && w == Weekday::Monday)) && m == Month::February)
        // International Women's Day (possibly moved to Monday)
        || ((d == 8 || (matches!(d, 9 | 10) && w == Weekday::Monday)) && m == Month::March)
        // Labour Day (possibly moved to Monday)
        || ((d == 1 || (matches!(d, 2 | 3) && w == Weekday::Monday)) && m == Month::May)
        // Victory Day (possibly moved to Monday)
        || ((d == 9 || (matches!(d, 10 | 11) && w == Weekday::Monday)) && m == Month::May)
        // Russia Day (possibly moved to Monday)
        || ((d == 12 || (matches!(d, 13 | 14) && w == Weekday::Monday)) && m == Month::June)
        // Unity Day (possibly moved to Monday)
        || ((d == 4 || (matches!(d, 5 | 6) && w == Weekday::Monday)) && m == Month::November)
    {
        return false;
    }

    !is_extra_holiday_settlement(d, m, y)
}

fn is_moex_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, _) = date.ymd_doy();

    // The exchange was formally established in 2011; fall back to settlement rules
    // before 2012 rather than panicking on historical dates.
    if y < 2012 {
        return is_settlement_business_day(date);
    }

    if is_working_weekend(d, m, y) {
        return true;
    }

    if is_western_weekend(w)
        // Defender of the Fatherland Day
        || (d == 23 && m == Month::February)
        // International Women's Day (possibly moved to Monday)
        || ((d == 8 || (matches!(d, 9 | 10) && w == Weekday::Monday)) && m == Month::March)
        // Labour Day
        || (d == 1 && m == Month::May)
        // Victory Day (possibly moved to Monday)
        || ((d == 9 || (matches!(d, 10 | 11) && w == Weekday::Monday)) && m == Month::May)
        // Russia Day
        || (d == 12 && m == Month::June)
        // Unity Day (possibly moved to Monday)
        || ((d == 4 || (matches!(d, 5 | 6) && w == Weekday::Monday)) && m == Month::November)
        // New Year's Eve
        || (d == 31 && m == Month::December)
    {
        return false;
    }

    !is_extra_holiday_exchange(d, m, y)
}

impl CalendarImpl for Russia {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            RussiaMarket::Settlement => "Russian settlement",
            RussiaMarket::MOEX => "Moscow exchange",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.market {
            RussiaMarket::Settlement => is_settlement_business_day(date),
            RussiaMarket::MOEX => is_moex_business_day(date),
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Russia> for Calendar {
    fn from(c: Russia) -> Self {
        Self::from_custom(c)
    }
}
