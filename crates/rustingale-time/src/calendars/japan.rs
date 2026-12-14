//! Japanese calendar matching `ql/time/calendars/japan.hpp` and `japan.cpp`.

use crate::calendar::{Calendar, CalendarImpl, CalendarRepr, is_western_weekend};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Japanese calendar (`QuantLib::Japan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Japan;

impl Japan {
    /// Creates a new `Japan` calendar.
    pub const fn new() -> Self {
        Self
    }
}

/// Chronologically sorted one-off Japanese public holidays from QuantLib v1.44.
const ONE_OFF_HOLIDAYS: &[(Year, Month, Day)] = &[
    (1959, Month::April, 10),    // Marriage of Prince Akihito
    (1989, Month::February, 24), // Rites of Imperial Funeral
    (1990, Month::November, 12), // Enthronement Ceremony (Emperor Akihito)
    (1993, Month::June, 9),      // Marriage of Prince Naruhito
    (2019, Month::April, 30),    // Special holiday based on Japanese public holidays law
    (2019, Month::May, 1),       // Enthronement Day (Emperor Naruhito)
    (2019, Month::May, 2),       // Special holiday based on Japanese public holidays law
    (2019, Month::October, 22),  // Enthronement Ceremony (Emperor Naruhito)
];

/// Returns `(vernal_equinox_day_in_march, autumnal_equinox_day_in_september)` matching
/// `Japan::Impl::isBusinessDay`.
fn equinox_days(y: Year) -> (Day, Day) {
    const EXACT_VERNAL_EQUINOX_TIME: f64 = 20.69115;
    const EXACT_AUTUMNAL_EQUINOX_TIME: f64 = 23.09;
    const DIFF_PER_YEAR: f64 = 0.242194;

    let dy = y - 2000;
    let moving_amount = f64::from(dy) * DIFF_PER_YEAR;
    let number_of_leap_years = dy / 4 + dy / 100 - dy / 400;
    let ve = (EXACT_VERNAL_EQUINOX_TIME + moving_amount - f64::from(number_of_leap_years)) as Day;
    let ae = (EXACT_AUTUMNAL_EQUINOX_TIME + moving_amount - f64::from(number_of_leap_years)) as Day;
    (ve, ae)
}

impl CalendarImpl for Japan {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Japan")
    }

    fn is_business_day(&self, date: Date) -> bool {
        let w = date.weekday();
        let (y, m, d) = date.ymd();
        let (ve, ae) = equinox_days(y);

        if self.is_weekend(w)
            // New Year's Day and Bank Holidays (Jan 1-3)
            || ((1..=3).contains(&d) && m == Month::January)
            // Coming of Age Day (2nd Monday in January; Jan 15 until 2000)
            || (w == Weekday::Monday && (8..=14).contains(&d) && m == Month::January && y >= 2000)
            || ((d == 15 || (d == 16 && w == Weekday::Monday)) && m == Month::January && y < 2000)
            // National Foundation Day
            || ((d == 11 || (d == 12 && w == Weekday::Monday)) && m == Month::February)
            // Emperor's Birthday (Emperor Naruhito)
            || ((d == 23 || (d == 24 && w == Weekday::Monday)) && m == Month::February && y >= 2020)
            // Emperor's Birthday (Emperor Akihito)
            || ((d == 23 || (d == 24 && w == Weekday::Monday))
                && m == Month::December
                && (1989..2019).contains(&y))
            // Vernal Equinox
            || ((d == ve || (d == ve + 1 && w == Weekday::Monday)) && m == Month::March)
            // Greenery Day
            || ((d == 29 || (d == 30 && w == Weekday::Monday)) && m == Month::April)
            // Constitution Memorial Day, Holiday for a Nation, Children's Day
            || ((3..=5).contains(&d) && m == Month::May)
            // Substitute holiday if any of May 3-5 falls on Saturday or Sunday
            || (d == 6
                && m == Month::May
                && matches!(w, Weekday::Monday | Weekday::Tuesday | Weekday::Wednesday))
            // Marine Day (3rd Monday in July; Jul 20 in 1996-2002; shifted in 2020/2021 for Olympics)
            || (w == Weekday::Monday
                && (15..=21).contains(&d)
                && m == Month::July
                && ((2003..2020).contains(&y) || y >= 2022))
            || ((d == 20 || (d == 21 && w == Weekday::Monday))
                && m == Month::July
                && (1996..2003).contains(&y))
            || (d == 23 && m == Month::July && y == 2020)
            || (d == 22 && m == Month::July && y == 2021)
            // Mountain Day (since 2016; shifted in 2020/2021 for Olympics)
            || ((d == 11 || (d == 12 && w == Weekday::Monday))
                && m == Month::August
                && ((2016..2020).contains(&y) || y >= 2022))
            || (d == 10 && m == Month::August && y == 2020)
            || (d == 9 && m == Month::August && y == 2021)
            // Respect for the Aged Day (3rd Monday in September; Sep 15 until 2003)
            || (w == Weekday::Monday
                && (15..=21).contains(&d)
                && m == Month::September
                && y >= 2003)
            || ((d == 15 || (d == 16 && w == Weekday::Monday))
                && m == Month::September
                && y < 2003)
            // Single day between Respect for the Aged Day and Autumnal Equinox
            || (w == Weekday::Tuesday
                && d + 1 == ae
                && (16..=22).contains(&d)
                && m == Month::September
                && y >= 2003)
            // Autumnal Equinox
            || ((d == ae || (d == ae + 1 && w == Weekday::Monday)) && m == Month::September)
            // Health and Sports Day (2nd Monday in October; Oct 10 until 2000; shifted in 2020/2021)
            || (w == Weekday::Monday
                && (8..=14).contains(&d)
                && m == Month::October
                && ((2000..2020).contains(&y) || y >= 2022))
            || ((d == 10 || (d == 11 && w == Weekday::Monday)) && m == Month::October && y < 2000)
            || (d == 24 && m == Month::July && y == 2020)
            || (d == 23 && m == Month::July && y == 2021)
            // National Culture Day
            || ((d == 3 || (d == 4 && w == Weekday::Monday)) && m == Month::November)
            // Labor Thanksgiving Day
            || ((d == 23 || (d == 24 && w == Weekday::Monday)) && m == Month::November)
            // Bank Holiday
            || (d == 31 && m == Month::December)
        {
            return false;
        }

        ONE_OFF_HOLIDAYS.binary_search(&(y, m, d)).is_err()
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<Japan> for Calendar {
    fn from(c: Japan) -> Self {
        Self::from_repr(CalendarRepr::Japan(c))
    }
}
