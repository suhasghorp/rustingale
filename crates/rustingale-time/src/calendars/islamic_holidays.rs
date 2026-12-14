//! Shared Islamic holiday lookup tables matching `ql/time/calendars/islamicholidays.hpp`.

use crate::date::{Date, Day, Month, Year};

/// Returns `true` if `date` is Eid al-Fitr under QuantLib's `MoonSightingMethod`.
pub fn is_eid_al_fitr(date: Date) -> bool {
    const DATES: &[(Day, Month, Year)] = &[
        (20, Month::March, 2026),
        (10, Month::March, 2027),
        (27, Month::February, 2028),
        (15, Month::February, 2029),
        (5, Month::February, 2030),
        (25, Month::January, 2031),
        (14, Month::January, 2032),
        (2, Month::January, 2033),
        (23, Month::December, 2033),
        (12, Month::December, 2034),
        (1, Month::December, 2035),
        (19, Month::November, 2036),
        (8, Month::November, 2037),
        (29, Month::October, 2038),
        (19, Month::October, 2039),
        (7, Month::October, 2040),
    ];
    let (d, m, y) = (date.day_of_month(), date.month(), date.year());
    DATES.contains(&(d, m, y))
}

/// Returns `true` if `date` is Eid al-Adha under QuantLib's `MoonSightingMethod`.
pub fn is_eid_al_adha(date: Date) -> bool {
    const DATES: &[(Day, Month, Year)] = &[
        (27, Month::May, 2026),
        (17, Month::May, 2027),
        (5, Month::May, 2028),
        (24, Month::April, 2029),
        (13, Month::April, 2030),
        (3, Month::April, 2031),
        (22, Month::March, 2032),
        (11, Month::March, 2033),
        (28, Month::February, 2034),
        (18, Month::February, 2035),
        (7, Month::February, 2036),
        (27, Month::January, 2037),
        (16, Month::January, 2038),
        (5, Month::January, 2039),
        (26, Month::December, 2039),
        (15, Month::December, 2040),
    ];
    let (d, m, y) = (date.day_of_month(), date.month(), date.year());
    DATES.contains(&(d, m, y))
}
