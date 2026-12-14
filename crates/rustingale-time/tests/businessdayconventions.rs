//! Port of `test-suite/businessdayconventions.cpp` (QuantLib v1.44).

#![allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]

use rustingale_time::calendars::SouthAfrica;
use rustingale_time::{BusinessDayConvention, Calendar, Date, Month, Period, TimeUnit};

#[test]
fn test_conventions() {
    let sa: Calendar = SouthAfrica::new().into();
    let d = |day, month, year| Date::new(day, month, year).unwrap();

    let cases: Vec<(BusinessDayConvention, Date, Period, bool, Date)> = vec![
        // Following
        (
            BusinessDayConvention::Following,
            d(3, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(3, Month::March, 2015),
        ),
        (
            BusinessDayConvention::Following,
            d(3, Month::February, 2015),
            Period::new(4, TimeUnit::Days),
            false,
            d(9, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Following,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(27, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Following,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(2, Month::March, 2015),
        ),
        // ModifiedFollowing
        (
            BusinessDayConvention::ModifiedFollowing,
            d(3, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(3, Month::March, 2015),
        ),
        (
            BusinessDayConvention::ModifiedFollowing,
            d(3, Month::February, 2015),
            Period::new(4, TimeUnit::Days),
            false,
            d(9, Month::February, 2015),
        ),
        (
            BusinessDayConvention::ModifiedFollowing,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(27, Month::February, 2015),
        ),
        (
            BusinessDayConvention::ModifiedFollowing,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(27, Month::February, 2015),
        ),
        (
            BusinessDayConvention::ModifiedFollowing,
            d(25, Month::March, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(28, Month::April, 2015),
        ),
        (
            BusinessDayConvention::ModifiedFollowing,
            d(7, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(9, Month::March, 2015),
        ),
        // Preceding
        (
            BusinessDayConvention::Preceding,
            d(3, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            false,
            d(3, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Preceding,
            d(3, Month::February, 2015),
            Period::new(-2, TimeUnit::Days),
            false,
            d(30, Month::January, 2015),
        ),
        (
            BusinessDayConvention::Preceding,
            d(1, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            true,
            d(30, Month::January, 2015),
        ),
        (
            BusinessDayConvention::Preceding,
            d(1, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            false,
            d(30, Month::January, 2015),
        ),
        // ModifiedPreceding
        (
            BusinessDayConvention::ModifiedPreceding,
            d(3, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            false,
            d(3, Month::February, 2015),
        ),
        (
            BusinessDayConvention::ModifiedPreceding,
            d(3, Month::February, 2015),
            Period::new(-2, TimeUnit::Days),
            false,
            d(30, Month::January, 2015),
        ),
        (
            BusinessDayConvention::ModifiedPreceding,
            d(1, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            true,
            d(2, Month::February, 2015),
        ),
        (
            BusinessDayConvention::ModifiedPreceding,
            d(1, Month::March, 2015),
            Period::new(-1, TimeUnit::Months),
            false,
            d(2, Month::February, 2015),
        ),
        // Unadjusted
        (
            BusinessDayConvention::Unadjusted,
            d(3, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(3, Month::March, 2015),
        ),
        (
            BusinessDayConvention::Unadjusted,
            d(3, Month::February, 2015),
            Period::new(4, TimeUnit::Days),
            false,
            d(9, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Unadjusted,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(28, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Unadjusted,
            d(30, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(28, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Unadjusted,
            d(27, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(27, Month::March, 2015),
        ),
        (
            BusinessDayConvention::Unadjusted,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(28, Month::February, 2015),
        ),
        // HalfMonthModifiedFollowing
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(3, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(3, Month::March, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(3, Month::February, 2015),
            Period::new(4, TimeUnit::Days),
            false,
            d(9, Month::February, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            true,
            d(27, Month::February, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(31, Month::January, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(27, Month::February, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(3, Month::January, 2015),
            Period::new(1, TimeUnit::Weeks),
            false,
            d(12, Month::January, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(21, Month::March, 2015),
            Period::new(1, TimeUnit::Weeks),
            false,
            d(30, Month::March, 2015),
        ),
        (
            BusinessDayConvention::HalfMonthModifiedFollowing,
            d(7, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(9, Month::March, 2015),
        ),
        // Nearest
        (
            BusinessDayConvention::Nearest,
            d(3, Month::February, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(3, Month::March, 2015),
        ),
        (
            BusinessDayConvention::Nearest,
            d(3, Month::February, 2015),
            Period::new(4, TimeUnit::Days),
            false,
            d(9, Month::February, 2015),
        ),
        (
            BusinessDayConvention::Nearest,
            d(16, Month::April, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(15, Month::May, 2015),
        ),
        (
            BusinessDayConvention::Nearest,
            d(17, Month::April, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(18, Month::May, 2015),
        ),
        (
            BusinessDayConvention::Nearest,
            d(4, Month::March, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(2, Month::April, 2015),
        ),
        (
            BusinessDayConvention::Nearest,
            d(2, Month::April, 2015),
            Period::new(1, TimeUnit::Months),
            false,
            d(4, Month::May, 2015),
        ),
    ];

    for (i, (conv, start, period, eom, expected)) in cases.into_iter().enumerate() {
        let actual = sa.advance_period(start, period, conv, eom).unwrap();
        assert_eq!(
            actual, expected,
            "case {i}: start={start}, period={period}, conv={conv}, eom={eom}"
        );
    }
}
