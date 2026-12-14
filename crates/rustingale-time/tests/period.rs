//! Port of `test-suite/period.cpp` (QuantLib v1.44).

use rustingale_core::Real;
use rustingale_time::{Frequency, Period, TimeUnit};
use std::cmp::Ordering;

fn assert_near(expected: Real, actual: Real, tol: Real) {
    assert!(
        (expected - actual).abs() <= tol,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn test_years_months_algebra() {
    let one_year = Period::new(1, TimeUnit::Years);
    let six_months = Period::new(6, TimeUnit::Months);
    let three_months = Period::new(3, TimeUnit::Months);

    assert_eq!(one_year / 4, three_months);
    assert_eq!(one_year / 2, six_months);

    let mut sum = three_months;
    sum += six_months;
    assert_eq!(sum, Period::new(9, TimeUnit::Months));

    sum += one_year;
    assert_eq!(sum, Period::new(21, TimeUnit::Months));

    let twelve_months = Period::new(12, TimeUnit::Months);
    assert_eq!(twelve_months.length(), 12);
    assert_eq!(twelve_months.units(), TimeUnit::Months);

    let mut normalized = Period::new(12, TimeUnit::Months);
    normalized.normalize();
    assert_eq!(normalized.length(), 1);
    assert_eq!(normalized.units(), TimeUnit::Years);
}

#[test]
fn test_weeks_days_algebra() {
    let two_weeks = Period::new(2, TimeUnit::Weeks);
    let one_week = Period::new(1, TimeUnit::Weeks);
    let three_days = Period::new(3, TimeUnit::Days);
    let one_day = Period::new(1, TimeUnit::Days);
    let zero_days = Period::new(0, TimeUnit::Days);

    assert_eq!(two_weeks / 2, one_week);
    assert_eq!(one_week / 7, one_day);

    let mut sum = three_days;
    sum += one_day;
    assert_eq!(sum, Period::new(4, TimeUnit::Days));

    sum += one_week;
    assert_eq!(sum, Period::new(11, TimeUnit::Days));

    assert_eq!(one_week + zero_days, one_week);
    assert_eq!(one_week + 3 * one_day, Period::new(10, TimeUnit::Days));
    assert_eq!(one_week + 7 * one_day, two_weeks);

    let seven_days = Period::new(7, TimeUnit::Days);
    assert_eq!(seven_days.length(), 7);
    assert_eq!(seven_days.units(), TimeUnit::Days);
}

#[test]
fn test_operators() {
    let mut p = Period::new(3, TimeUnit::Days);
    p *= 2;
    assert_eq!(p, Period::new(6, TimeUnit::Days));

    p -= Period::new(2, TimeUnit::Days);
    assert_eq!(p, Period::new(4, TimeUnit::Days));
}

#[test]
fn test_convert_to_years() {
    let tol = 1e-15;
    assert_eq!(Period::new(0, TimeUnit::Years).years().unwrap(), 0.0);
    assert_eq!(Period::new(1, TimeUnit::Years).years().unwrap(), 1.0);
    assert_eq!(Period::new(5, TimeUnit::Years).years().unwrap(), 5.0);

    assert_near(
        1.0 / 12.0,
        Period::new(1, TimeUnit::Months).years().unwrap(),
        tol,
    );
    assert_near(
        8.0 / 12.0,
        Period::new(8, TimeUnit::Months).years().unwrap(),
        tol,
    );
    assert_eq!(Period::new(12, TimeUnit::Months).years().unwrap(), 1.0);
    assert_near(1.5, Period::new(18, TimeUnit::Months).years().unwrap(), tol);
}

#[test]
fn test_convert_to_months() {
    assert_eq!(Period::new(0, TimeUnit::Months).months().unwrap(), 0.0);
    assert_eq!(Period::new(1, TimeUnit::Months).months().unwrap(), 1.0);
    assert_eq!(Period::new(5, TimeUnit::Months).months().unwrap(), 5.0);
    assert_eq!(Period::new(1, TimeUnit::Years).months().unwrap(), 12.0);
    assert_eq!(Period::new(3, TimeUnit::Years).months().unwrap(), 36.0);
}

#[test]
fn test_convert_to_weeks() {
    let tol = 1e-15;
    assert_eq!(Period::new(0, TimeUnit::Weeks).weeks().unwrap(), 0.0);
    assert_eq!(Period::new(1, TimeUnit::Weeks).weeks().unwrap(), 1.0);
    assert_eq!(Period::new(5, TimeUnit::Weeks).weeks().unwrap(), 5.0);

    assert_near(
        1.0 / 7.0,
        Period::new(1, TimeUnit::Days).weeks().unwrap(),
        tol,
    );
    assert_near(
        3.0 / 7.0,
        Period::new(3, TimeUnit::Days).weeks().unwrap(),
        tol,
    );
    assert_near(
        11.0 / 7.0,
        Period::new(11, TimeUnit::Days).weeks().unwrap(),
        tol,
    );
}

#[test]
fn test_normalization() {
    let test_values = [
        0 * TimeUnit::Days,
        0 * TimeUnit::Weeks,
        0 * TimeUnit::Months,
        0 * TimeUnit::Years,
        3 * TimeUnit::Days,
        7 * TimeUnit::Days,
        14 * TimeUnit::Days,
        30 * TimeUnit::Days,
        60 * TimeUnit::Days,
        365 * TimeUnit::Days,
        1 * TimeUnit::Weeks,
        2 * TimeUnit::Weeks,
        4 * TimeUnit::Weeks,
        8 * TimeUnit::Weeks,
        52 * TimeUnit::Weeks,
        1 * TimeUnit::Months,
        2 * TimeUnit::Months,
        6 * TimeUnit::Months,
        12 * TimeUnit::Months,
        18 * TimeUnit::Months,
        24 * TimeUnit::Months,
        1 * TimeUnit::Years,
        2 * TimeUnit::Years,
    ];

    for p1 in test_values {
        let n1 = p1.normalized();
        assert_eq!(n1, p1);

        for p2 in test_values {
            let n2 = p2.normalized();
            let cmp = p1.try_cmp(&p2).ok();

            if cmp == Some(Ordering::Equal) {
                assert_eq!(n1.units(), n2.units());
                assert_eq!(n1.length(), n2.length());
            }

            if n1.units() == n2.units() && n1.length() == n2.length() {
                assert_eq!(p1, p2);
            }
        }
    }
}

#[test]
fn test_negative_period_comparison() {
    let test_values = [
        1 * TimeUnit::Days,
        27 * TimeUnit::Days,
        28 * TimeUnit::Days,
        30 * TimeUnit::Days,
        31 * TimeUnit::Days,
        32 * TimeUnit::Days,
        365 * TimeUnit::Days,
        366 * TimeUnit::Days,
        367 * TimeUnit::Days,
        1 * TimeUnit::Weeks,
        4 * TimeUnit::Weeks,
        5 * TimeUnit::Weeks,
        52 * TimeUnit::Weeks,
        53 * TimeUnit::Weeks,
        1 * TimeUnit::Months,
        2 * TimeUnit::Months,
        12 * TimeUnit::Months,
        1 * TimeUnit::Years,
        2 * TimeUnit::Years,
    ];

    for p1 in test_values {
        for p2 in test_values {
            let positive = p1.try_cmp(&p2).ok().map(|o| o == Ordering::Less);
            let negative = (-p2).try_cmp(&(-p1)).ok().map(|o| o == Ordering::Less);
            assert_eq!(positive, negative, "mismatch comparing {p1} vs {p2}");
        }
    }
}

#[test]
fn test_frequency_computation() {
    let freqs = [
        Frequency::NoFrequency,
        Frequency::Once,
        Frequency::Annual,
        Frequency::Semiannual,
        Frequency::EveryFourthMonth,
        Frequency::Quarterly,
        Frequency::Bimonthly,
        Frequency::Monthly,
        Frequency::EveryFourthWeek,
        Frequency::Biweekly,
        Frequency::Weekly,
        Frequency::Daily,
    ];
    for f in freqs {
        assert_eq!(Period::from_frequency(f).unwrap().frequency().unwrap(), f);
    }
    assert!(Period::from_frequency(Frequency::OtherFrequency).is_err());

    assert_eq!(
        Period::new(1, TimeUnit::Years).frequency().unwrap(),
        Frequency::Annual
    );
    assert_eq!(
        Period::new(6, TimeUnit::Months).frequency().unwrap(),
        Frequency::Semiannual
    );
    assert_eq!(
        Period::new(4, TimeUnit::Months).frequency().unwrap(),
        Frequency::EveryFourthMonth
    );
    assert_eq!(
        Period::new(3, TimeUnit::Months).frequency().unwrap(),
        Frequency::Quarterly
    );
    assert_eq!(
        Period::new(2, TimeUnit::Months).frequency().unwrap(),
        Frequency::Bimonthly
    );
    assert_eq!(
        Period::new(1, TimeUnit::Months).frequency().unwrap(),
        Frequency::Monthly
    );
    assert_eq!(
        Period::new(4, TimeUnit::Weeks).frequency().unwrap(),
        Frequency::EveryFourthWeek
    );
    assert_eq!(
        Period::new(2, TimeUnit::Weeks).frequency().unwrap(),
        Frequency::Biweekly
    );
    assert_eq!(
        Period::new(1, TimeUnit::Weeks).frequency().unwrap(),
        Frequency::Weekly
    );
    assert_eq!(
        Period::new(1, TimeUnit::Days).frequency().unwrap(),
        Frequency::Daily
    );
}
