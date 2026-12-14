//! Port of `test-suite/daycounters.cpp` (QuantLib v1.44).
//!
//! Ports all 22 `BOOST_AUTO_TEST_CASE` functions from `daycounters.cpp`:
//! - 20 standard test cases (100% exact input tables, schedules, expected day counts,
//!   expected year fractions, and tolerances)
//! - 2 `#ifdef QL_HIGH_RESOLUTION_DATE` test cases (`testIntraday` and
//!   `testYearFractionToDateForLinearDayCounter`), adapted for `rustingale-time`'s whole-day `Date`
//!   resolution (matching default QuantLib builds where `QL_HIGH_RESOLUTION_DATE` is undefined).

#![allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]

use rustingale_core::{Integer, QL_EPSILON, Time, close_enough};
use rustingale_time::calendars::{
    Brazil, Canada, China, ChinaMarket, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual360, Actual364, Actual365Fixed, Actual365FixedConvention, Actual366, Actual36525,
    ActualActual, ActualActualConvention, Business252, OneDayCounter, SimpleDayCounter, Thirty360,
    Thirty360Convention, Thirty365, round_to_day_start, year_fraction_to_date,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, DayCounterImpl,
    Frequency, MakeSchedule, Month, Period, Schedule, SerialNumber, TimeUnit,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn d(day: Integer, month: Month, year: Integer) -> Date {
    Date::new(day, month, year).expect("valid test date")
}

struct SingleCase {
    convention: ActualActualConvention,
    start: Date,
    end: Date,
    ref_start: Option<Date>,
    ref_end: Option<Date>,
    result: Time,
}

impl SingleCase {
    fn new(convention: ActualActualConvention, start: Date, end: Date, result: Time) -> Self {
        Self {
            convention,
            start,
            end,
            ref_start: None,
            ref_end: None,
            result,
        }
    }

    fn with_ref(
        convention: ActualActualConvention,
        start: Date,
        end: Date,
        ref_start: Date,
        ref_end: Date,
        result: Time,
    ) -> Self {
        Self {
            convention,
            start,
            end,
            ref_start: Some(ref_start),
            ref_end: Some(ref_end),
            result,
        }
    }
}

struct Thirty360Case {
    start: Date,
    end: Date,
    expected: SerialNumber,
}

fn isma_year_fraction_with_reference_dates(
    day_counter: &DayCounter,
    start: Date,
    end: Date,
    ref_start: Date,
    ref_end: Date,
) -> Time {
    let reference_day_count = f64::from(day_counter.day_count(ref_start, ref_end));
    // guess how many coupon periods per year:
    let coupons_per_year = (365.0 / reference_day_count).round() as Integer;
    // the above is good enough for annual or semi annual payments.
    f64::from(day_counter.day_count(start, end))
        / (reference_day_count * f64::from(coupons_per_year))
}

fn actual_actual_daycount_computation(schedule: &Schedule, start: Date, end: Date) -> Time {
    let day_counter: DayCounter = ActualActual::isma_with_schedule(schedule).unwrap().into();
    let mut year_fraction = 0.0;

    for i in 1..(schedule.len() - 1) {
        let reference_start = schedule.date(i).unwrap();
        let reference_end = schedule.date(i + 1).unwrap();
        if start < reference_end && end > reference_start {
            year_fraction += isma_year_fraction_with_reference_dates(
                &day_counter,
                if start > reference_start {
                    start
                } else {
                    reference_start
                },
                if end < reference_end {
                    end
                } else {
                    reference_end
                },
                reference_start,
                reference_end,
            );
        }
    }
    year_fraction
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_actual_actual() {
    use ActualActualConvention::{AFB, ISDA, ISMA};
    use Month::{August, February, January, July, June, May, November};

    let test_cases = [
        // first example
        SingleCase::new(ISDA, d(1, November, 2003), d(1, May, 2004), 0.497724380567),
        SingleCase::with_ref(
            ISMA,
            d(1, November, 2003),
            d(1, May, 2004),
            d(1, November, 2003),
            d(1, May, 2004),
            0.500000000000,
        ),
        SingleCase::new(AFB, d(1, November, 2003), d(1, May, 2004), 0.497267759563),
        // short first calculation period (first period)
        SingleCase::new(ISDA, d(1, February, 1999), d(1, July, 1999), 0.410958904110),
        SingleCase::with_ref(
            ISMA,
            d(1, February, 1999),
            d(1, July, 1999),
            d(1, July, 1998),
            d(1, July, 1999),
            0.410958904110,
        ),
        SingleCase::new(AFB, d(1, February, 1999), d(1, July, 1999), 0.410958904110),
        // short first calculation period (second period)
        SingleCase::new(ISDA, d(1, July, 1999), d(1, July, 2000), 1.001377348600),
        SingleCase::with_ref(
            ISMA,
            d(1, July, 1999),
            d(1, July, 2000),
            d(1, July, 1999),
            d(1, July, 2000),
            1.000000000000,
        ),
        SingleCase::new(AFB, d(1, July, 1999), d(1, July, 2000), 1.000000000000),
        // long first calculation period (first period)
        SingleCase::new(ISDA, d(15, August, 2002), d(15, July, 2003), 0.915068493151),
        SingleCase::with_ref(
            ISMA,
            d(15, August, 2002),
            d(15, July, 2003),
            d(15, January, 2003),
            d(15, July, 2003),
            0.915760869565,
        ),
        SingleCase::new(AFB, d(15, August, 2002), d(15, July, 2003), 0.915068493151),
        // long first calculation period (second period)
        // Warning: the ISDA case is in disagreement with mktc1198.pdf
        SingleCase::new(
            ISDA,
            d(15, July, 2003),
            d(15, January, 2004),
            0.504004790778,
        ),
        SingleCase::with_ref(
            ISMA,
            d(15, July, 2003),
            d(15, January, 2004),
            d(15, July, 2003),
            d(15, January, 2004),
            0.500000000000,
        ),
        SingleCase::new(AFB, d(15, July, 2003), d(15, January, 2004), 0.504109589041),
        // short final calculation period (penultimate period)
        SingleCase::new(
            ISDA,
            d(30, July, 1999),
            d(30, January, 2000),
            0.503892506924,
        ),
        SingleCase::with_ref(
            ISMA,
            d(30, July, 1999),
            d(30, January, 2000),
            d(30, July, 1999),
            d(30, January, 2000),
            0.500000000000,
        ),
        SingleCase::new(AFB, d(30, July, 1999), d(30, January, 2000), 0.504109589041),
        // short final calculation period (final period)
        SingleCase::new(
            ISDA,
            d(30, January, 2000),
            d(30, June, 2000),
            0.415300546448,
        ),
        SingleCase::with_ref(
            ISMA,
            d(30, January, 2000),
            d(30, June, 2000),
            d(30, January, 2000),
            d(30, July, 2000),
            0.417582417582,
        ),
        SingleCase::new(AFB, d(30, January, 2000), d(30, June, 2000), 0.41530054644),
    ];

    for tc in &test_cases {
        let day_counter: DayCounter = ActualActual::new(tc.convention).into();
        let calculated =
            day_counter.year_fraction_with_ref(tc.start, tc.end, tc.ref_start, tc.ref_end);
        assert!(
            (calculated - tc.result).abs() <= 1.0e-10,
            "{}:\nperiod: {} to {}\nref: {:?} to {:?}\n  calculated: {:.10}\n  expected:   {:.10}",
            day_counter.name(),
            tc.start,
            tc.end,
            tc.ref_start,
            tc.ref_end,
            calculated,
            tc.result
        );
    }
}

#[test]
fn test_actual_actual_isma() {
    use Month::{April, August, January, July, June, May, November};

    // Case 1: odd short last period (Semiannual, EOM = false)
    let is_end_of_month = false;
    let frequency = Frequency::Semiannual;
    let interest_accrual_date = d(30, January, 1999);
    let maturity_date = d(30, June, 2000);
    let first_coupon_date = d(30, July, 1999);
    let penultimate_coupon_date = d(30, January, 2000);
    let d1 = d(30, January, 2000);
    let d2 = d(30, June, 2000);
    let expected = 152.0 / (182.0 * 2.0);

    let schedule = MakeSchedule::new()
        .from(interest_accrual_date)
        .to(maturity_date)
        .with_frequency(frequency)
        .unwrap()
        .with_first_date(first_coupon_date)
        .with_next_to_last_date(penultimate_coupon_date)
        .end_of_month(is_end_of_month)
        .build()
        .unwrap();

    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();
    let calculated = day_counter.year_fraction(d1, d2);
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "{}: period {d1} to {d2}: calculated={calculated:.10}, expected={expected:.10}",
        day_counter.name()
    );

    // Case 2: odd long last period (Quarterly, EOM = true)
    let is_end_of_month = true;
    let frequency = Frequency::Quarterly;
    let interest_accrual_date = d(31, May, 1999);
    let maturity_date = d(30, April, 2000);
    let first_coupon_date = d(31, August, 1999);
    let penultimate_coupon_date = d(30, November, 1999);
    let d1 = d(30, November, 1999);
    let d2 = d(30, April, 2000);
    let expected = 91.0 / (91.0 * 4.0) + 61.0 / (92.0 * 4.0);

    let schedule = MakeSchedule::new()
        .from(interest_accrual_date)
        .to(maturity_date)
        .with_frequency(frequency)
        .unwrap()
        .with_first_date(first_coupon_date)
        .with_next_to_last_date(penultimate_coupon_date)
        .end_of_month(is_end_of_month)
        .build()
        .unwrap();

    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();
    let calculated = day_counter.year_fraction(d1, d2);
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "{}: period {d1} to {d2}: calculated={calculated:.10}, expected={expected:.10}",
        day_counter.name()
    );

    // Case 3: odd long last period (Quarterly, EOM = false)
    let is_end_of_month = false;
    let frequency = Frequency::Quarterly;
    let interest_accrual_date = d(31, May, 1999);
    let maturity_date = d(30, April, 2000);
    let first_coupon_date = d(31, August, 1999);
    let penultimate_coupon_date = d(30, November, 1999);
    let d1 = d(30, November, 1999);
    let d2 = d(30, April, 2000);
    let expected = 91.0 / (91.0 * 4.0) + 61.0 / (90.0 * 4.0);

    let schedule = MakeSchedule::new()
        .from(interest_accrual_date)
        .to(maturity_date)
        .with_frequency(frequency)
        .unwrap()
        .with_first_date(first_coupon_date)
        .with_next_to_last_date(penultimate_coupon_date)
        .end_of_month(is_end_of_month)
        .build()
        .unwrap();

    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();
    let calculated = day_counter.year_fraction(d1, d2);
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "{}: period {d1} to {d2}: calculated={calculated:.10}, expected={expected:.10}",
        day_counter.name()
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_actual_actual_with_semiannual_schedule() {
    use Month::{August, February, January};

    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    let from_date = d(10, January, 2017);
    let first_coupon = d(31, August, 2017);
    let quasi_coupon = d(28, February, 2017);
    let quasi_coupon2 = d(31, August, 2016);

    let schedule = MakeSchedule::new()
        .from(from_date)
        .with_first_date(first_coupon)
        .to(d(28, February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();

    let mut test_date = schedule.date(1).unwrap();
    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();
    let day_counter_no_schedule: DayCounter = ActualActual::isma().into();

    let reference_period_start = schedule.date(1).unwrap();
    let reference_period_end = schedule.date(2).unwrap();

    assert_eq!(
        day_counter.year_fraction(reference_period_start, reference_period_start),
        0.0
    );
    assert_eq!(
        day_counter_no_schedule.year_fraction(reference_period_start, reference_period_start),
        0.0
    );
    assert_eq!(
        day_counter_no_schedule.year_fraction_with_ref(
            reference_period_start,
            reference_period_start,
            Some(reference_period_start),
            Some(reference_period_start),
        ),
        0.0
    );
    assert_eq!(
        day_counter.year_fraction(reference_period_start, reference_period_end),
        0.5
    );
    assert_eq!(
        day_counter_no_schedule.year_fraction_with_ref(
            reference_period_start,
            reference_period_end,
            Some(reference_period_start),
            Some(reference_period_end),
        ),
        0.5
    );

    while test_date < reference_period_end {
        let difference = day_counter.year_fraction_with_ref(
            test_date,
            reference_period_end,
            Some(reference_period_start),
            Some(reference_period_end),
        ) - day_counter.year_fraction(test_date, reference_period_end);
        assert!(
            difference.abs() <= 1.0e-10,
            "Failed to correctly use the schedule to find the reference period for Act/Act"
        );
        test_date = calendar
            .advance(
                test_date,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }

    // Test long first coupon
    let calculated_year_fraction = day_counter.year_fraction(from_date, first_coupon);
    let expected_year_fraction = 0.5
        + f64::from(day_counter.day_count(from_date, quasi_coupon))
            / (2.0 * f64::from(day_counter.day_count(quasi_coupon2, quasi_coupon)));

    assert!(
        (calculated_year_fraction - expected_year_fraction).abs() < 1.0e-10,
        "Failed to compute the expected year fraction: expected={expected_year_fraction}, calculated={calculated_year_fraction}"
    );

    // Test multiple periods
    let schedule = MakeSchedule::new()
        .from(d(10, January, 2017))
        .with_first_date(d(31, August, 2017))
        .to(d(28, February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();

    let period_start_date = schedule.date(1).unwrap();
    let mut period_end_date = schedule.date(2).unwrap();
    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();

    let stop_date = schedule.date(schedule.len() - 2).unwrap();
    while period_end_date < stop_date {
        let expected =
            actual_actual_daycount_computation(&schedule, period_start_date, period_end_date);
        let calculated = day_counter.year_fraction(period_start_date, period_end_date);
        assert!(
            (expected - calculated).abs() <= 1.0e-8,
            "Failed to compute the correct year fraction given a schedule: {period_start_date} to {period_end_date}: expected={expected}, calculated={calculated}"
        );
        period_end_date = calendar
            .advance(
                period_end_date,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }
}

#[test]
fn test_actual_actual_with_annual_schedule() {
    use Month::{August, February, January};

    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    let schedule = MakeSchedule::new()
        .from(d(10, January, 2017))
        .with_first_date(d(31, August, 2017))
        .to(d(28, February, 2026))
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();

    let reference_period_start = schedule.date(1).unwrap();
    let reference_period_end = schedule.date(2).unwrap();

    let mut test_date = schedule.date(1).unwrap();
    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();

    while test_date < reference_period_end {
        let difference = isma_year_fraction_with_reference_dates(
            &day_counter,
            test_date,
            reference_period_end,
            reference_period_start,
            reference_period_end,
        ) - day_counter.year_fraction(test_date, reference_period_end);
        assert!(
            difference.abs() <= 1.0e-10,
            "Failed to correctly use the schedule to find the reference period for Act/Act: {test_date} to {reference_period_end}, Ref: {reference_period_start} to {reference_period_end}"
        );

        test_date = calendar
            .advance(
                test_date,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_actual_actual_with_schedule() {
    use Month::{August, February, January, July};

    // long first coupon
    let issue_date_expected = d(17, January, 2017);
    let first_coupon_date_expected = d(31, August, 2017);

    let schedule = MakeSchedule::new()
        .from(issue_date_expected)
        .with_first_date(first_coupon_date_expected)
        .to(d(28, February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(Canada::default())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();

    let issue_date = schedule.date(0).unwrap();
    assert_eq!(issue_date, issue_date_expected);
    let first_coupon_date = schedule.date(1).unwrap();
    assert_eq!(first_coupon_date, first_coupon_date_expected);

    // Make the quasi coupon dates
    let tenor = schedule.tenor().unwrap();
    let bdc = schedule.business_day_convention();
    let eom = schedule.end_of_month().unwrap();
    let quasi_coupon_date2 = schedule
        .calendar()
        .advance_period(first_coupon_date, -tenor, bdc, eom)
        .unwrap();
    let quasi_coupon_date1 = schedule
        .calendar()
        .advance_period(quasi_coupon_date2, -tenor, bdc, eom)
        .unwrap();

    let quasi_coupon_date1_expected = d(31, August, 2016);
    let quasi_coupon_date2_expected = d(28, February, 2017);

    assert_eq!(quasi_coupon_date2, quasi_coupon_date2_expected);
    assert_eq!(quasi_coupon_date1, quasi_coupon_date1_expected);

    let day_counter: DayCounter = ActualActual::isma_with_schedule(&schedule).unwrap().into();

    // full coupon
    let t_with_reference = day_counter.year_fraction_with_ref(
        issue_date,
        first_coupon_date,
        Some(quasi_coupon_date2),
        Some(first_coupon_date),
    );
    let t_no_reference = day_counter.year_fraction(issue_date, first_coupon_date);
    let t_total = isma_year_fraction_with_reference_dates(
        &day_counter,
        issue_date,
        quasi_coupon_date2,
        quasi_coupon_date1,
        quasi_coupon_date2,
    ) + 0.5;
    let expected = 0.6160220994;

    assert!(
        (t_total - expected).abs() <= 1.0e-10,
        "t_total={t_total:.10}, expected={expected:.10}"
    );
    assert!(
        (t_with_reference - expected).abs() <= 1.0e-10,
        "t_with_reference={t_with_reference:.10}, expected={expected:.10}"
    );
    assert!(
        (t_no_reference - t_with_reference).abs() <= 1.0e-10,
        "Should produce the same time whether or not references are present"
    );

    // settlement date in the first quasi-period
    let settlement_date = d(29, January, 2017);
    let t_with_reference = isma_year_fraction_with_reference_dates(
        &day_counter,
        issue_date,
        settlement_date,
        quasi_coupon_date1,
        quasi_coupon_date2,
    );
    let t_no_reference = day_counter.year_fraction(issue_date, settlement_date);
    let t_expected_first_qp = 0.03314917127071823; // 12.0 / 362
    assert!(
        (t_with_reference - t_expected_first_qp).abs() <= 1.0e-10,
        "t_with_reference={t_with_reference:.10}, expected={t_expected_first_qp:.10}"
    );
    assert!(
        (t_no_reference - t_with_reference).abs() <= 1.0e-10,
        "Should produce the same time whether or not references are present"
    );
    let t2 = day_counter.year_fraction(settlement_date, first_coupon_date);
    assert!(
        (t_expected_first_qp + t2 - expected).abs() <= 1.0e-10,
        "Sum of quasiperiod2 split is not consistent"
    );

    // settlement date in the second quasi-period
    let settlement_date = d(29, July, 2017);
    let t_no_reference = day_counter.year_fraction(issue_date, settlement_date);
    let t_with_reference = isma_year_fraction_with_reference_dates(
        &day_counter,
        issue_date,
        quasi_coupon_date2,
        quasi_coupon_date1,
        quasi_coupon_date2,
    ) + isma_year_fraction_with_reference_dates(
        &day_counter,
        quasi_coupon_date2,
        settlement_date,
        quasi_coupon_date2,
        first_coupon_date,
    );
    assert!(
        (t_no_reference - t_with_reference).abs() <= 1.0e-10,
        "These two cases should be identical"
    );
    let t2 = day_counter.year_fraction(settlement_date, first_coupon_date);
    assert!(
        (t_total - (t_no_reference + t2)).abs() <= 1.0e-10,
        "t_total={t_total:.10}, expected={:.10}",
        t_no_reference + t2
    );
}

#[test]
fn test_simple() {
    let periods = [
        Period::new(3, TimeUnit::Months),
        Period::new(6, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
    ];
    let expected = [0.25, 0.5, 1.0];

    // 4 years should be enough
    let first = d(1, Month::January, 2002);
    let last = d(31, Month::December, 2005);
    let day_counter: DayCounter = SimpleDayCounter::new().into();

    let mut start = first;
    while start <= last {
        for (p, &exp) in periods.iter().zip(&expected) {
            let end = start + *p;
            let calculated = day_counter.year_fraction(start, end);
            assert!(
                (calculated - exp).abs() <= 1.0e-12,
                "from {start} to {end}: calculated={calculated:.12}, expected={exp:.12}"
            );
        }
        start += 1;
    }
}

#[test]
fn test_one() {
    let periods = [
        Period::new(3, TimeUnit::Months),
        Period::new(6, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
    ];
    let expected = [1.0, 1.0, 1.0];

    // 1 year should be enough
    let first = d(1, Month::January, 2004);
    let last = d(31, Month::December, 2004);
    let day_counter: DayCounter = OneDayCounter::new().into();

    let mut start = first;
    while start <= last {
        for (p, &exp) in periods.iter().zip(&expected) {
            let end = start + *p;
            let calculated = day_counter.year_fraction(start, end);
            assert!(
                (calculated - exp).abs() <= 1.0e-12,
                "from {start} to {end}: calculated={calculated:.12}, expected={exp:.12}"
            );
        }
        start += 1;
    }
}

#[test]
fn test_business252() {
    use Month::{December, February, January, July, June, March, May, September};

    let test_dates = [
        d(1, February, 2002),
        d(4, February, 2002),
        d(16, May, 2003),
        d(17, December, 2003),
        d(17, December, 2004),
        d(19, December, 2005),
        d(2, January, 2006),
        d(13, March, 2006),
        d(15, May, 2006),
        d(17, March, 2006),
        d(15, May, 2006),
        d(26, July, 2006),
        d(28, June, 2007),
        d(16, September, 2009),
        d(26, July, 2016),
    ];

    let expected = [
        0.0039682539683,
        1.2738095238095,
        0.6031746031746,
        0.9960317460317,
        1.0000000000000,
        0.0396825396825,
        0.1904761904762,
        0.1666666666667,
        -0.1507936507937,
        0.1507936507937,
        0.2023809523810,
        0.912698412698,
        2.214285714286,
        6.84126984127,
    ];

    let day_counter1: DayCounter = Business252::new(Brazil::default().into()).into();
    for i in 1..test_dates.len() {
        let calculated = day_counter1.year_fraction(test_dates[i - 1], test_dates[i]);
        assert!(
            (calculated - expected[i - 1]).abs() <= 1.0e-12,
            "from {} to {}: calculated={calculated:.14}, expected={:.14}",
            test_dates[i - 1],
            test_dates[i],
            expected[i - 1]
        );
    }

    let day_counter2: DayCounter = Business252::default().into();
    for i in 1..test_dates.len() {
        let calculated = day_counter2.year_fraction(test_dates[i - 1], test_dates[i]);
        assert!(
            (calculated - expected[i - 1]).abs() <= 1.0e-12,
            "from {} to {}: calculated={calculated:.14}, expected={:.14}",
            test_dates[i - 1],
            test_dates[i],
            expected[i - 1]
        );
    }
}

#[test]
fn test_thirty365() {
    use Month::{April, December, June, March, September};

    let test_cases = [
        (d(17, June, 2011), d(30, December, 2012), 553_i32),
        // month end to month end
        (d(31, March, 2025), d(30, April, 2025), 30),
        // month end to 6 month ends later
        (d(30, September, 2024), d(31, March, 2025), 180),
        // no accrual beyond the 30th
        (d(30, March, 2025), d(31, March, 2025), 0),
    ];

    let day_counter: DayCounter = Thirty365::new().into();
    for (d1, d2, expected_days) in test_cases {
        let days = day_counter.day_count(d1, d2);
        assert_eq!(days, expected_days, "from {d1} to {d2}");

        let t = day_counter.year_fraction(d1, d2);
        let expected_time = f64::from(expected_days) / 365.0;
        assert!(
            (t - expected_time).abs() <= 1.0e-12,
            "from {d1} to {d2}: calculated={t:.12}, expected={expected_time:.12}"
        );
    }
}

#[test]
fn test_thirty360_bond_basis() {
    use Month::{August, February, January, March, November, October, September};

    // See https://www.isda.org/2008/12/22/30-360-day-count-conventions/
    let day_counter: DayCounter = Thirty360::new(Thirty360Convention::BondBasis).into();

    let data = [
        // Example 1: End dates do not involve the last day of February
        Thirty360Case {
            start: d(20, August, 2006),
            end: d(20, February, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2007),
            end: d(20, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2007),
            end: d(20, February, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2008),
            end: d(20, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2008),
            end: d(20, February, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2009),
            end: d(20, August, 2009),
            expected: 180,
        },
        // Example 2: End dates include some end-February dates
        Thirty360Case {
            start: d(31, August, 2006),
            end: d(28, February, 2007),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(31, August, 2007),
            expected: 183,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(29, February, 2008),
            expected: 179,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(31, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2008),
            end: d(28, February, 2009),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2009),
            end: d(31, August, 2009),
            expected: 183,
        },
        // Example 3: Miscellaneous calculations
        Thirty360Case {
            start: d(31, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(30, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(3, March, 2006),
            expected: 5,
        },
        Thirty360Case {
            start: d(14, February, 2006),
            end: d(28, February, 2006),
            expected: 14,
        },
        Thirty360Case {
            start: d(30, September, 2006),
            end: d(31, October, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(31, October, 2006),
            end: d(28, November, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(28, February, 2008),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(28, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, August, 2008),
            expected: 183,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(28, February, 2008),
            expected: 362,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(29, February, 2008),
            expected: 363,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(28, February, 2009),
            expected: 359,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, March, 2008),
            expected: 32,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, March, 2008),
            expected: 33,
        },
    ];

    for x in &data {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }
}

#[test]
fn test_thirty360_eurobond_basis() {
    use Month::{August, February, January, March, November, October, September};

    // See https://www.isda.org/2008/12/22/30-360-day-count-conventions/
    let day_counter: DayCounter = Thirty360::new(Thirty360Convention::EurobondBasis).into();

    let data = [
        // Example 1: End dates do not involve the last day of February
        Thirty360Case {
            start: d(20, August, 2006),
            end: d(20, February, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2007),
            end: d(20, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2007),
            end: d(20, February, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2008),
            end: d(20, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2008),
            end: d(20, February, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2009),
            end: d(20, August, 2009),
            expected: 180,
        },
        // Example 2: End dates include some end-February dates
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(31, August, 2006),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2006),
            end: d(28, February, 2007),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(31, August, 2007),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(29, February, 2008),
            expected: 179,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(31, August, 2008),
            expected: 181,
        },
        Thirty360Case {
            start: d(31, August, 2008),
            end: d(28, February, 2009),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2009),
            end: d(31, August, 2009),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2009),
            end: d(28, February, 2010),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2010),
            end: d(31, August, 2010),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2010),
            end: d(28, February, 2011),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2011),
            end: d(31, August, 2011),
            expected: 182,
        },
        Thirty360Case {
            start: d(31, August, 2011),
            end: d(29, February, 2012),
            expected: 179,
        },
        // Example 3: Miscellaneous calculations
        Thirty360Case {
            start: d(31, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(30, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(3, March, 2006),
            expected: 5,
        },
        Thirty360Case {
            start: d(14, February, 2006),
            end: d(28, February, 2006),
            expected: 14,
        },
        Thirty360Case {
            start: d(30, September, 2006),
            end: d(31, October, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(31, October, 2006),
            end: d(28, November, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(28, February, 2008),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(28, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(28, February, 2008),
            expected: 362,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(29, February, 2008),
            expected: 363,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(28, February, 2009),
            expected: 359,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, March, 2008),
            expected: 32,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, March, 2008),
            expected: 32,
        },
    ];

    for x in &data {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }
}

#[test]
fn test_thirty360_usa() {
    use Month::{August, February, January, March, November, October, September};

    // See https://en.wikipedia.org/wiki/Day_count_convention#30/360_US
    let day_counter: DayCounter = Thirty360::new(Thirty360Convention::USA).into();

    let data = [
        // Example 1: End dates do not involve the last day of February
        Thirty360Case {
            start: d(20, August, 2006),
            end: d(20, February, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2007),
            end: d(20, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2007),
            end: d(20, February, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2008),
            end: d(20, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2008),
            end: d(20, February, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2009),
            end: d(20, August, 2009),
            expected: 180,
        },
        // Example 2: End dates include some end-February dates
        Thirty360Case {
            start: d(31, August, 2006),
            end: d(28, February, 2007),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(31, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(29, February, 2008),
            expected: 179,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(31, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2008),
            end: d(28, February, 2009),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2009),
            end: d(31, August, 2009),
            expected: 180,
        },
        // Example 3: Miscellaneous calculations
        Thirty360Case {
            start: d(31, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(30, January, 2006),
            end: d(28, February, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(3, March, 2006),
            expected: 3,
        },
        Thirty360Case {
            start: d(14, February, 2006),
            end: d(28, February, 2006),
            expected: 14,
        },
        Thirty360Case {
            start: d(30, September, 2006),
            end: d(31, October, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(31, October, 2006),
            end: d(28, November, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(28, February, 2008),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(28, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, August, 2008),
            expected: 183,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(28, February, 2008),
            expected: 362,
        },
        Thirty360Case {
            start: d(26, February, 2007),
            end: d(29, February, 2008),
            expected: 363,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(28, February, 2009),
            expected: 360,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, March, 2008),
            expected: 32,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, March, 2008),
            expected: 33,
        },
    ];

    for x in &data {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }
}

#[test]
fn test_thirty360_isda() {
    use Month::{August, February, January, March, November, October, September};

    // See https://www.isda.org/2008/12/22/30-360-day-count-conventions/
    let data1 = [
        // Example 1: End dates do not involve the last day of February
        Thirty360Case {
            start: d(20, August, 2006),
            end: d(20, February, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2007),
            end: d(20, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2007),
            end: d(20, February, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2008),
            end: d(20, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, August, 2008),
            end: d(20, February, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(20, February, 2009),
            end: d(20, August, 2009),
            expected: 180,
        },
    ];

    let termination_date = d(20, August, 2009);
    let day_counter: DayCounter =
        Thirty360::with_termination_date(Thirty360Convention::ISDA, Some(termination_date)).into();
    for x in &data1 {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }

    let data2 = [
        // Example 2: End dates include some end-February dates
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(31, August, 2006),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2006),
            end: d(28, February, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(31, August, 2007),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(29, February, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(31, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2008),
            end: d(28, February, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2009),
            end: d(31, August, 2009),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2009),
            end: d(28, February, 2010),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2010),
            end: d(31, August, 2010),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2010),
            end: d(28, February, 2011),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2011),
            end: d(31, August, 2011),
            expected: 180,
        },
        Thirty360Case {
            start: d(31, August, 2011),
            end: d(29, February, 2012),
            expected: 179,
        },
    ];

    let termination_date = d(29, February, 2012);
    let day_counter: DayCounter =
        Thirty360::with_termination_date(Thirty360Convention::ISDA, Some(termination_date)).into();
    for x in &data2 {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }

    let data3 = [
        // Example 3: Miscellaneous calculations
        Thirty360Case {
            start: d(31, January, 2006),
            end: d(28, February, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(30, January, 2006),
            end: d(28, February, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(28, February, 2006),
            end: d(3, March, 2006),
            expected: 3,
        },
        Thirty360Case {
            start: d(14, February, 2006),
            end: d(28, February, 2006),
            expected: 16,
        },
        Thirty360Case {
            start: d(30, September, 2006),
            end: d(31, October, 2006),
            expected: 30,
        },
        Thirty360Case {
            start: d(31, October, 2006),
            end: d(28, November, 2006),
            expected: 28,
        },
        Thirty360Case {
            start: d(31, August, 2007),
            end: d(28, February, 2008),
            expected: 178,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(28, August, 2008),
            expected: 180,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(30, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(28, February, 2008),
            end: d(31, August, 2008),
            expected: 182,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(28, February, 2008),
            expected: 358,
        },
        Thirty360Case {
            start: d(28, February, 2007),
            end: d(29, February, 2008),
            expected: 359,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(28, February, 2009),
            expected: 360,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(30, March, 2008),
            expected: 30,
        },
        Thirty360Case {
            start: d(29, February, 2008),
            end: d(31, March, 2008),
            expected: 30,
        },
    ];

    let termination_date = d(29, February, 2008);
    let day_counter: DayCounter =
        Thirty360::with_termination_date(Thirty360Convention::ISDA, Some(termination_date)).into();
    for x in &data3 {
        let calculated = day_counter.day_count(x.start, x.end);
        assert_eq!(calculated, x.expected, "from {} to {}", x.start, x.end);
    }
}

#[test]
fn test_actual365_canadian() {
    use Month::{January, September};

    let day_counter: DayCounter =
        Actual365Fixed::with_convention(Actual365FixedConvention::Canadian).into();

    // no reference period
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            day_counter.year_fraction(d(10, September, 2018), d(10, September, 2019));
        }))
        .is_err(),
        "expected panic when reference period is missing"
    );

    // reference period shorter than a month
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            day_counter.year_fraction_with_ref(
                d(10, September, 2018),
                d(12, September, 2018),
                Some(d(10, September, 2018)),
                Some(d(15, September, 2018)),
            );
        }))
        .is_err(),
        "expected panic when reference period is shorter than a month"
    );

    // reference period longer than a year
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            day_counter.year_fraction_with_ref(
                d(8, January, 2025),
                d(8, January, 2027),
                Some(d(8, January, 2025)),
                Some(d(8, January, 2027)),
            );
        }))
        .is_err(),
        "expected panic when reference period is longer than a year"
    );
}

/// Whole-day counterpart of `#ifdef QL_HIGH_RESOLUTION_DATE testIntraday`:
/// `rustingale-time::Date` uses whole-day resolution (matching default QuantLib builds without
/// `QL_HIGH_RESOLUTION_DATE`), so we verify the exact additivity and antisymmetry of
/// `ActualActual(ISDA)`, `Actual365Fixed`, and `Actual360` on the same dates (`12..14 Feb 2015`).
#[test]
fn test_intraday() {
    let d1 = d(12, Month::February, 2015);
    let d2 = d(14, Month::February, 2015);
    let tol = 100.0 * QL_EPSILON;

    let day_counters: [DayCounter; 3] = [
        ActualActual::new(ActualActualConvention::ISDA).into(),
        Actual365Fixed::new().into(),
        Actual360::new().into(),
    ];

    for dc in &day_counters {
        let expected = 2.0 * dc.year_fraction(d1, d1 + 1);
        assert!(
            (dc.year_fraction(d1, d2) - expected).abs() < tol,
            "cannot reproduce forward year_fraction for {}",
            dc.name()
        );
        assert!(
            (dc.year_fraction(d2, d1) + expected).abs() < tol,
            "cannot reproduce backward year_fraction for {}",
            dc.name()
        );
    }
}

#[test]
fn test_actual_actual_out_of_schedule_range() {
    use Month::{May, November};

    let today = d(10, November, 2020);
    let effective_date = d(21, May, 2019);
    let termination_date = d(21, May, 2029);
    let tenor = Period::new(1, TimeUnit::Years);
    let calendar: Calendar = China::new(ChinaMarket::IB).into();
    let convention = BusinessDayConvention::Unadjusted;
    let termination_date_convention = convention;
    let rule = DateGenerationRule::Backward;
    let end_of_month = false;

    let schedule = Schedule::new(
        effective_date,
        termination_date,
        tenor,
        calendar,
        convention,
        termination_date_convention,
        rule,
        end_of_month,
        None,
        None,
    )
    .unwrap();
    let day_counter: DayCounter =
        ActualActual::with_schedule(ActualActualConvention::Bond, &schedule)
            .unwrap()
            .into();

    let raised = catch_unwind(AssertUnwindSafe(|| {
        day_counter.year_fraction(today, today + Period::new(9, TimeUnit::Years));
    }))
    .is_err();

    assert!(raised, "Exception expected but did not happen!");
}

#[test]
fn test_act366() {
    use Month::{December, February, January, July, June, March, May, September};

    let test_dates = [
        d(1, February, 2002),
        d(4, February, 2002),
        d(16, May, 2003),
        d(17, December, 2003),
        d(17, December, 2004),
        d(19, December, 2005),
        d(2, January, 2006),
        d(13, March, 2006),
        d(15, May, 2006),
        d(17, March, 2006),
        d(15, May, 2006),
        d(26, July, 2006),
        d(28, June, 2007),
        d(16, September, 2009),
        d(26, July, 2016),
    ];

    let expected = [
        0.00819672131147541,
        1.27322404371585,
        0.587431693989071,
        1.0000000000000,
        1.00273224043716,
        0.0382513661202186,
        0.191256830601093,
        0.172131147540984,
        -0.16120218579235,
        0.16120218579235,
        0.19672131147541,
        0.920765027322404,
        2.21584699453552,
        6.84426229508197,
    ];

    let day_counter: DayCounter = Actual366::new().into();
    for i in 1..test_dates.len() {
        let calculated = day_counter.year_fraction(test_dates[i - 1], test_dates[i]);
        assert!(
            (calculated - expected[i - 1]).abs() <= 1.0e-12,
            "from {} to {}: calculated={calculated:.14}, expected={:.14}",
            test_dates[i - 1],
            test_dates[i],
            expected[i - 1]
        );
    }
}

#[test]
fn test_act36525() {
    use Month::{December, February, January, July, June, March, May, September};

    let test_dates = [
        d(1, February, 2002),
        d(4, February, 2002),
        d(16, May, 2003),
        d(17, December, 2003),
        d(17, December, 2004),
        d(19, December, 2005),
        d(2, January, 2006),
        d(13, March, 2006),
        d(15, May, 2006),
        d(17, March, 2006),
        d(15, May, 2006),
        d(26, July, 2006),
        d(28, June, 2007),
        d(16, September, 2009),
        d(26, July, 2016),
    ];

    let expected = [
        0.0082135523613963,
        1.27583846680356,
        0.588637919233402,
        1.00205338809035,
        1.00479123887748,
        0.0383299110198494,
        0.191649555099247,
        0.172484599589322,
        -0.161533196440794,
        0.161533196440794,
        0.197125256673511,
        0.922655715263518,
        2.22039698836413,
        6.85831622176591,
    ];

    let day_counter: DayCounter = Actual36525::new().into();
    for i in 1..test_dates.len() {
        let calculated = day_counter.year_fraction(test_dates[i - 1], test_dates[i]);
        assert!(
            (calculated - expected[i - 1]).abs() <= 1.0e-12,
            "from {} to {}: calculated={calculated:.14}, expected={:.14}",
            test_dates[i - 1],
            test_dates[i],
            expected[i - 1]
        );
    }
}

#[test]
fn test_actual_consistency() {
    use Month::{December, February, January, July, March, May};

    let today_dates = [d(12, January, 2022)];

    let test_dates = [
        d(1, February, 2023),
        d(4, February, 2023),
        d(16, May, 2024),
        d(17, December, 2024),
        d(17, December, 2025),
        d(19, December, 2026),
        d(2, January, 2027),
        d(13, March, 2028),
        d(15, May, 2028),
        d(26, July, 2036),
    ];

    let actual365: DayCounter = Actual365Fixed::new().into();
    let actual366: DayCounter = Actual366::new().into();
    let actual364: DayCounter = Actual364::new().into();
    let actual36525: DayCounter = Actual36525::new().into();
    let actual360: DayCounter = Actual360::new().into();
    let actual360_incl: DayCounter = Actual360::with_include_last_day(true).into();

    for &today in &today_dates {
        for &date in &test_dates {
            let t365 = actual365.year_fraction(today, date);
            let t366 = actual366.year_fraction(today, date);
            let t364 = actual364.year_fraction(today, date);
            let t360 = actual360.year_fraction(today, date);
            let t360_incl = actual360_incl.year_fraction(today, date);
            let t36525 = actual36525.year_fraction(today, date);

            assert!((t365 * 365.0 / 366.0 - t366).abs() < 1.0e-14);
            assert!((t365 * 365.0 / 364.0 - t364).abs() < 1.0e-14);
            assert!((t365 * 365.0 / 360.0 - t360).abs() < 1.0e-14);
            assert!((t365 * 365.0 / 365.25 - t36525).abs() < 1.0e-14);
            assert!((t365 * 365.0 / 360.0 - (t360_incl * 360.0 - 1.0) / 360.0).abs() < 1.0e-14);
        }
    }
}

#[test]
fn test_year_fraction2_date_bulk() {
    let day_counters: Vec<DayCounter> = vec![
        Actual365Fixed::new().into(),
        Actual365Fixed::with_convention(Actual365FixedConvention::NoLeap).into(),
        Actual360::new().into(),
        Actual360::with_include_last_day(true).into(),
        Actual36525::new().into(),
        Actual36525::with_include_last_day(true).into(),
        Actual364::new().into(),
        Actual366::new().into(),
        Actual366::with_include_last_day(true).into(),
        ActualActual::new(ActualActualConvention::ISDA).into(),
        ActualActual::new(ActualActualConvention::ISMA).into(),
        ActualActual::new(ActualActualConvention::Bond).into(),
        ActualActual::new(ActualActualConvention::Historical).into(),
        ActualActual::new(ActualActualConvention::Actual365).into(),
        ActualActual::new(ActualActualConvention::AFB).into(),
        ActualActual::new(ActualActualConvention::Euro).into(),
        Business252::default().into(),
        Thirty360::new(Thirty360Convention::USA).into(),
        Thirty360::new(Thirty360Convention::BondBasis).into(),
        Thirty360::new(Thirty360Convention::European).into(),
        Thirty360::new(Thirty360Convention::EurobondBasis).into(),
        Thirty360::new(Thirty360Convention::Italian).into(),
        Thirty360::new(Thirty360Convention::German).into(),
        Thirty360::new(Thirty360Convention::ISMA).into(),
        Thirty360::new(Thirty360Convention::ISDA).into(),
        Thirty360::new(Thirty360Convention::NASD).into(),
        Thirty365::new().into(),
        SimpleDayCounter::new().into(),
    ];

    let base = d(1, Month::January, 2020);
    for dc in &day_counters {
        for i in -360..730_i32 {
            let today = base + Period::new(i, TimeUnit::Days);
            let target = today + Period::new(i, TimeUnit::Days);

            let t = dc.year_fraction(today, target);
            let time2_date = year_fraction_to_date(dc, today, t);
            let t_new = dc.year_fraction(today, time2_date);

            assert!(
                close_enough(t, t_new),
                "\ntoday      : {today}\ntarget     : {target}\ninverse    : {time2_date}\ntime diff  : {}\nday counter: {}",
                t - t_new,
                dc.name()
            );
        }
    }
}

#[test]
fn test_year_fraction2_date_rounding() {
    let day_counters: [DayCounter; 2] = [
        Thirty360::new(Thirty360Convention::USA).into(),
        Actual360::with_include_last_day(true).into(),
    ];
    let d1 = d(1, Month::February, 2023);
    let d2 = d(17, Month::February, 2124);

    for dc in &day_counters {
        let t = dc.year_fraction(d1, d2);
        let mut offset = 0.0;
        while offset < 1.0 + 1.0e-10 {
            let inv = year_fraction_to_date(dc, d1, t + offset / 360.0);
            if offset < 0.4999 {
                assert_eq!(inv, d2, "dc={}, offset={offset}", dc.name());
            } else {
                assert_eq!(
                    inv,
                    d2 + Period::new(1, TimeUnit::Days),
                    "dc={}, offset={offset}",
                    dc.name()
                );
            }
            offset += 0.05;
        }
    }
}

/// Whole-day counterpart of `#ifdef QL_HIGH_RESOLUTION_DATE testYearFractionToDateForLinearDayCounter`:
/// exercises 1,000 deterministic pseudo-random date pairs across 1901..2198 for all 6 linear day
/// counters (`Actual365Fixed`, `Actual366`, `Actual364`, `Actual36525`, `Actual360`, `Thirty365`),
/// verifying exact date round-trip for the Actual/* counters, `year_fraction` tolerance for
/// `Thirty365`, and `round_to_day_start` identity.
#[test]
fn test_year_fraction_to_date_for_linear_day_counter() {
    // Simple deterministic LCG seeded with 12345 (matches the 1000-pair random sweep structure).
    let mut state: u64 = 12345;
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };

    let dcs: Vec<DayCounter> = vec![
        Actual365Fixed::new().into(),
        Actual366::new().into(),
        Actual364::new().into(),
        Actual36525::new().into(),
        Actual360::new().into(),
        Thirty365::new().into(),
    ];

    let mut rng_date = || -> Date {
        let year = 1901 + (next_u32() % 298) as Integer;
        let month = Month::from_number(1 + (next_u32() % 12) as Integer).unwrap();
        let max_day = d(1, month, year).end_of_month().day_of_month() as u32;
        let day = 1 + (next_u32() % max_day) as Integer;
        d(day, month, year)
    };

    let thirty365_name = Thirty365::new().name();
    for _ in 0..1000 {
        for dc in &dcs {
            let d1 = rng_date();
            let d2 = rng_date();

            let t = dc.year_fraction(d1, d2);
            let calculated = year_fraction_to_date(dc, d1, t);
            assert_eq!(round_to_day_start(calculated), calculated);

            if dc.name() == thirty365_name {
                let db = dc.year_fraction(d2, calculated).abs();
                assert!(
                    db < 10.0 * QL_EPSILON,
                    "Thirty365: d1={d1}, d2={d2}, calculated={calculated}, db={db}"
                );
            } else {
                assert_eq!(
                    calculated,
                    d2,
                    "Failed to reproduce date for linear day counter {}: d1={d1}, d2={d2}, calculated={calculated}",
                    dc.name()
                );
            }
        }
    }
}
