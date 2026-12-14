//! Port of `test-suite/schedule.cpp` (QuantLib v1.44).

#![allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]

use rustingale_time::calendars::{
    Japan, NullCalendar, Target, UnitedStates, UnitedStatesMarket, WeekendsOnly,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, Frequency, MakeSchedule, Month,
    Period, Schedule, TimeUnit, cds_maturity,
};

fn d(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn check_dates(s: &Schedule, expected: &[Date]) {
    assert_eq!(s.dates(), expected);
}

#[test]
fn test_daily_schedule() {
    let start_date = d(17, Month::January, 2012);
    let s = MakeSchedule::new()
        .from(start_date)
        .to(start_date + 7)
        .with_calendar(Target::new())
        .with_frequency(Frequency::Daily)
        .unwrap()
        .with_convention(BusinessDayConvention::Preceding)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(17, Month::January, 2012),
            d(18, Month::January, 2012),
            d(19, Month::January, 2012),
            d(20, Month::January, 2012),
            d(23, Month::January, 2012),
            d(24, Month::January, 2012),
        ],
    );
}

#[test]
fn test_eom_adjustment() {
    let start_date = d(29, Month::February, 2024);
    let end_date = start_date + Period::new(1, TimeUnit::Years);

    let s1 = MakeSchedule::new()
        .from(start_date)
        .to(end_date)
        .with_calendar(Target::new())
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .end_of_month(true)
        .build()
        .unwrap();
    check_dates(
        &s1,
        &[
            d(29, Month::February, 2024),
            d(31, Month::March, 2024),
            d(30, Month::April, 2024),
            d(31, Month::May, 2024),
            d(30, Month::June, 2024),
            d(31, Month::July, 2024),
            d(31, Month::August, 2024),
            d(30, Month::September, 2024),
            d(31, Month::October, 2024),
            d(30, Month::November, 2024),
            d(31, Month::December, 2024),
            d(31, Month::January, 2025),
            d(28, Month::February, 2025),
        ],
    );

    let s2 = MakeSchedule::new()
        .from(start_date)
        .to(end_date)
        .with_calendar(Target::new())
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .with_convention(BusinessDayConvention::Following)
        .end_of_month(true)
        .build()
        .unwrap();
    check_dates(
        &s2,
        &[
            d(29, Month::February, 2024),
            d(2, Month::April, 2024),
            d(30, Month::April, 2024),
            d(31, Month::May, 2024),
            d(1, Month::July, 2024),
            d(31, Month::July, 2024),
            d(2, Month::September, 2024),
            d(30, Month::September, 2024),
            d(31, Month::October, 2024),
            d(2, Month::December, 2024),
            d(31, Month::December, 2024),
            d(31, Month::January, 2025),
            d(28, Month::February, 2025),
        ],
    );

    let s3 = MakeSchedule::new()
        .from(start_date)
        .to(end_date)
        .with_calendar(Target::new())
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .with_convention(BusinessDayConvention::ModifiedPreceding)
        .end_of_month(true)
        .build()
        .unwrap();
    check_dates(
        &s3,
        &[
            d(29, Month::February, 2024),
            d(28, Month::March, 2024),
            d(30, Month::April, 2024),
            d(31, Month::May, 2024),
            d(28, Month::June, 2024),
            d(31, Month::July, 2024),
            d(30, Month::August, 2024),
            d(30, Month::September, 2024),
            d(31, Month::October, 2024),
            d(29, Month::November, 2024),
            d(31, Month::December, 2024),
            d(31, Month::January, 2025),
            d(28, Month::February, 2025),
        ],
    );
}

#[test]
fn test_end_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(30, Month::September, 2009))
        .to(d(15, Month::June, 2012))
        .with_calendar(Japan::new())
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(30, Month::September, 2009),
            d(31, Month::March, 2010),
            d(30, Month::September, 2010),
            d(31, Month::March, 2011),
            d(30, Month::September, 2011),
            d(30, Month::March, 2012),
            d(15, Month::June, 2012),
        ],
    );
}

#[test]
fn test_dates_past_end_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(28, Month::March, 2013))
        .to(d(30, Month::March, 2015))
        .with_calendar(Target::new())
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(28, Month::March, 2013),
            d(31, Month::March, 2014),
            d(30, Month::March, 2015),
        ],
    );
    assert!(!s.is_regular_period(2).unwrap());
}

#[test]
fn test_dates_same_as_end_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(28, Month::March, 2013))
        .to(d(31, Month::March, 2015))
        .with_calendar(Target::new())
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(28, Month::March, 2013),
            d(31, Month::March, 2014),
            d(31, Month::March, 2015),
        ],
    );
    assert!(s.is_regular_period(2).unwrap());
}

#[test]
fn test_forward_dates_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(31, Month::August, 1996))
        .to(d(15, Month::September, 1997))
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(31, Month::August, 1996),
            d(28, Month::February, 1997),
            d(31, Month::August, 1997),
            d(15, Month::September, 1997),
        ],
    );
}

#[test]
fn test_backward_dates_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(22, Month::August, 1996))
        .to(d(31, Month::August, 1997))
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(22, Month::August, 1996),
            d(31, Month::August, 1996),
            d(28, Month::February, 1997),
            d(31, Month::August, 1997),
        ],
    );
}

#[test]
fn test_double_first_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(22, Month::August, 1996))
        .to(d(31, Month::August, 1997))
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::Following)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(22, Month::August, 1996),
            d(30, Month::August, 1996),
            d(28, Month::February, 1997),
            d(2, Month::September, 1997),
        ],
    );
}

#[test]
fn test_first_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(10, Month::August, 1996))
        .to(d(10, Month::August, 1998))
        .with_first_date(d(28, Month::February, 1997))
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(12, Month::August, 1996),
            d(28, Month::February, 1997),
            d(29, Month::August, 1997),
            d(27, Month::February, 1998),
            d(10, Month::August, 1998),
        ],
    );
}

#[test]
fn test_next_to_last_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(10, Month::August, 1996))
        .to(d(10, Month::August, 1998))
        .with_next_to_last_date(d(28, Month::February, 1998))
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(12, Month::August, 1996),
            d(30, Month::August, 1996),
            d(28, Month::February, 1997),
            d(29, Month::August, 1997),
            d(27, Month::February, 1998),
            d(10, Month::August, 1998),
        ],
    );
}

#[test]
fn test_effective_date_with_eom_adjustment() {
    let s = MakeSchedule::new()
        .from(d(16, Month::January, 2023))
        .to(d(16, Month::March, 2023))
        .with_first_date(d(31, Month::January, 2023))
        .with_calendar(NullCalendar::new())
        .with_tenor(Period::new(1, TimeUnit::Months))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    check_dates(
        &s,
        &[
            d(16, Month::January, 2023),
            d(31, Month::January, 2023),
            d(28, Month::February, 2023),
            d(16, Month::March, 2023),
        ],
    );
}

fn make_cds_schedule(from: Date, to: Date, rule: DateGenerationRule) -> Schedule {
    MakeSchedule::new()
        .from(from)
        .to(to)
        .with_calendar(WeekendsOnly::new())
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_convention(BusinessDayConvention::Following)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .with_rule(rule)
        .build()
        .unwrap()
}

fn run_cds_grid(inputs: &[(Date, Period, Date, Date)], rule: DateGenerationRule) {
    for &(from, tenor, exp_start, exp_end) in inputs {
        let maturity = cds_maturity(from, tenor, rule).unwrap().unwrap();
        assert_eq!(maturity, exp_end, "from={from}, tenor={tenor}, rule={rule}");
        let s = make_cds_schedule(from, maturity, rule);
        assert_eq!(s.start_date().unwrap(), exp_start);
        assert_eq!(s.end_date().unwrap(), exp_end);
    }
}

#[test]
fn test_cds2015_convention() {
    let rule = DateGenerationRule::CDS2015;
    let tenor = Period::new(5, TimeUnit::Years);

    let trade_date = d(12, Month::December, 2016);
    let maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    let exp_start = d(20, Month::September, 2016);
    let exp_maturity = d(20, Month::December, 2021);
    assert_eq!(maturity, exp_maturity);
    let s = make_cds_schedule(trade_date, maturity, rule);
    assert_eq!(s.start_date().unwrap(), exp_start);
    assert_eq!(s.end_date().unwrap(), exp_maturity);

    let s = make_cds_schedule(trade_date, trade_date + tenor, rule);
    assert_eq!(s.start_date().unwrap(), exp_start);
    assert_eq!(s.end_date().unwrap(), exp_maturity);

    let trade_date = d(1, Month::March, 2017);
    let maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    assert_eq!(maturity, exp_maturity);
    let s = make_cds_schedule(trade_date, maturity, rule);
    let exp_start = d(20, Month::December, 2016);
    assert_eq!(s.start_date().unwrap(), exp_start);
    assert_eq!(s.end_date().unwrap(), exp_maturity);

    let s = make_cds_schedule(trade_date, trade_date + tenor, rule);
    assert_eq!(s.start_date().unwrap(), exp_start);
    assert_eq!(s.end_date().unwrap(), d(20, Month::March, 2022));

    let trade_date = d(20, Month::March, 2017);
    let maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    let exp_start = d(20, Month::March, 2017);
    let exp_maturity = d(20, Month::June, 2022);
    assert_eq!(maturity, exp_maturity);
    let s = make_cds_schedule(trade_date, maturity, rule);
    assert_eq!(s.start_date().unwrap(), exp_start);
    assert_eq!(s.end_date().unwrap(), exp_maturity);
}

#[test]
fn test_cds2015_convention_grid() {
    let m3 = Period::new(3, TimeUnit::Months);
    let m6 = Period::new(6, TimeUnit::Months);
    let m9 = Period::new(9, TimeUnit::Months);
    let y1 = Period::new(1, TimeUnit::Years);
    let y5 = Period::new(5, TimeUnit::Years);
    let m0 = Period::new(0, TimeUnit::Months);

    let inputs = [
        (
            d(19, Month::March, 2016),
            m3,
            d(21, Month::December, 2015),
            d(20, Month::March, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m3,
            d(21, Month::December, 2015),
            d(20, Month::September, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m3,
            d(21, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m3,
            d(21, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(21, Month::June, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(19, Month::September, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m3,
            d(20, Month::December, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m3,
            d(20, Month::December, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m6,
            d(21, Month::December, 2015),
            d(20, Month::June, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m6,
            d(21, Month::December, 2015),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m6,
            d(21, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m6,
            d(21, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::June, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::September, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m6,
            d(20, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m6,
            d(20, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m9,
            d(21, Month::December, 2015),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m9,
            d(21, Month::December, 2015),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::March, 2016),
            m9,
            d(21, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::June, 2016),
            m9,
            d(21, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::June, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::June, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::September, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::September, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m9,
            d(20, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m9,
            d(20, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::March, 2016),
            y1,
            d(21, Month::December, 2015),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::March, 2016),
            y1,
            d(21, Month::December, 2015),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::March, 2016),
            y1,
            d(21, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::June, 2016),
            y1,
            d(21, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::June, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::June, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::September, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::September, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::September, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::December, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(20, Month::December, 2016),
            y1,
            d(20, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::December, 2016),
            y1,
            d(20, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::March, 2016),
            y5,
            d(21, Month::December, 2015),
            d(20, Month::December, 2020),
        ),
        (
            d(20, Month::March, 2016),
            y5,
            d(21, Month::December, 2015),
            d(20, Month::June, 2021),
        ),
        (
            d(21, Month::March, 2016),
            y5,
            d(21, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(19, Month::June, 2016),
            y5,
            d(21, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(20, Month::June, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(21, Month::June, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(19, Month::September, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(20, Month::September, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(21, Month::September, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(19, Month::December, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(20, Month::December, 2016),
            y5,
            d(20, Month::December, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(21, Month::December, 2016),
            y5,
            d(20, Month::December, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(20, Month::March, 2016),
            m0,
            d(21, Month::December, 2015),
            d(20, Month::June, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m0,
            d(21, Month::March, 2016),
            d(20, Month::June, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m0,
            d(21, Month::March, 2016),
            d(20, Month::June, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::September, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::December, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
    ];

    run_cds_grid(&inputs, DateGenerationRule::CDS2015);
}

#[test]
fn test_cds_convention_grid() {
    let m3 = Period::new(3, TimeUnit::Months);
    let m6 = Period::new(6, TimeUnit::Months);
    let m9 = Period::new(9, TimeUnit::Months);
    let y1 = Period::new(1, TimeUnit::Years);
    let y5 = Period::new(5, TimeUnit::Years);
    let m0 = Period::new(0, TimeUnit::Months);

    let inputs = [
        (
            d(19, Month::March, 2016),
            m3,
            d(21, Month::December, 2015),
            d(20, Month::June, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m3,
            d(21, Month::December, 2015),
            d(20, Month::September, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m3,
            d(21, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m3,
            d(21, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::June, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::September, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m3,
            d(20, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m3,
            d(20, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m6,
            d(21, Month::December, 2015),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m6,
            d(21, Month::December, 2015),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m6,
            d(21, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m6,
            d(21, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::June, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::September, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::September, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m6,
            d(20, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m6,
            d(20, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m9,
            d(21, Month::December, 2015),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m9,
            d(21, Month::December, 2015),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::March, 2016),
            m9,
            d(21, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::June, 2016),
            m9,
            d(21, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::June, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::June, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::September, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::September, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m9,
            d(20, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m9,
            d(20, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::March, 2016),
            y1,
            d(21, Month::December, 2015),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::March, 2016),
            y1,
            d(21, Month::December, 2015),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::March, 2016),
            y1,
            d(21, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::June, 2016),
            y1,
            d(21, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::June, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::June, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::September, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(20, Month::September, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::September, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::December, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(20, Month::December, 2016),
            y1,
            d(20, Month::December, 2016),
            d(20, Month::March, 2018),
        ),
        (
            d(21, Month::December, 2016),
            y1,
            d(20, Month::December, 2016),
            d(20, Month::March, 2018),
        ),
        (
            d(19, Month::March, 2016),
            y5,
            d(21, Month::December, 2015),
            d(20, Month::March, 2021),
        ),
        (
            d(20, Month::March, 2016),
            y5,
            d(21, Month::December, 2015),
            d(20, Month::June, 2021),
        ),
        (
            d(21, Month::March, 2016),
            y5,
            d(21, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(19, Month::June, 2016),
            y5,
            d(21, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(20, Month::June, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(21, Month::June, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(19, Month::September, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(20, Month::September, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(21, Month::September, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(19, Month::December, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(20, Month::December, 2016),
            y5,
            d(20, Month::December, 2016),
            d(20, Month::March, 2022),
        ),
        (
            d(21, Month::December, 2016),
            y5,
            d(20, Month::December, 2016),
            d(20, Month::March, 2022),
        ),
        (
            d(19, Month::March, 2016),
            m0,
            d(21, Month::December, 2015),
            d(20, Month::March, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m0,
            d(21, Month::December, 2015),
            d(20, Month::June, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m0,
            d(21, Month::March, 2016),
            d(20, Month::June, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m0,
            d(21, Month::March, 2016),
            d(20, Month::June, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m0,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(21, Month::June, 2016),
            m0,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(19, Month::September, 2016),
            m0,
            d(20, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::September, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::December, 2016),
            m0,
            d(20, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::December, 2016),
            m0,
            d(20, Month::December, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m0,
            d(20, Month::December, 2016),
            d(20, Month::March, 2017),
        ),
    ];

    run_cds_grid(&inputs, DateGenerationRule::CDS);
}

#[test]
fn test_old_cds_convention_grid() {
    let m3 = Period::new(3, TimeUnit::Months);
    let m6 = Period::new(6, TimeUnit::Months);
    let m9 = Period::new(9, TimeUnit::Months);
    let y1 = Period::new(1, TimeUnit::Years);
    let y5 = Period::new(5, TimeUnit::Years);

    let inputs = [
        (
            d(19, Month::March, 2016),
            m3,
            d(19, Month::March, 2016),
            d(20, Month::June, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m3,
            d(20, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m3,
            d(21, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m3,
            d(19, Month::June, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m3,
            d(20, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::June, 2016),
            m3,
            d(21, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::September, 2016),
            m3,
            d(19, Month::September, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::September, 2016),
            m3,
            d(20, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m3,
            d(21, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m3,
            d(19, Month::December, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m3,
            d(20, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m3,
            d(21, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m6,
            d(19, Month::March, 2016),
            d(20, Month::September, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m6,
            d(20, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(21, Month::March, 2016),
            m6,
            d(21, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(19, Month::June, 2016),
            m6,
            d(19, Month::June, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::June, 2016),
            m6,
            d(20, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::June, 2016),
            m6,
            d(21, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::September, 2016),
            m6,
            d(19, Month::September, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::September, 2016),
            m6,
            d(20, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m6,
            d(21, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m6,
            d(19, Month::December, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m6,
            d(20, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m6,
            d(21, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::March, 2016),
            m9,
            d(19, Month::March, 2016),
            d(20, Month::December, 2016),
        ),
        (
            d(20, Month::March, 2016),
            m9,
            d(20, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(21, Month::March, 2016),
            m9,
            d(21, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(19, Month::June, 2016),
            m9,
            d(19, Month::June, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::June, 2016),
            m9,
            d(20, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::June, 2016),
            m9,
            d(21, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::September, 2016),
            m9,
            d(19, Month::September, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::September, 2016),
            m9,
            d(20, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::September, 2016),
            m9,
            d(21, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::December, 2016),
            m9,
            d(19, Month::December, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(20, Month::December, 2016),
            m9,
            d(20, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::December, 2016),
            m9,
            d(21, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::March, 2016),
            y1,
            d(19, Month::March, 2016),
            d(20, Month::March, 2017),
        ),
        (
            d(20, Month::March, 2016),
            y1,
            d(20, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(21, Month::March, 2016),
            y1,
            d(21, Month::March, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(19, Month::June, 2016),
            y1,
            d(19, Month::June, 2016),
            d(20, Month::June, 2017),
        ),
        (
            d(20, Month::June, 2016),
            y1,
            d(20, Month::June, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(21, Month::June, 2016),
            y1,
            d(21, Month::June, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(19, Month::September, 2016),
            y1,
            d(19, Month::September, 2016),
            d(20, Month::September, 2017),
        ),
        (
            d(20, Month::September, 2016),
            y1,
            d(20, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(21, Month::September, 2016),
            y1,
            d(21, Month::September, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(19, Month::December, 2016),
            y1,
            d(19, Month::December, 2016),
            d(20, Month::December, 2017),
        ),
        (
            d(20, Month::December, 2016),
            y1,
            d(20, Month::December, 2016),
            d(20, Month::March, 2018),
        ),
        (
            d(21, Month::December, 2016),
            y1,
            d(21, Month::December, 2016),
            d(20, Month::March, 2018),
        ),
        (
            d(19, Month::March, 2016),
            y5,
            d(19, Month::March, 2016),
            d(20, Month::March, 2021),
        ),
        (
            d(20, Month::March, 2016),
            y5,
            d(20, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(21, Month::March, 2016),
            y5,
            d(21, Month::March, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(19, Month::June, 2016),
            y5,
            d(19, Month::June, 2016),
            d(20, Month::June, 2021),
        ),
        (
            d(20, Month::June, 2016),
            y5,
            d(20, Month::June, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(21, Month::June, 2016),
            y5,
            d(21, Month::June, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(19, Month::September, 2016),
            y5,
            d(19, Month::September, 2016),
            d(20, Month::September, 2021),
        ),
        (
            d(20, Month::September, 2016),
            y5,
            d(20, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(21, Month::September, 2016),
            y5,
            d(21, Month::September, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(19, Month::December, 2016),
            y5,
            d(19, Month::December, 2016),
            d(20, Month::December, 2021),
        ),
        (
            d(20, Month::December, 2016),
            y5,
            d(20, Month::December, 2016),
            d(20, Month::March, 2022),
        ),
        (
            d(21, Month::December, 2016),
            y5,
            d(21, Month::December, 2016),
            d(20, Month::March, 2022),
        ),
    ];

    run_cds_grid(&inputs, DateGenerationRule::OldCDS);
}

#[test]
fn test_cds2015_convention_sample_dates() {
    let rule = DateGenerationRule::CDS2015;
    let tenor = Period::new(1, TimeUnit::Years);

    let mut trade_date = d(18, Month::September, 2015);
    let mut maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    let mut s = make_cds_schedule(trade_date, maturity, rule);
    let mut exp = vec![
        d(22, Month::June, 2015),
        d(21, Month::September, 2015),
        d(21, Month::December, 2015),
        d(21, Month::March, 2016),
        d(20, Month::June, 2016),
    ];
    check_dates(&s, &exp);

    trade_date = d(19, Month::September, 2015);
    maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    s = make_cds_schedule(trade_date, maturity, rule);
    check_dates(&s, &exp);

    trade_date = d(20, Month::September, 2015);
    maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    s = make_cds_schedule(trade_date, maturity, rule);
    exp.push(d(20, Month::September, 2016));
    exp.push(d(20, Month::December, 2016));
    check_dates(&s, &exp);

    trade_date = d(21, Month::September, 2015);
    maturity = cds_maturity(trade_date, tenor, rule).unwrap().unwrap();
    s = make_cds_schedule(trade_date, maturity, rule);
    exp.remove(0);
    check_dates(&s, &exp);

    let maturity = d(20, Month::December, 2009);
    let mut exp = vec![
        d(20, Month::March, 2009),
        d(22, Month::June, 2009),
        d(21, Month::September, 2009),
        d(20, Month::December, 2009),
    ];
    check_dates(
        &make_cds_schedule(d(20, Month::June, 2009), maturity, rule),
        &exp,
    );
    check_dates(
        &make_cds_schedule(d(21, Month::June, 2009), maturity, rule),
        &exp,
    );
    exp.remove(0);
    check_dates(
        &make_cds_schedule(d(22, Month::June, 2009), maturity, rule),
        &exp,
    );
}

#[test]
fn test_cds_convention_sample_dates() {
    let rule = DateGenerationRule::CDS;
    let tenor = Period::new(1, TimeUnit::Years);

    let mut exp = vec![
        d(22, Month::June, 2015),
        d(21, Month::September, 2015),
        d(21, Month::December, 2015),
        d(21, Month::March, 2016),
        d(20, Month::June, 2016),
        d(20, Month::September, 2016),
    ];
    let td = d(18, Month::September, 2015);
    check_dates(
        &make_cds_schedule(td, cds_maturity(td, tenor, rule).unwrap().unwrap(), rule),
        &exp,
    );
    let td = d(19, Month::September, 2015);
    check_dates(
        &make_cds_schedule(td, cds_maturity(td, tenor, rule).unwrap().unwrap(), rule),
        &exp,
    );

    let td = d(20, Month::September, 2015);
    exp.push(d(20, Month::December, 2016));
    check_dates(
        &make_cds_schedule(td, cds_maturity(td, tenor, rule).unwrap().unwrap(), rule),
        &exp,
    );

    let td = d(21, Month::September, 2015);
    exp.remove(0);
    check_dates(
        &make_cds_schedule(td, cds_maturity(td, tenor, rule).unwrap().unwrap(), rule),
        &exp,
    );

    let maturity = d(20, Month::December, 2009);
    let mut exp = vec![
        d(20, Month::March, 2009),
        d(22, Month::June, 2009),
        d(21, Month::September, 2009),
        d(20, Month::December, 2009),
    ];
    check_dates(
        &make_cds_schedule(d(20, Month::June, 2009), maturity, rule),
        &exp,
    );
    check_dates(
        &make_cds_schedule(d(21, Month::June, 2009), maturity, rule),
        &exp,
    );
    exp.remove(0);
    check_dates(
        &make_cds_schedule(d(22, Month::June, 2009), maturity, rule),
        &exp,
    );
}

#[test]
fn test_old_cds_convention_sample_dates() {
    let rule = DateGenerationRule::OldCDS;
    let tenor = Period::new(1, TimeUnit::Years);

    let mut td = d(18, Month::September, 2015);
    let mut maturity = cds_maturity(td, tenor, rule).unwrap().unwrap();
    let mut exp = vec![
        d(18, Month::September, 2015),
        d(21, Month::December, 2015),
        d(21, Month::March, 2016),
        d(20, Month::June, 2016),
        d(20, Month::September, 2016),
    ];
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(19, Month::September, 2015);
    exp[0] = td;
    maturity = cds_maturity(td, tenor, rule).unwrap().unwrap();
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(20, Month::September, 2015);
    exp[0] = td;
    maturity = cds_maturity(td, tenor, rule).unwrap().unwrap();
    exp.push(d(20, Month::December, 2016));
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(21, Month::September, 2015);
    exp[0] = td;
    maturity = cds_maturity(td, tenor, rule).unwrap().unwrap();
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(19, Month::November, 2015);
    exp[0] = td;
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(20, Month::November, 2015);
    exp[0] = td;
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);

    td = d(21, Month::November, 2015);
    exp[0] = td;
    exp.remove(1);
    check_dates(&make_cds_schedule(td, maturity, rule), &exp);
}

#[test]
fn test_cds2015_zero_months_matured() {
    let rule = DateGenerationRule::CDS2015;
    let tenor = Period::new(0, TimeUnit::Months);
    let inputs = [
        d(20, Month::December, 2015),
        d(15, Month::February, 2016),
        d(19, Month::March, 2016),
        d(20, Month::June, 2016),
        d(15, Month::August, 2016),
        d(19, Month::September, 2016),
        d(20, Month::December, 2016),
    ];
    for input in inputs {
        assert_eq!(cds_maturity(input, tenor, rule).unwrap(), None);
    }
}

#[test]
fn test_date_constructor() {
    let dates = vec![
        d(16, Month::May, 2015),
        d(18, Month::May, 2015),
        d(18, Month::May, 2016),
        d(31, Month::December, 2017),
    ];

    let schedule1 = Schedule::from_dates(
        dates.clone(),
        NullCalendar::new().into(),
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();
    check_dates(&schedule1, &dates);
    assert_eq!(*schedule1.calendar(), Calendar::from(NullCalendar::new()));
    assert_eq!(
        schedule1.business_day_convention(),
        BusinessDayConvention::Unadjusted
    );

    let regular = vec![false, true, false];
    let schedule2 = Schedule::from_dates(
        dates.clone(),
        Target::new().into(),
        BusinessDayConvention::Following,
        Some(BusinessDayConvention::ModifiedPreceding),
        Some(Period::new(1, TimeUnit::Years)),
        Some(DateGenerationRule::Backward),
        Some(true),
        regular.clone(),
    )
    .unwrap();
    for i in 1..dates.len() {
        assert_eq!(schedule2.is_regular_period(i).unwrap(), regular[i - 1]);
    }
    assert_eq!(*schedule2.calendar(), Calendar::from(Target::new()));
    assert_eq!(
        schedule2.business_day_convention(),
        BusinessDayConvention::Following
    );
    assert_eq!(
        schedule2.termination_date_business_day_convention(),
        Some(BusinessDayConvention::ModifiedPreceding)
    );
    assert_eq!(schedule2.tenor(), Some(Period::new(1, TimeUnit::Years)));
    assert_eq!(schedule2.rule(), Some(DateGenerationRule::Backward));
    assert_eq!(schedule2.end_of_month(), Some(true));
}

#[test]
fn test_four_weeks_tenor() {
    let s = MakeSchedule::new()
        .from(d(13, Month::January, 2016))
        .to(d(4, Month::May, 2016))
        .with_calendar(Target::new())
        .with_tenor(Period::new(4, TimeUnit::Weeks))
        .with_convention(BusinessDayConvention::Following)
        .forwards()
        .build();
    assert!(s.is_ok());
}

#[test]
fn test_once_frequency() {
    let s = MakeSchedule::new()
        .from(d(13, Month::January, 2016))
        .to(d(13, Month::January, 2019))
        .with_frequency(Frequency::Once)
        .unwrap()
        .forwards()
        .build()
        .unwrap();
    check_dates(
        &s,
        &[d(13, Month::January, 2016), d(13, Month::January, 2019)],
    );
}

#[test]
fn test_schedule_always_has_a_start_date() {
    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    let s1 = MakeSchedule::new()
        .from(d(10, Month::January, 2017))
        .with_first_date(d(31, Month::August, 2017))
        .to(d(28, Month::February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();
    assert_eq!(s1.date(0).unwrap(), d(10, Month::January, 2017));

    let s2 = MakeSchedule::new()
        .from(d(10, Month::January, 2017))
        .to(d(28, Month::February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();
    assert_eq!(s2.date(0).unwrap(), d(10, Month::January, 2017));

    let s3 = MakeSchedule::new()
        .from(d(31, Month::August, 2017))
        .to(d(28, Month::February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar)
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();
    assert_eq!(s3.date(0).unwrap(), d(31, Month::August, 2017));
}

#[test]
fn test_short_eom_schedule() {
    let s = MakeSchedule::new()
        .from(d(21, Month::February, 2019))
        .to(d(28, Month::February, 2019))
        .with_calendar(Target::new())
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();
    check_dates(
        &s,
        &[d(21, Month::February, 2019), d(28, Month::February, 2019)],
    );
}

#[test]
fn test_first_date_on_maturity() {
    let expected = [d(20, Month::September, 2016), d(20, Month::December, 2016)];
    let s1 = MakeSchedule::new()
        .from(d(20, Month::September, 2016))
        .to(d(20, Month::December, 2016))
        .with_first_date(d(20, Month::December, 2016))
        .with_frequency(Frequency::Quarterly)
        .unwrap()
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .build()
        .unwrap();
    check_dates(&s1, &expected);

    let s2 = MakeSchedule::new()
        .from(d(20, Month::September, 2016))
        .to(d(20, Month::December, 2016))
        .with_first_date(d(20, Month::December, 2016))
        .with_frequency(Frequency::Quarterly)
        .unwrap()
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .build()
        .unwrap();
    check_dates(&s2, &expected);
}

#[test]
fn test_next_to_last_date_on_start() {
    let expected = [d(20, Month::September, 2016), d(20, Month::December, 2016)];
    let s = MakeSchedule::new()
        .from(d(20, Month::September, 2016))
        .to(d(20, Month::December, 2016))
        .with_next_to_last_date(d(20, Month::September, 2016))
        .with_frequency(Frequency::Quarterly)
        .unwrap()
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .build()
        .unwrap();
    check_dates(&s, &expected);
}

#[test]
fn test_truncation() {
    let s = MakeSchedule::new()
        .from(d(30, Month::September, 2009))
        .to(d(15, Month::June, 2020))
        .with_calendar(Japan::new())
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .forwards()
        .end_of_month(true)
        .build()
        .unwrap();

    let t = s.until(d(1, Month::January, 2014)).unwrap();
    check_dates(
        &t,
        &[
            d(30, Month::September, 2009),
            d(31, Month::March, 2010),
            d(30, Month::September, 2010),
            d(31, Month::March, 2011),
            d(30, Month::September, 2011),
            d(30, Month::March, 2012),
            d(28, Month::September, 2012),
            d(29, Month::March, 2013),
            d(30, Month::September, 2013),
            d(1, Month::January, 2014),
        ],
    );
    assert!(!*t.is_regular().unwrap().last().unwrap());

    let t = s.until(d(30, Month::September, 2013)).unwrap();
    check_dates(
        &t,
        &[
            d(30, Month::September, 2009),
            d(31, Month::March, 2010),
            d(30, Month::September, 2010),
            d(31, Month::March, 2011),
            d(30, Month::September, 2011),
            d(30, Month::March, 2012),
            d(28, Month::September, 2012),
            d(29, Month::March, 2013),
            d(30, Month::September, 2013),
        ],
    );
    assert!(*t.is_regular().unwrap().last().unwrap());

    let t = s.after(d(1, Month::January, 2014)).unwrap();
    check_dates(
        &t,
        &[
            d(1, Month::January, 2014),
            d(31, Month::March, 2014),
            d(30, Month::September, 2014),
            d(31, Month::March, 2015),
            d(30, Month::September, 2015),
            d(31, Month::March, 2016),
            d(30, Month::September, 2016),
            d(31, Month::March, 2017),
            d(29, Month::September, 2017),
            d(30, Month::March, 2018),
            d(28, Month::September, 2018),
            d(29, Month::March, 2019),
            d(30, Month::September, 2019),
            d(31, Month::March, 2020),
            d(15, Month::June, 2020),
        ],
    );
    assert!(!*t.is_regular().unwrap().first().unwrap());

    let t = s.after(d(28, Month::September, 2018)).unwrap();
    check_dates(
        &t,
        &[
            d(28, Month::September, 2018),
            d(29, Month::March, 2019),
            d(30, Month::September, 2019),
            d(31, Month::March, 2020),
            d(15, Month::June, 2020),
        ],
    );
    assert!(*t.is_regular().unwrap().first().unwrap());
}

#[test]
fn test_backward_regular_first_period_with_first_date() {
    let cal: Calendar = NullCalendar::new().into();
    let semiannual = Period::from_frequency(Frequency::Semiannual).unwrap();

    let backward = Schedule::new(
        d(30, Month::September, 2017),
        d(30, Month::September, 2024),
        semiannual,
        cal.clone(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        true,
        Some(d(31, Month::March, 2018)),
        None,
    )
    .unwrap();
    assert!(backward.is_regular_period(1).unwrap());

    let forward = Schedule::new(
        d(30, Month::September, 2017),
        d(30, Month::September, 2024),
        semiannual,
        cal.clone(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        true,
        Some(d(31, Month::March, 2018)),
        None,
    )
    .unwrap();
    assert!(forward.is_regular_period(1).unwrap());

    let irregular = Schedule::new(
        d(3, Month::September, 2017),
        d(30, Month::September, 2024),
        semiannual,
        cal.clone(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        true,
        Some(d(31, Month::March, 2018)),
        None,
    )
    .unwrap();
    assert!(!irregular.is_regular_period(1).unwrap());

    let forward_ntl_irreg = Schedule::new(
        d(30, Month::September, 2017),
        d(30, Month::September, 2024),
        semiannual,
        cal,
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        true,
        None,
        Some(d(15, Month::March, 2024)),
    )
    .unwrap();
    let n = forward_ntl_irreg.len();
    assert!(!forward_ntl_irreg.is_regular_period(n - 2).unwrap());
}
