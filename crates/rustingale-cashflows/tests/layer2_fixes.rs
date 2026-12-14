//! Regression tests for Layer 2 fixes in `rustingale-cashflows`.

use std::sync::Arc;

use rustingale_cashflows::{
    BorrowedZeroSpreadedTermStructure, CPILeg, CashFlow, CashFlows, FixedRateLeg, Redemption,
    SimpleCashFlow, YoYInflationLeg,
};
use rustingale_core::{Compounding, Real};
use rustingale_indexes::{CpiInterpolationType, UKRPI, YYUKRPI};
use rustingale_termstructures::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, InterestRate,
    MakeSchedule, Month, Period, TimeUnit,
};

#[test]
fn yield_rate_handles_zero_initial_guess() {
    let cal = Calendar::new(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let issue = Date::new(15, Month::January, 2025).unwrap();
    let maturity = Date::new(15, Month::January, 2027).unwrap();

    let schedule = MakeSchedule::new()
        .from(issue)
        .to(maturity)
        .with_calendar(cal)
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();

    let mut leg = FixedRateLeg::new(schedule)
        .with_notionals(vec![100.0])
        .with_coupon_rate(0.05, dc.clone(), Compounding::Compounded, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();
    leg.push(Arc::new(Redemption::new(100.0, maturity).unwrap()));

    let y = CashFlows::yield_rate(
        &leg,
        100.0,
        &dc,
        Compounding::Compounded,
        Frequency::Annual,
        false,
        issue,
        issue,
        issue,
        1e-10,
        100,
        0.0,
    )
    .unwrap();

    assert!(y.is_finite());
    assert!((y - 0.05).abs() < 1e-6, "expected yield near 0.05, got {y}");
}

#[test]
fn yield_value_basis_point_rejects_zero_duration_cashflow() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let settle = Date::new(2, Month::June, 2025).unwrap();
    let leg: Vec<Arc<dyn CashFlow>> = vec![Arc::new(SimpleCashFlow::new(100.0, settle).unwrap())];
    let y = InterestRate::new(0.03, dc, Compounding::Compounded, Frequency::Annual).unwrap();

    let res = CashFlows::yield_value_basis_point(&leg, &y, true, settle, settle, settle);
    assert!(
        res.is_err(),
        "expected zero-duration cashflow to return an error instead of inf/NaN: {res:?}"
    );
}

#[test]
fn z_spread_uses_explicit_spread_day_counter() {
    let eval = Date::new(2, Month::January, 2025).unwrap();
    let maturity = Date::new(2, Month::January, 2028).unwrap();
    let curve_dc = DayCounter::new(Actual365Fixed::new());
    let spread_dc = DayCounter::new(Actual360::new());
    let cal = Calendar::new(Target::new());

    let schedule = MakeSchedule::new()
        .from(eval)
        .to(maturity)
        .with_calendar(cal)
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();

    let mut leg = FixedRateLeg::new(schedule)
        .with_notionals(vec![100.0])
        .with_coupon_rate(
            0.055,
            spread_dc.clone(),
            Compounding::Compounded,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();
    leg.push(Arc::new(Redemption::new(100.0, maturity).unwrap()));

    let curve = FlatForward::new(
        eval,
        0.03,
        curve_dc,
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();

    let true_spread: Real = 0.0125;
    let spreaded = BorrowedZeroSpreadedTermStructure::new(
        &curve,
        true_spread,
        Compounding::Compounded,
        Frequency::Annual,
    )
    .with_day_counter(spread_dc.clone());

    let target_npv = CashFlows::npv(&leg, &spreaded, false, Some(eval), Some(eval), eval).unwrap();

    let recovered = CashFlows::z_spread(
        &leg,
        target_npv,
        &curve,
        &spread_dc,
        Compounding::Compounded,
        Frequency::Annual,
        false,
        Some(eval),
        Some(eval),
        eval,
        1e-12,
        100,
        0.0,
    )
    .unwrap();

    assert!(
        (recovered - true_spread).abs() < 1e-10,
        "expected recovered z-spread {true_spread}, got {recovered}"
    );
}

#[test]
fn inflation_legs_implement_debug_and_npv_accepts_slice() {
    let cal = Calendar::new(NullCalendar::new());
    let start = Date::new(1, Month::January, 2025).unwrap();
    let end = Date::new(1, Month::January, 2027).unwrap();
    let schedule = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_calendar(cal.clone())
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();

    let lag = Period::new(3, TimeUnit::Months);
    let cpi_leg = CPILeg::new(
        schedule.clone(),
        Arc::new(UKRPI::new(None).into_zero_inflation()),
        Some(100.0),
        lag,
    );
    let yoy_leg = YoYInflationLeg::new(
        schedule,
        cal,
        Arc::new(YYUKRPI::new(None).into_yoy_inflation()),
        lag,
        CpiInterpolationType::Linear,
    );

    assert!(format!("{cpi_leg:?}").contains("CPILeg"));
    assert!(format!("{yoy_leg:?}").contains("YoYInflationLeg"));

    let curve = FlatForward::new(
        start,
        0.02,
        DayCounter::new(Actual365Fixed::new()),
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();
    let cfs: [Arc<dyn CashFlow>; 1] = [Arc::new(SimpleCashFlow::new(100.0, end).unwrap())];
    let npv = CashFlows::npv(&cfs[..], &curve, false, Some(start), Some(start), start).unwrap();
    assert!(npv > 90.0 && npv < 100.0);
}
