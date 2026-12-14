//! Port of QuantLib `test-suite/bondforward.cpp`.
//!
//! The bond's dirty price comes from a `DiscountingBondEngine` and is
//! handed to the forward.

use std::sync::Arc;

use rustingale_core::{Compounding, Position, Rate, Real};
use rustingale_engines::DiscountingBondEngine;
use rustingale_instruments::{
    BondForward, BondForwardResults, FixedRateBond, FixedRateBondTerms, Instrument, PricingEngine,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

struct CommonVars {
    today: Date,
    curve: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let today = date(7, Month::March, 2022);
        Self::on(today, 0.0004977)
    }

    fn on(today: Date, rate: Rate) -> Self {
        let curve: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(today, rate, DayCounter::new(Actual365Fixed::new())).unwrap(),
        );
        Self { today, curve }
    }
}

fn isda() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn build_bond(issue: Date, maturity: Date, coupon: Rate) -> FixedRateBond {
    let schedule = Schedule::new(
        issue,
        maturity,
        Period::from_frequency(Frequency::Annual).unwrap(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    FixedRateBond::new(FixedRateBondTerms::new(
        2,
        1.0e5,
        schedule,
        vec![coupon],
        isda(),
    ))
    .unwrap()
}

fn build_bond_forward(
    bond: &FixedRateBond,
    vars: &CommonVars,
    delivery: Date,
    position: Position,
) -> BondForward {
    BondForward::new(
        vars.curve.reference_date(),
        delivery,
        position,
        0.0,
        2,
        isda(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        bond.bond().clone(),
        Arc::clone(&vars.curve),
        Arc::clone(&vars.curve),
    )
    .unwrap()
}

/// The 2.5% August 2046 bond and its forward for delivery on 10 March
/// 2022, valued.
fn priced_forward(
    vars: &CommonVars,
    position: Position,
) -> (FixedRateBond, BondForward, BondForwardResults) {
    let bond = build_bond(
        date(15, Month::August, 2015),
        date(15, Month::August, 2046),
        0.025,
    );
    let bond_results = DiscountingBondEngine::new(Arc::clone(&vars.curve), vars.today)
        .calculate(&bond)
        .unwrap();
    let forward = build_bond_forward(&bond, vars, date(10, Month::March, 2022), position);
    let results = forward.calculate(&bond_results, vars.today).unwrap();
    (bond, forward, results)
}

#[test]
fn test_futures_price_replication() {
    let vars = CommonVars::new();
    let (_, forward, results) = priced_forward(&vars, Position::Long);
    let conversion_factor = 0.76871;
    let futures_price =
        forward.clean_forward_price(&results, vars.today).unwrap() / conversion_factor;
    let expected = 207.47;
    assert!(
        (futures_price - expected).abs() <= 1.0e-2,
        "unable to replicate bond futures price: calculated {futures_price}, expected {expected}"
    );
}

#[test]
fn test_clean_forward_price_replication() {
    let vars = CommonVars::new();
    let (bond, forward, results) = priced_forward(&vars, Position::Long);
    let clean = forward.clean_forward_price(&results, vars.today).unwrap();
    let delivery = date(10, Month::March, 2022);
    let expected = results.forward_value
        - bond
            .bond()
            .accrued_amount(Some(delivery), vars.today)
            .unwrap();
    assert!(
        (clean - expected).abs() <= 1.0e-2,
        "unable to replicate clean forward price: calculated {clean}, expected {expected}"
    );
}

#[test]
fn test_that_forward_value_is_equal_to_spot_value_if_no_income() {
    let vars = CommonVars::new();
    let (bond, _, results) = priced_forward(&vars, Position::Long);
    let bond_results = DiscountingBondEngine::new(Arc::clone(&vars.curve), vars.today)
        .calculate(&bond)
        .unwrap();
    let dirty = bond.bond().dirty_price(&bond_results, vars.today).unwrap();
    assert!(
        (results.forward_value - dirty).abs() <= 1.0e-2,
        "unable to match the dirty price: bond forward {}, underlying bond {dirty}",
        results.forward_value
    );
}

// ---------------------------------------------------------------------------
// Rust-only checks.

#[test]
fn test_forward_value_and_payoff() {
    let vars = CommonVars::new();
    let (_, forward, results) = priced_forward(&vars, Position::Long);
    let delivery = date(10, Month::March, 2022);
    let discount = vars.curve.discount(delivery, false).unwrap();
    // no coupon before delivery: the forward is the spot carried at the
    // discount rate
    assert_eq!(results.spot_income, 0.0);
    assert!((results.forward_value - results.spot_value / discount).abs() < 1e-12);
    // a zero strike: the long is worth the spot, the short its opposite
    assert!((results.value - results.spot_value).abs() < 1e-10);
    let (bond, _, _) = priced_forward(&vars, Position::Short);
    let bond_results = DiscountingBondEngine::new(Arc::clone(&vars.curve), vars.today)
        .calculate(&bond)
        .unwrap();
    let strike = 150.0;
    let short = BondForward::new(
        vars.today,
        delivery,
        Position::Short,
        strike,
        2,
        isda(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        bond.bond().clone(),
        Arc::clone(&vars.curve),
        Arc::clone(&vars.curve),
    )
    .unwrap()
    .calculate(&bond_results, vars.today)
    .unwrap();
    assert!((short.value - (strike - short.forward_value) * discount).abs() < 1e-10);
    assert!(!forward.is_expired(vars.today).unwrap());
    // delivery on or before settlement (9 March) has expired
    assert!(forward.is_expired(date(8, Month::March, 2022)).unwrap());
    assert!(!forward.is_expired(date(7, Month::March, 2022)).unwrap());
    let err = BondForward::new(
        vars.today,
        delivery,
        Position::Long,
        -1.0,
        2,
        isda(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        bond.bond().clone(),
        Arc::clone(&vars.curve),
        Arc::clone(&vars.curve),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(err.contains("negative strike given"), "{err}");
}

#[test]
fn test_income_and_implied_yield() {
    // a 100-notional bond with a coupon on 15 August 2022, delivered in
    // November: the income is the coupon discounted on the income curve
    let today = date(7, Month::March, 2022);
    let vars = CommonVars::on(today, 0.02);
    let schedule = Schedule::new(
        date(15, Month::August, 2015),
        date(15, Month::August, 2046),
        Period::from_frequency(Frequency::Annual).unwrap(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    let bond = FixedRateBond::new(FixedRateBondTerms::new(
        2,
        100.0,
        schedule,
        vec![0.025],
        isda(),
    ))
    .unwrap();
    let delivery = date(15, Month::November, 2022);
    let income_curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.01, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let forward = BondForward::new(
        today,
        delivery,
        Position::Long,
        0.0,
        2,
        isda(),
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        bond.bond().clone(),
        Arc::clone(&vars.curve),
        Arc::clone(&income_curve),
    )
    .unwrap();
    let coupon_date = date(15, Month::August, 2022);
    // 364 days of accrual from Monday 16 August 2021
    let coupon = bond
        .bond()
        .cashflows()
        .iter()
        .find(|cf| cf.date() == coupon_date)
        .unwrap();
    let amount = coupon.amount(today).unwrap();
    assert!((amount - 2.5 * 364.0 / 365.0).abs() < 1e-12, "{amount}");
    let expected_income = amount * income_curve.discount(coupon_date, false).unwrap();
    let income = forward.spot_income(today).unwrap();
    assert!(
        (income - expected_income).abs() < 1e-12,
        "{income} vs {expected_income}"
    );
    // settled after the coupon, there is none left before delivery
    assert_eq!(
        forward.spot_income(date(16, Month::August, 2022)).unwrap(),
        0.0
    );
    // the implied yield reproduces the discount rate of the forward
    let bond_results = DiscountingBondEngine::new(Arc::clone(&vars.curve), today)
        .calculate(&bond)
        .unwrap();
    let results = forward.calculate(&bond_results, today).unwrap();
    let discount = vars.curve.discount(delivery, false).unwrap();
    assert!((results.forward_value - (results.spot_value - income) / discount).abs() < 1e-10);
    let settlement = forward.settlement_date(today).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let y = forward
        .implied_yield(
            results.spot_value,
            results.forward_value,
            settlement,
            Compounding::Continuous,
            &dc,
            today,
        )
        .unwrap();
    let t = dc.year_fraction(settlement, delivery);
    let expected: Real = (results.forward_value / (results.spot_value - income)).ln() / t;
    assert!(
        (y.rate() - expected).abs() < 1e-12,
        "{} vs {expected}",
        y.rate()
    );
    assert!(forward.clean_forward_price(&results, today).unwrap() < results.forward_value);
}

#[test]
fn test_delivery_and_settlement_dates() {
    let vars = CommonVars::new();
    let bond = build_bond(
        date(15, Month::August, 2015),
        date(15, Month::August, 2046),
        0.025,
    );
    let make = |value_date: Date, delivery: Date| {
        BondForward::new(
            value_date,
            delivery,
            Position::Long,
            0.0,
            2,
            isda(),
            Calendar::new(Target::new()),
            BusinessDayConvention::Following,
            bond.bond().clone(),
            Arc::clone(&vars.curve),
            Arc::clone(&vars.curve),
        )
        .unwrap()
    };
    // a Saturday delivery moves to Monday
    let forward = make(vars.today, date(12, Month::March, 2022));
    assert_eq!(forward.maturity_date(), date(14, Month::March, 2022));
    // settlement is two business days out, but never before the value date
    assert_eq!(
        forward.settlement_date(vars.today).unwrap(),
        date(9, Month::March, 2022)
    );
    let later = make(date(1, Month::April, 2022), date(1, Month::June, 2022));
    assert_eq!(
        later.settlement_date(vars.today).unwrap(),
        date(1, Month::April, 2022)
    );
    // a coupon paid on the settlement date is not income: settling on
    // Monday 15 August 2022 from Thursday the 11th
    let across = make(vars.today, date(1, Month::December, 2022));
    assert!(across.spot_income(date(10, Month::August, 2022)).unwrap() > 0.0);
    assert_eq!(
        across
            .settlement_date(date(11, Month::August, 2022))
            .unwrap(),
        date(15, Month::August, 2022)
    );
    assert_eq!(
        across.spot_income(date(11, Month::August, 2022)).unwrap(),
        0.0
    );
}
