//! Port of QuantLib `test-suite/callablebonds.cpp`.
//!
//! Cases that C++ runs on the current date run here on 15 March 2024.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real, SimpleQuote, Volatility};
use rustingale_engines::DiscountingBondEngine;
use rustingale_experimental::{
    BlackCallableBondEngine, CallableBond, CallableBondArguments, CallableBondConstantVolatility,
    CallableBondVolatilityStructure, SpreadConvention, TreeCallableBondEngine,
};
use rustingale_instruments::{
    Bond, BondPrice, BondResults, Callability, CallabilityType, ExCoupon, FixedRateBond,
    FixedRateBondTerms, PricingEngine, YieldSolverOptions, ZeroCouponBond,
};
use rustingale_models::{BlackKarasinski, G2, HullWhite};
use rustingale_termstructures::yields::FlatForward;
use rustingale_termstructures::{VolatilityTermStructure, YieldTermStructure};
use rustingale_time::calendars::{NullCalendar, Target, UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeGrid, TimeUnit,
};

const MODIFIED_FOLLOWING: BusinessDayConvention = BusinessDayConvention::ModifiedFollowing;
const CALL: CallabilityType = CallabilityType::Call;
const PUT: CallabilityType = CallabilityType::Put;

type Curve = Arc<dyn YieldTermStructure>;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn days(n: i32) -> Period {
    Period::new(n, TimeUnit::Days)
}

fn thirty360() -> DayCounter {
    Thirty360::new(Thirty360Convention::BondBasis).into()
}

fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs expected {expected} (tolerance {tolerance})"
    );
}

fn flat(reference_date: Date, rate: Rate) -> Curve {
    Arc::new(FlatForward::continuous(reference_date, rate, Actual365Fixed::new().into()).unwrap())
}

fn clean(price: Real, kind: CallabilityType, on: Date) -> Callability {
    Callability::new(BondPrice::clean(price), kind, on)
}

/// C++'s `Globals`, with curves starting `curve_lag` business days after
/// `today`.
struct Globals {
    today: Date,
    calendar: Calendar,
    settlement: Date,
}

impl Globals {
    fn new(today: Date, curve_lag: i32) -> Self {
        let calendar: Calendar = Target::new().into();
        let settlement = calendar
            .advance_period(
                today,
                days(curve_lag),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        Self {
            today,
            calendar,
            settlement,
        }
    }

    fn current() -> Self {
        Self::new(date(15, Month::March, 2024), 2)
    }

    fn years_after_issue(&self, n: i32) -> Date {
        self.calendar
            .advance_period(
                self.issue_date(),
                Period::new(n, TimeUnit::Years),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    }

    fn issue_date(&self) -> Date {
        self.calendar
            .adjust(self.today - 100, BusinessDayConvention::Following)
    }

    fn maturity_date(&self) -> Date {
        self.years_after_issue(10)
    }

    fn even_years(&self, price: Real, kind: CallabilityType) -> Vec<Callability> {
        [2, 4, 6, 8]
            .map(|n| clean(price, kind, self.years_after_issue(n)))
            .to_vec()
    }

    fn odd_years(&self, price: Real, kind: CallabilityType) -> Vec<Callability> {
        [1, 3, 5, 7, 9]
            .map(|n| clean(price, kind, self.years_after_issue(n)))
            .to_vec()
    }

    fn curve(&self, rate: Rate) -> Curve {
        flat(self.settlement, rate)
    }

    fn schedule(&self) -> Schedule {
        MakeSchedule::new()
            .from(self.issue_date())
            .to(self.maturity_date())
            .with_calendar(self.calendar.clone())
            .with_frequency(Frequency::Semiannual)
            .unwrap()
            .with_convention(MODIFIED_FOLLOWING)
            .with_rule(DateGenerationRule::Backward)
            .build()
            .unwrap()
    }

    fn zero_coupon(&self, face: Real) -> ZeroCouponBond {
        ZeroCouponBond::new(
            3,
            self.calendar.clone(),
            face,
            self.maturity_date(),
            MODIFIED_FOLLOWING,
            100.0,
            Some(self.issue_date()),
        )
        .unwrap()
    }

    fn callable_zero(&self, face: Real, callability: Vec<Callability>) -> CallableBond {
        CallableBond::zero_coupon(&self.zero_coupon(face), thirty360(), callability).unwrap()
    }

    fn fixed_rate(&self, face: Real, coupon: Rate) -> FixedRateBond {
        FixedRateBond::new(FixedRateBondTerms {
            payment_convention: MODIFIED_FOLLOWING,
            issue_date: Some(self.issue_date()),
            ..FixedRateBondTerms::new(3, face, self.schedule(), vec![coupon], thirty360())
        })
        .unwrap()
    }

    fn callable(&self, face: Real, coupon: Rate, callability: Vec<Callability>) -> CallableBond {
        CallableBond::fixed_rate(&self.fixed_rate(face, coupon), callability).unwrap()
    }

    fn tree(&self, curve: &Curve) -> TreeCallableBondEngine {
        let model = HullWhite::with_defaults(Arc::clone(curve)).unwrap();
        TreeCallableBondEngine::new(Arc::new(model), 240, self.today)
    }

    fn black(&self, curve: &Curve, volatility: Volatility) -> BlackCallableBondEngine {
        BlackCallableBondEngine::with_constant_volatility(
            Arc::new(SimpleQuote::new(volatility)),
            Arc::clone(curve),
            self.today,
        )
    }

    fn clean_price<I, E>(&self, engine: &E, bond: &I) -> Real
    where
        I: AsRef<Bond>,
        E: PricingEngine<I, Results = BondResults>,
    {
        bond.as_ref()
            .clean_price(&engine.calculate(bond).unwrap(), self.today)
            .unwrap()
    }
}

/// `testInterplay`.
#[test]
fn an_earlier_exercise_prevents_a_later_one() {
    let vars = Globals::current();
    let curve = vars.curve(0.03);
    let engine = vars.tree(&curve);
    let [y4, y6, y8] = [4, 6, 8].map(|n| vars.years_after_issue(n));
    let cases = [
        vec![clean(100.0, CALL, y4), clean(1000.0, PUT, y6)],
        vec![
            clean(100.0, CALL, y4),
            clean(1000.0, PUT, y6),
            clean(100.0, CALL, y8),
        ],
        vec![clean(100.0, PUT, y4), clean(10.0, CALL, y6)],
        vec![
            clean(100.0, PUT, y4),
            clean(10.0, CALL, y6),
            clean(100.0, PUT, y8),
        ],
    ];
    for callability in cases {
        let bond = vars.callable_zero(100.0, callability);
        let settlement = bond.bond().settlement_date(vars.today).unwrap();
        let expected =
            100.0 * curve.discount(y4, false).unwrap() / curve.discount(settlement, false).unwrap();
        let results = engine.calculate(&bond).unwrap();
        assert_close(results.settlement_value, expected, 1.0e-2);
    }
}

/// `testConsistency`.
#[test]
fn calls_cheapen_a_bond_and_puts_make_it_dearer() {
    let vars = Globals::current();
    let curve = vars.curve(0.032);
    let engine = vars.tree(&curve);
    let plain = vars.clean_price(
        &DiscountingBondEngine::new(Arc::clone(&curve), vars.today),
        &vars.fixed_rate(100.0, 0.05),
    );
    let callable = vars.callable(100.0, 0.05, vars.even_years(110.0, CALL));
    let puttable = vars.callable(100.0, 0.05, vars.odd_years(90.0, PUT));
    assert!(vars.clean_price(&engine, &callable) < plain);
    assert!(vars.clean_price(&engine, &puttable) > plain);
}

/// In place of `testObservability`, which checks observer notification: an
/// engine on another curve gives another value.
#[test]
fn the_value_follows_the_curve() {
    let vars = Globals::current();
    let mut callability = vars.even_years(110.0, CALL);
    callability.extend(vars.odd_years(90.0, PUT));
    let bond = vars.callable_zero(100.0, callability);
    let value = |rate| vars.tree(&vars.curve(rate)).calculate(&bond).unwrap().value;
    assert!(value(0.03) > value(0.04));
}

/// `testDegenerate`.
#[test]
fn bonds_that_are_never_called_are_plain_bonds() {
    let vars = Globals::current();
    let curve = vars.curve(0.034);
    let tree = vars.tree(&curve);
    let discounting = DiscountingBondEngine::new(Arc::clone(&curve), vars.today);
    let zero = vars.clean_price(&discounting, &vars.zero_coupon(100.0));
    let fixed = vars.clean_price(&discounting, &vars.fixed_rate(100.0, 0.05));
    let mut unreachable = vars.even_years(10000.0, CALL);
    unreachable.extend(vars.odd_years(0.0, PUT));
    for callability in [Vec::new(), unreachable] {
        let bond = vars.callable_zero(100.0, callability.clone());
        assert_close(vars.clean_price(&tree, &bond), zero, 1.0e-4);
        let bond = vars.callable(100.0, 0.05, callability);
        assert_close(vars.clean_price(&tree, &bond), fixed, 1.0e-4);
    }
}

/// `testCached`.
#[test]
fn prices_match_cached_values() {
    let vars = Globals::new(date(3, Month::June, 2004), 3);
    let curve = vars.curve(0.032);
    let engine = vars.tree(&curve);
    let calls = vars.even_years(110.0, CALL);
    let puts = vars.odd_years(100.0, PUT);
    let both = [calls.clone(), puts.clone()].concat();
    for (callability, expected) in [
        (calls, 110.609_754_77),
        (puts, 115.165_593_62),
        (both, 110.975_096_25),
    ] {
        let bond = vars.callable(10000.0, 0.05, callability);
        assert_close(vars.clean_price(&engine, &bond), expected, 1.0e-8);
    }
}

/// `testSnappingExerciseDate2ClosestCouponDate`.
#[test]
fn exercises_are_snapped_to_the_next_coupon() {
    let today = date(18, Month::May, 2021);
    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::FederalReserve).into();
    let day_counter: DayCounter = Thirty360::new(Thirty360Convention::USA).into();
    let curve = flat(today, 0.02);
    let issue_date = date(20, Month::May, 2021) - 2 * 366;
    let schedule = MakeSchedule::new()
        .from(issue_date)
        .to(date(14, Month::February, 2026))
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(false)
        .build()
        .unwrap();
    let bond = |schedule: Schedule| {
        FixedRateBond::new(FixedRateBondTerms {
            issue_date: Some(issue_date),
            ..FixedRateBondTerms::new(2, 100.0, schedule, vec![0.05], day_counter.clone())
        })
        .unwrap()
    };
    let model = HullWhite::new(Arc::clone(&curve), 1.0e-12, 0.003).unwrap();
    let tree = TreeCallableBondEngine::new(Arc::new(model), 40, today);
    let discounting = DiscountingBondEngine::new(Arc::clone(&curve), today);
    let convention = SpreadConvention {
        day_counter: day_counter.clone(),
        compounding: Compounding::Continuous,
        frequency: Frequency::Semiannual,
    };

    let mut previous_oas = 0.0266;
    let mut checked = 0;
    for i in -10..11 {
        let call_date = date(14, Month::February, 2022) + i;
        if !calendar.is_business_day(call_date) {
            continue;
        }
        let call = clean(100.0, CALL, call_date);
        let callable = CallableBond::fixed_rate(&bond(schedule.clone()), vec![call]).unwrap();
        let results = tree.calculate(&callable).unwrap();
        let called = bond(schedule.until(call_date).unwrap());
        let expected = discounting.calculate(&called).unwrap().value;
        assert_close(results.value, expected, 1.0e-10);

        let price = callable.bond().clean_price(&results, today).unwrap() - 2.0;
        let oas = tree
            .oas(
                &callable,
                price,
                &convention,
                None,
                YieldSolverOptions::z_spread(),
            )
            .unwrap();
        assert!(
            previous_oas - oas >= 0.00005,
            "{call_date}: {oas} after {previous_oas}"
        );
        previous_oas = oas;
        checked += 1;
    }
    assert!(checked > 10);
}

/// `testUnexercisableCallability`.
#[test]
fn an_unexercisable_callability_leaves_the_price_alone() {
    let vars = Globals::new(date(3, Month::June, 2004), 3);
    let curve = vars.curve(0.032);
    let engine = vars.tree(&curve);
    let price = |callability| vars.clean_price(&engine, &vars.callable(10000.0, 0.05, callability));
    let coupon_date = vars.schedule().date(8).unwrap();
    for (kind, strike, unreachable) in [(CALL, 100.0, 200.0), (PUT, 110.0, 0.0)] {
        let on_coupon_date = clean(strike, kind, coupon_date);
        let expected = price(vec![on_coupon_date]);
        for early in 1..=7 {
            let idle = Callability::new(BondPrice::dirty(unreachable), kind, coupon_date - early);
            assert_close(price(vec![idle, on_coupon_date]), expected, 1.0e-10);
        }
    }
}

/// `testBlackEngine`.
#[test]
fn the_black_engine_matches_a_cached_value() {
    let vars = Globals::new(date(20, Month::September, 2022), 3);
    let curve = vars.curve(0.03);
    let bond = vars.callable_zero(10000.0, vec![clean(100.0, CALL, vars.years_after_issue(4))]);
    let price = vars.clean_price(&vars.black(&curve, 0.3), &bond);
    assert_close(price, 74.545_215_78, 1.0e-4);
}

/// `testImpliedVol`.
#[test]
fn implied_volatilities_reproduce_the_price() {
    let vars = Globals::current();
    let curve = vars.curve(0.03);
    let call = clean(100.0, CALL, vars.schedule().date(8).unwrap());
    let bond = vars.callable(10000.0, 0.01, vec![call]);
    for target in [BondPrice::dirty(78.5), BondPrice::clean(78.5)] {
        let volatility = bond
            .implied_volatility(target, &curve, vars.today, 1.0e-8, 200, 1.0e-4, 1.0)
            .unwrap();
        let results = vars.black(&curve, volatility).calculate(&bond).unwrap();
        let price = if target == BondPrice::dirty(78.5) {
            bond.bond().dirty_price(&results, vars.today)
        } else {
            bond.bond().clean_price(&results, vars.today)
        };
        assert_close(price.unwrap(), 78.5, 1.0e-4);
    }
}

/// `testBlackEngineDeepInTheMoney`.
#[test]
fn a_deep_in_the_money_call_leaves_the_call_price() {
    let vars = Globals::new(date(20, Month::September, 2022), 3);
    let curve = vars.curve(0.05);
    let call_date = vars.schedule().date(6).unwrap();
    let bond = vars.callable(10000.0, 0.0, vec![clean(50.0, CALL, call_date)]);
    let settlement = bond.bond().settlement_date(vars.today).unwrap();
    let expected = 50.0 * curve.discount(call_date, false).unwrap()
        / curve.discount(settlement, false).unwrap();
    let price = vars.clean_price(&vars.black(&curve, 1.0e-10), &bond);
    assert_close(price, expected, 1.0e-8);
}

/// `testCallableFixedRateBondWithArbitrarySchedule`.
#[test]
fn arbitrary_schedules_are_priced() {
    let vars = Globals::new(date(10, Month::January, 2020), 2);
    let dates = vec![
        date(20, Month::February, 2020),
        date(15, Month::August, 2020),
        date(25, Month::September, 2021),
        date(27, Month::January, 2022),
    ];
    let call = clean(100.0, CALL, dates[2]);
    let schedule = Schedule::from_dates(
        dates,
        vars.calendar.clone(),
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();
    let bond = FixedRateBond::new(FixedRateBondTerms {
        payment_convention: MODIFIED_FOLLOWING,
        issue_date: Some(vars.issue_date()),
        ..FixedRateBondTerms::new(2, 100.0, schedule, vec![0.06], Actual365Fixed::new().into())
    })
    .unwrap();
    let bond = CallableBond::fixed_rate(&bond, vec![call]).unwrap();
    assert_eq!(bond.frequency(), Frequency::NoFrequency);
    let price = vars.clean_price(&vars.tree(&vars.curve(0.03)), &bond);
    assert!(price > 100.0 && price < 106.0, "{price}");
}

/// `testCallableBondOasWithDifferentNotinals`.
#[test]
fn spreads_do_not_depend_on_the_notional() {
    let vars = Globals::new(date(10, Month::January, 2020), 2);
    let engine = vars.tree(&vars.curve(0.03));
    let schedule = vars.schedule();
    let n = schedule.len();
    let callability: Vec<_> = (n - 5..=n - 2)
        .map(|i| clean(100.0, CALL, schedule.date(i).unwrap()))
        .collect();
    let [large, small] = [100.0, 25.0].map(|face| {
        let bond = FixedRateBond::new(FixedRateBondTerms {
            payment_convention: MODIFIED_FOLLOWING,
            issue_date: Some(vars.issue_date()),
            ..FixedRateBondTerms::new(
                2,
                face,
                schedule.clone(),
                vec![0.055],
                Actual365Fixed::new().into(),
            )
        })
        .unwrap();
        CallableBond::fixed_rate(&bond, callability.clone()).unwrap()
    });
    let convention = SpreadConvention {
        day_counter: Actual365Fixed::new().into(),
        compounding: Compounding::Compounded,
        frequency: Frequency::Semiannual,
    };
    let oas = |bond| {
        engine
            .oas(
                bond,
                96.0,
                &convention,
                None,
                YieldSolverOptions::z_spread(),
            )
            .unwrap()
    };
    assert_eq!(oas(&large).to_bits(), oas(&small).to_bits());
    let price = |bond| {
        engine
            .clean_price_oas(bond, 0.03, &convention, None)
            .unwrap()
    };
    assert_eq!(price(&large).to_bits(), price(&small).to_bits());
    // not in QuantLib's suite: the two are inverse
    let repriced = engine
        .clean_price_oas(&large, oas(&large), &convention, None)
        .unwrap();
    assert_close(repriced, 96.0, 1.0e-7);
}

/// `testOasContinuityThroughExCouponWindow`.
#[test]
fn spreads_are_continuous_through_the_ex_coupon_period() {
    let today = date(31, Month::January, 2024);
    let day_counter = thirty360();
    let schedule = MakeSchedule::new()
        .from(today)
        .to(date(31, Month::January, 2029))
        .with_frequency(Frequency::Quarterly)
        .unwrap()
        .with_calendar(UnitedStates::new(UnitedStatesMarket::NYSE))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(true)
        .build()
        .unwrap();
    let first_payment = schedule.date(1).unwrap();
    let bond = FixedRateBond::new(FixedRateBondTerms {
        payment_convention: BusinessDayConvention::Unadjusted,
        issue_date: Some(today),
        ex_coupon: Some(ExCoupon::new(days(14)).with_calendar(NullCalendar::new().into())),
        ..FixedRateBondTerms::new(0, 100.0, schedule, vec![0.06], day_counter.clone())
    })
    .unwrap();
    let curve: Curve = Arc::new(FlatForward::continuous(today, 0.04, day_counter.clone()).unwrap());
    let model = HullWhite::with_defaults(curve).unwrap();
    let engine = TreeCallableBondEngine::new(Arc::new(model), 100, today);
    let convention = SpreadConvention {
        day_counter,
        compounding: Compounding::Compounded,
        frequency: Frequency::Quarterly,
    };
    let spreads: Vec<Real> = (-21..=7)
        .map(|i| {
            let call = clean(100.0, CALL, first_payment + i);
            let bond = CallableBond::fixed_rate(&bond, vec![call]).unwrap();
            let options = YieldSolverOptions::z_spread();
            engine
                .oas(&bond, 100.0, &convention, None, options)
                .unwrap()
        })
        .collect();
    let max = spreads.iter().copied().fold(Real::MIN, Real::max);
    let min = spreads.iter().copied().fold(Real::MAX, Real::min);
    assert!((max - min) * 1.0e4 <= 50.0, "{min} to {max}");
}

/// `testEffectiveDurationAndConvexity`.
#[test]
fn durations_and_convexities_are_relative_to_the_dirty_price() {
    let today = date(30, Month::November, 2023);
    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    let day_counter: DayCounter = Thirty360::new(Thirty360Convention::ISDA).into();
    let (effective, maturity) = (date(20, Month::May, 2021), date(1, Month::June, 2029));
    let schedule = MakeSchedule::new()
        .from(effective)
        .to(maturity)
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .end_of_month(true)
        .with_first_date(date(1, Month::December, 2021))
        .build()
        .unwrap();
    let callability = [
        (102.438, 2024),
        (101.219, 2025),
        (100.0, 2026),
        (100.0, 2029),
    ]
    .map(|(price, year)| clean(price, CALL, date(1, Month::June, year)));
    let bond = FixedRateBond::new(FixedRateBondTerms {
        payment_convention: BusinessDayConvention::Unadjusted,
        issue_date: Some(effective),
        ..FixedRateBondTerms::new(2, 100.0, schedule, vec![0.04875], day_counter.clone())
    })
    .unwrap();
    let bond = CallableBond::fixed_rate(&bond, callability.to_vec()).unwrap();
    let curve: Curve = Arc::new(
        FlatForward::from_settlement_days(
            today,
            2,
            calendar,
            0.05,
            day_counter.clone(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    );
    let model = HullWhite::new(curve, 0.03, 0.012).unwrap();
    let steps = usize::try_from((maturity - today) / 30).unwrap();
    let engine = TreeCallableBondEngine::new(Arc::new(model), steps, today);
    let convention = SpreadConvention {
        day_counter,
        compounding: Compounding::Compounded,
        frequency: Frequency::Semiannual,
    };
    let options = YieldSolverOptions::z_spread();
    let oas = engine
        .oas(&bond, 70.926, &convention, Some(today), options)
        .unwrap();
    let shift = 0.001;
    let duration = engine
        .effective_duration(&bond, oas, &convention, shift)
        .unwrap();
    let convexity = engine
        .effective_convexity(&bond, oas, &convention, shift)
        .unwrap();

    let accrued = bond.bond().accrued_amount(Some(today), today).unwrap();
    let dirty = |spread| {
        engine
            .clean_price_oas(&bond, spread, &convention, Some(today))
            .unwrap()
            + accrued
    };
    let [down, mid, up] = [oas - shift, oas, oas + shift].map(dirty);
    let expected = (down - up) / (2.0 * mid * shift);
    assert_close(duration, expected, 1.0e-6 * expected);
    let expected = (down + up - 2.0 * mid) / (mid * shift * shift);
    assert_close(convexity, expected, 1.0e-6 * expected);
    let relative_to_clean = (down - up) / (2.0 * (mid - accrued) * shift);
    assert!((duration - relative_to_clean).abs() > 0.01);
}

// Not in QuantLib's suite.

/// The bond of the C++ 1.44 runs below: 5% semiannual, June 2019 to June
/// 2029, seen on `today` (20 September 2022 unless said otherwise).
struct Seasoned {
    today: Date,
}

impl Seasoned {
    fn new() -> Self {
        Self {
            today: date(20, Month::September, 2022),
        }
    }

    fn bond(ex_coupon_days: Option<i32>, callability: Vec<Callability>) -> CallableBond {
        let issue_date = date(14, Month::June, 2019);
        let schedule = MakeSchedule::new()
            .from(issue_date)
            .to(date(14, Month::June, 2029))
            .with_calendar(Target::new())
            .with_frequency(Frequency::Semiannual)
            .unwrap()
            .with_convention(MODIFIED_FOLLOWING)
            .with_rule(DateGenerationRule::Backward)
            .build()
            .unwrap();
        let bond = FixedRateBond::new(FixedRateBondTerms {
            payment_convention: MODIFIED_FOLLOWING,
            issue_date: Some(issue_date),
            ex_coupon: ex_coupon_days
                .map(|n| ExCoupon::new(days(n)).with_calendar(NullCalendar::new().into())),
            ..FixedRateBondTerms::new(3, 1000.0, schedule, vec![0.05], thirty360())
        })
        .unwrap();
        CallableBond::fixed_rate(&bond, callability).unwrap()
    }

    fn callability() -> Vec<Callability> {
        vec![
            clean(103.0, CALL, date(14, Month::June, 2024)),
            clean(102.0, CALL, date(10, Month::December, 2025)),
            clean(95.0, PUT, date(3, Month::March, 2027)),
            Callability::new(BondPrice::dirty(101.0), CALL, date(14, Month::June, 2028)),
        ]
    }

    fn curve(&self) -> Curve {
        flat(self.today, 0.03)
    }

    fn settlement(&self) -> Date {
        Self::bond(None, Vec::new())
            .bond()
            .settlement_date(self.today)
            .unwrap()
    }

    fn hull_white(&self) -> TreeCallableBondEngine {
        let model = HullWhite::new(self.curve(), 0.05, 0.012).unwrap();
        TreeCallableBondEngine::new(Arc::new(model), 100, self.today)
    }

    fn black(&self, curve: Curve, volatility: Volatility) -> BlackCallableBondEngine {
        BlackCallableBondEngine::with_constant_volatility(
            Arc::new(SimpleQuote::new(volatility)),
            curve,
            self.today,
        )
    }
}

fn semiannual_spread() -> SpreadConvention {
    SpreadConvention {
        day_counter: thirty360(),
        compounding: Compounding::Compounded,
        frequency: Frequency::Semiannual,
    }
}

/// Values from C++ 1.44.
#[test]
fn tree_values_and_spreads_match_cpp() {
    let data = Seasoned::new();
    let engine = data.hull_white();
    let convention = semiannual_spread();
    let called = [
        1_066.497_723_094,
        1_066.760_727_559_186,
        0.021_149_870_334_615_35,
        102.218_447_889_449_6,
        3.139_790_956_429_52,
        15.108_213_100_142_7,
    ];
    let plain = [
        1_132.839_002_291_448,
        1_133.118_366_897_193,
        0.023_232_741_854_213_31,
        105.654_497_961_055,
        5.648_489_281_963_283,
        38.070_664_681_326_38,
    ];
    for (bond, expected) in [
        (Seasoned::bond(None, Seasoned::callability()), called),
        (Seasoned::bond(Some(14), Seasoned::callability()), called),
        (Seasoned::bond(None, Vec::new()), plain),
    ] {
        let results = engine.calculate(&bond).unwrap();
        let options = YieldSolverOptions::z_spread();
        let actual = [
            results.value,
            results.settlement_value,
            engine.oas(&bond, 98.0, &convention, None, options).unwrap(),
            engine
                .clean_price_oas(&bond, 0.01, &convention, None)
                .unwrap(),
            engine
                .effective_duration(&bond, 0.01, &convention, 2.0e-4)
                .unwrap(),
            engine
                .effective_convexity(&bond, 0.01, &convention, 2.0e-4)
                .unwrap(),
        ];
        let tolerances = [1.0e-9, 1.0e-9, 1.0e-10, 1.0e-10, 1.0e-8, 1.0e-4];
        for ((actual, expected), tolerance) in actual.into_iter().zip(expected).zip(tolerances) {
            assert_close(actual, expected, tolerance);
        }
    }
}

/// C++ 1.44 reads the types of the exercises off by one once the first has
/// expired: an expired put turns the first call into a put (1079.97), and
/// an expired call the put into a call (1046.09).
#[test]
fn expired_exercises_do_not_matter() {
    let data = Seasoned::new();
    let engine = data.hull_white();
    for kind in [PUT, CALL] {
        let mut callability = vec![clean(90.0, kind, date(14, Month::June, 2021))];
        callability.extend(Seasoned::callability());
        let bond = Seasoned::bond(None, callability);
        let results = engine.calculate(&bond).unwrap();
        assert_close(results.value, 1_066.497_723_094, 1.0e-9);
        let args = CallableBondArguments::new(&bond, data.today).unwrap();
        let types: Vec<_> = args
            .callability
            .iter()
            .map(|c| c.callability_type)
            .collect();
        assert_eq!(types, [CALL, CALL, PUT, CALL]);
    }
}

/// Values from C++ 1.44, with the curve at the settlement date.
#[test]
fn black_values_match_cpp() {
    let data = Seasoned::new();
    let curve = flat(data.settlement(), 0.03);
    let call = clean(101.0, CALL, date(14, Month::June, 2025));
    let put = clean(101.0, PUT, date(1, Month::April, 2025));
    let engine = data.black(Arc::clone(&curve), 0.2);
    for (exercise, expected) in [(call, 1_073.582_099_850_172), (put, 1_133.671_655_742_728)] {
        let results = engine
            .calculate(&Seasoned::bond(None, vec![exercise]))
            .unwrap();
        assert_close(results.value, expected, 1.0e-7);
        assert_close(results.settlement_value, expected, 1.0e-7);
    }
    let volatility = Seasoned::bond(None, vec![call])
        .implied_volatility(
            BondPrice::clean(104.0),
            &curve,
            data.today,
            1.0e-10,
            200,
            1.0e-4,
            1.0,
        )
        .unwrap();
    assert_close(volatility, 0.628_972_583_279_962_7, 1.0e-8);
}

/// A bond sure to be called pays its coupons until the call, and the call
/// price. C++ 1.44 misses both values: it forgets the discounting between
/// the curve's date and settlement (575.38 instead of 575.75 for the first), and adds back a
/// coupon trading ex that the buyer does not receive.
#[test]
fn a_bond_sure_to_be_called_is_worth_its_payments_until_then() {
    let call_date = date(14, Month::June, 2025);
    for (today, ex_coupon_days) in [
        (date(20, Month::September, 2022), None),
        (date(2, Month::December, 2022), None),
        (date(2, Month::December, 2022), Some(14)),
    ] {
        let data = Seasoned { today };
        let bond = Seasoned::bond(ex_coupon_days, vec![clean(50.0, CALL, call_date)]);
        let settlement = data.settlement();
        let args = CallableBondArguments::new(&bond, today).unwrap();
        for curve in [flat(today, 0.05), flat(settlement, 0.05)] {
            let discount = |d| curve.discount(d, false).unwrap();
            let coupons: Real = args
                .coupon_dates
                .iter()
                .zip(&args.coupon_amounts)
                .filter(|(d, _)| **d <= call_date)
                .map(|(&d, amount)| amount * discount(d))
                .sum();
            let strike = args.callability[0].price * 10.0;
            let expected = (coupons + strike * discount(call_date)) / discount(settlement);
            let results = data
                .black(Arc::clone(&curve), 1.0e-10)
                .calculate(&bond)
                .unwrap();
            assert_close(results.settlement_value, expected, 1.0e-8);
        }
        // the next coupon trades ex and is not received
        if ex_coupon_days.is_some() {
            assert!(args.coupon_dates[0] > date(1, Month::June, 2023));
        }
    }
}

/// The values on other models come from C++ 1.44, which has no spreads on
/// the two-factor tree; without exercises a spread is extra discounting.
#[test]
fn other_models_are_supported() {
    let data = Seasoned::new();
    let bond = Seasoned::bond(None, Seasoned::callability());
    let black_karasinski = BlackKarasinski::new(data.curve(), 0.1, 0.15).unwrap();
    let engine = TreeCallableBondEngine::new(Arc::new(black_karasinski), 60, data.today);
    let value = engine.calculate(&bond).unwrap().value;
    assert_close(value, 1_074.663_364_193_043, 1.0e-5);
    let price = engine
        .clean_price_oas(&bond, 0.01, &semiannual_spread(), None)
        .unwrap();
    assert_close(price, 103.894_814_643_807_5, 1.0e-5);

    let g2 = G2::with_defaults(data.curve()).unwrap();
    let engine =
        TreeCallableBondEngine::with_term_structure(Arc::new(g2), 60, data.curve(), data.today);
    let value = engine.calculate(&bond).unwrap().value;
    assert_close(value, 1_073.782_284_982_768, 1.0e-6);
    let plain = Seasoned::bond(None, Vec::new());
    let value = |spread| engine.calculate_with_spread(&plain, spread).unwrap().value;
    let spread = 0.01;
    let args = CallableBondArguments::new(&plain, data.today).unwrap();
    let curve = flat(data.today, 0.03 + spread);
    let discount = |d| curve.discount(d, false).unwrap();
    let expected = args
        .coupon_dates
        .iter()
        .zip(&args.coupon_amounts)
        .map(|(&d, amount)| amount * discount(d))
        .sum::<Real>()
        + args.redemption * discount(args.redemption_date);
    assert!(value(0.0) > value(spread));
    // G2's tree fits the curve only approximately
    assert_close(value(spread) / expected, 1.0, 1.0e-3);
}

#[test]
fn fixed_grids_must_hold_all_times() {
    let data = Seasoned::new();
    let bond = Seasoned::bond(None, Vec::new());
    let args = CallableBondArguments::new(&bond, data.today).unwrap();
    let curve = data.curve();
    let times: Vec<_> = args
        .coupon_dates
        .iter()
        .map(|&d| curve.time_from_reference(d))
        .collect();
    let engine = data
        .hull_white()
        .with_time_grid(TimeGrid::from_mandatory_times_with_steps(times, 100).unwrap());
    let value = engine.calculate(&bond).unwrap().value;
    assert_close(value, 1_132.839_002_291_448, 1.0e-9);
    let engine = engine.with_time_grid(TimeGrid::new(6.0, 10).unwrap());
    assert!(engine.calculate(&bond).is_err());
}

#[test]
fn expired_bonds_are_worthless() {
    let data = Seasoned {
        today: date(20, Month::June, 2029),
    };
    let bond = Seasoned::bond(None, vec![clean(50.0, CALL, date(14, Month::June, 2025))]);
    assert_eq!(data.hull_white().calculate(&bond).unwrap().value, 0.0);
    let black = data.black(data.curve(), 0.2);
    assert_eq!(black.calculate(&bond).unwrap().settlement_value, 0.0);
    let convention = semiannual_spread();
    let oas = data
        .hull_white()
        .clean_price_oas(&bond, 0.0, &convention, None);
    assert!(oas.is_err());
    let target = BondPrice::clean(100.0);
    let volatility =
        bond.implied_volatility(target, &data.curve(), data.today, 1.0e-8, 100, 1.0e-4, 1.0);
    assert!(volatility.is_err());
}

#[test]
fn bad_input_is_rejected() {
    let data = Seasoned::new();
    let vars = Globals::current();
    let late = clean(100.0, CALL, date(15, Month::June, 2035));
    assert!(CallableBond::fixed_rate(&vars.fixed_rate(100.0, 0.05), vec![late]).is_err());
    let soft = Callability::soft(BondPrice::clean(100.0), vars.years_after_issue(4), 1.2);
    assert!(CallableBond::fixed_rate(&vars.fixed_rate(100.0, 0.05), vec![soft]).is_err());

    // Black's formula takes exactly one exercise, still to come
    let black = data.black(data.curve(), 0.2);
    assert!(black.calculate(&Seasoned::bond(None, Vec::new())).is_err());
    let several = Seasoned::bond(None, Seasoned::callability());
    assert!(black.calculate(&several).is_err());
    let expired = clean(100.0, CALL, date(14, Month::June, 2021));
    assert!(
        black
            .calculate(&Seasoned::bond(None, vec![expired]))
            .is_err()
    );

    let engine = data.hull_white();
    let convention = semiannual_spread();
    assert!(
        engine
            .effective_duration(&several, 0.0, &convention, 0.0)
            .is_err()
    );
}

#[test]
fn constant_volatilities_check_their_range() {
    let today = date(20, Month::September, 2022);
    let mut vol = CallableBondConstantVolatility::with_quote(
        today,
        Target::new().into(),
        Arc::new(SimpleQuote::new(0.2)),
        Actual365Fixed::new().into(),
    );
    let years = |n| Period::new(n, TimeUnit::Years);
    let option_date = vol.option_date_from_tenor(years(1)).unwrap();
    assert_eq!(option_date, date(20, Month::September, 2023));
    let sigma = vol
        .volatility_date(option_date, years(5), 100.0, false)
        .unwrap();
    assert_close(sigma, 0.2, 0.0);
    assert_close(
        vol.black_variance(2.0, 5.0, 100.0, false).unwrap(),
        0.08,
        1.0e-15,
    );
    let smile = vol.smile_section(option_date, years(5)).unwrap();
    assert_close(smile.volatility(100.0).unwrap(), 0.2, 0.0);

    assert!(vol.volatility(-1.0, 5.0, 100.0, false).is_err());
    assert!(vol.volatility(1.0, -5.0, 100.0, false).is_err());
    assert!(vol.volatility(1.0, 101.0, 100.0, false).is_err());
    assert!(vol.volatility(1.0, 101.0, 100.0, true).is_ok());
    assert!(vol.convert_dates(option_date, years(0)).is_err());
    rustingale_math::interpolations::Extrapolator::enable_extrapolation(&mut vol);
    assert!(vol.volatility(1.0, 101.0, 100.0, false).is_ok());
}
