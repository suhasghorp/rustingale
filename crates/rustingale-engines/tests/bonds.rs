//! Port of QuantLib `test-suite/bonds.cpp`.
//!
//! C++ uses today's date where the evaluation date does not matter; here
//! it is fixed at 16 September 2015 (the C++ suite's default), adjusted on
//! TARGET. C++ reads the evaluation date from its global settings; here it
//! goes to the engine and to every bond function.

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlows, DurationType, FixedRateLeg, FloatingRateCouponPricer,
    Redemption, set_coupon_pricer,
};
use rustingale_core::{Compounding, Natural, Rate, Real};
use rustingale_engines::{DiscountingBondEngine, RiskyBondEngine};
use rustingale_indexes::Index;
use rustingale_indexes::ibor::{AUDLibor, USDLibor};
use rustingale_instruments::{
    Bond, BondFunctions, BondPrice, ExCoupon, FixedRateBond, FixedRateBondTerms, FloatingRateBond,
    FloatingRateBondTerms, PricingEngine, YieldSolverOptions, ZeroCouponBond,
};
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::{
    Australia, AustraliaMarket, Brazil, BrazilMarket, NullCalendar, Target, UnitedKingdom,
    UnitedKingdomMarket, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Business252, Thirty360,
    Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, InterestRate,
    Month, Period, Schedule, TimeUnit,
};

struct CommonVars {
    calendar: Calendar,
    today: Date,
    face_amount: Real,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(
            Date::new(16, Month::September, 2015).unwrap(),
            BusinessDayConvention::Following,
        );
        Self {
            calendar,
            today,
            face_amount: 1_000_000.0,
        }
    }
}

fn flat_rate(today: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, dc).unwrap())
}

fn rate(r: Rate, dc: &DayCounter, comp: Compounding, freq: Frequency) -> InterestRate {
    InterestRate::new(r, dc.clone(), comp, freq).unwrap()
}

fn bond_basis() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// C++'s `Schedule(effective, termination, Period(freq), calendar,
/// convention, convention, rule, eom)`.
fn schedule(
    effective: Date,
    termination: Date,
    frequency: Frequency,
    calendar: Calendar,
    convention: BusinessDayConvention,
    rule: DateGenerationRule,
    end_of_month: bool,
) -> Schedule {
    Schedule::new(
        effective,
        termination,
        Period::from_frequency(frequency).unwrap(),
        calendar,
        convention,
        convention,
        rule,
        end_of_month,
        None,
        None,
    )
    .unwrap()
}

/// C++'s `FixedRateBond(settlementDays, face, schedule, coupons, dc,
/// paymentConvention, redemption, issueDate)`.
#[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
fn fixed_bond(
    settlement_days: Natural,
    face_amount: Real,
    schedule: Schedule,
    coupons: Vec<Rate>,
    day_counter: DayCounter,
    payment_convention: BusinessDayConvention,
    redemption: Real,
    issue_date: Option<Date>,
) -> FixedRateBond {
    let mut terms =
        FixedRateBondTerms::new(settlement_days, face_amount, schedule, coupons, day_counter);
    terms.payment_convention = payment_convention;
    terms.redemption = redemption;
    terms.issue_date = issue_date;
    FixedRateBond::new(terms).unwrap()
}

fn check_value(value: Real, expected: Real, tolerance: Real, msg: &str) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{msg}\n    calculated: {value}\n    expected:   {expected}\n    error: {}",
        value - expected
    );
}

const ISSUE_MONTHS: [i32; 9] = [-24, -18, -12, -6, 0, 6, 12, 18, 24];
const LENGTHS: [i32; 5] = [3, 5, 10, 15, 20];
const COUPONS: [Rate; 3] = [0.02, 0.05, 0.08];
const FREQUENCIES: [Frequency; 2] = [Frequency::Semiannual, Frequency::Annual];
const COMPOUNDINGS: [Compounding; 2] = [Compounding::Compounded, Compounding::Continuous];

/// The fixed-rate bonds the consistency tests loop over: issued
/// `issue_month` months from today, `length` years long.
fn consistency_bond(
    vars: &CommonVars,
    issue_month: i32,
    length: i32,
    coupon: Rate,
    frequency: Frequency,
) -> FixedRateBond {
    let dated = vars
        .calendar
        .advance(
            vars.today,
            issue_month,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let maturity = vars
        .calendar
        .advance(
            dated,
            length,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let schedule = schedule(
        dated,
        maturity,
        frequency,
        vars.calendar.clone(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    fixed_bond(
        3,
        vars.face_amount,
        schedule,
        vec![coupon],
        bond_basis(),
        BusinessDayConvention::ModifiedFollowing,
        100.0,
        Some(dated),
    )
}

fn for_each_consistency_bond(
    vars: &CommonVars,
    mut f: impl FnMut(&FixedRateBond, Rate, Frequency),
) {
    for issue_month in ISSUE_MONTHS {
        for length in LENGTHS {
            for coupon in COUPONS {
                for frequency in FREQUENCIES {
                    let bond = consistency_bond(vars, issue_month, length, coupon, frequency);
                    f(&bond, coupon, frequency);
                }
            }
        }
    }
}

#[test]
fn test_yield() {
    let vars = CommonVars::new();
    let tolerance = 1.0e-7;
    let options = YieldSolverOptions {
        accuracy: tolerance,
        max_iterations: 100,
        guess: 0.05,
    };
    let dc = bond_basis();
    let today = vars.today;
    for_each_consistency_bond(&vars, |bond, _, frequency| {
        let bond = bond.bond();
        for n in COMPOUNDINGS {
            for m in [0.03, 0.04, 0.05, 0.06, 0.07] {
                let y = rate(m, &dc, n, frequency);
                for clean in [true, false] {
                    let price_of = |y: &InterestRate| {
                        if clean {
                            BondFunctions::clean_price(bond, y, None, today).unwrap()
                        } else {
                            BondFunctions::dirty_price(bond, y, None, today).unwrap()
                        }
                    };
                    let amount = price_of(&y);
                    let price = if clean {
                        BondPrice::clean(amount)
                    } else {
                        BondPrice::dirty(amount)
                    };
                    let calculated = BondFunctions::yield_rate(
                        bond, price, &dc, n, frequency, None, today, options,
                    )
                    .unwrap();
                    if (m - calculated).abs() > tolerance {
                        // the difference might not matter
                        let price2 = price_of(&rate(calculated, &dc, n, frequency));
                        assert!(
                            ((amount - price2) / amount).abs() <= tolerance,
                            "yield recalculation failed: yield {m} {n:?}, clean {clean}, price \
                             {amount}, yield' {calculated}, price' {price2}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn test_atm_rate() {
    let vars = CommonVars::new();
    let tolerance = 1.0e-7;
    let disc = flat_rate(vars.today, 0.03, DayCounter::new(Actual360::new()));
    let engine = DiscountingBondEngine::new(Arc::clone(&disc), vars.today);
    for_each_consistency_bond(&vars, |fixed, coupon, _| {
        let bond = fixed.bond();
        let results = engine.calculate(fixed).unwrap();
        let settlement = bond.settlement_date(vars.today).unwrap();
        for price in [
            BondPrice::clean(bond.clean_price(&results, vars.today).unwrap()),
            BondPrice::dirty(bond.dirty_price(&results, vars.today).unwrap()),
        ] {
            let calculated =
                BondFunctions::atm_rate(bond, &*disc, Some(settlement), Some(price), vars.today)
                    .unwrap();
            assert!(
                (coupon - calculated).abs() <= tolerance,
                "atm rate recalculation failed: coupon {coupon}, price {price:?}, atm rate \
                 {calculated}"
            );
        }
    });
}

#[test]
fn test_zspread() {
    let vars = CommonVars::new();
    let tolerance = 1.0e-7;
    let options = YieldSolverOptions {
        accuracy: tolerance,
        max_iterations: 100,
        ..YieldSolverOptions::z_spread()
    };
    let curve = flat_rate(vars.today, 0.03, DayCounter::new(Actual360::new()));
    let today = vars.today;
    for_each_consistency_bond(&vars, |bond, _, frequency| {
        let bond = bond.bond();
        for n in COMPOUNDINGS {
            for spread in [-0.01, -0.005, 0.0, 0.005, 0.01] {
                for clean in [true, false] {
                    let price_of = |s: Real| {
                        if clean {
                            BondFunctions::clean_price_z_spread(
                                bond, &*curve, s, n, frequency, None, today,
                            )
                            .unwrap()
                        } else {
                            BondFunctions::dirty_price_z_spread(
                                bond, &*curve, s, n, frequency, None, today,
                            )
                            .unwrap()
                        }
                    };
                    let amount = price_of(spread);
                    let price = if clean {
                        BondPrice::clean(amount)
                    } else {
                        BondPrice::dirty(amount)
                    };
                    let calculated = BondFunctions::z_spread(
                        bond, price, &*curve, n, frequency, None, today, options,
                    )
                    .unwrap();
                    if (spread - calculated).abs() > tolerance {
                        let price2 = price_of(calculated);
                        assert!(
                            ((amount - price2) / amount).abs() <= tolerance,
                            "Z-spread recalculation failed: spread {spread} {n:?}, clean {clean}, \
                             price {amount}, spread' {calculated}, price' {price2}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn test_theoretical() {
    let vars = CommonVars::new();
    let tolerance = 1.0e-7;
    let dc = DayCounter::new(Actual360::new());
    let today = vars.today;
    for length in LENGTHS {
        for coupon in COUPONS {
            for frequency in FREQUENCIES {
                let dated = today;
                let maturity = vars
                    .calendar
                    .advance(
                        dated,
                        length,
                        TimeUnit::Years,
                        BusinessDayConvention::Following,
                        false,
                    )
                    .unwrap();
                let sch = schedule(
                    dated,
                    maturity,
                    frequency,
                    vars.calendar.clone(),
                    BusinessDayConvention::Unadjusted,
                    DateGenerationRule::Backward,
                    false,
                );
                let fixed = fixed_bond(
                    3,
                    vars.face_amount,
                    sch,
                    vec![coupon],
                    dc.clone(),
                    BusinessDayConvention::ModifiedFollowing,
                    100.0,
                    Some(dated),
                );
                let bond = fixed.bond();
                let settlement = bond.settlement_date(today).unwrap();
                for m in [0.03, 0.04, 0.05, 0.06, 0.07] {
                    // C++ moves the curve's quote; here a new curve
                    let engine = DiscountingBondEngine::new(flat_rate(today, m, dc.clone()), today);
                    let results = engine.calculate(&fixed).unwrap();
                    let y = rate(m, &dc, Compounding::Continuous, frequency);
                    let options = YieldSolverOptions {
                        accuracy: tolerance,
                        ..YieldSolverOptions::default()
                    };
                    for clean in [true, false] {
                        let (expected, calculated, price) = if clean {
                            let calculated = bond.clean_price(&results, today).unwrap();
                            (
                                BondFunctions::clean_price(bond, &y, None, today).unwrap(),
                                calculated,
                                BondPrice::clean(calculated),
                            )
                        } else {
                            let calculated = bond.dirty_price(&results, today).unwrap();
                            (
                                BondFunctions::dirty_price(bond, &y, None, today).unwrap(),
                                calculated,
                                BondPrice::dirty(calculated),
                            )
                        };
                        assert!(
                            (expected - calculated).abs() <= tolerance,
                            "price calculation failed: yield {m}, clean {clean}, expected \
                             {expected}, calculated {calculated}"
                        );
                        let calculated_yield = BondFunctions::yield_rate(
                            bond,
                            price,
                            &dc,
                            Compounding::Continuous,
                            frequency,
                            Some(settlement),
                            today,
                            options,
                        )
                        .unwrap();
                        assert!(
                            (m - calculated_yield).abs() <= tolerance,
                            "yield calculation failed: yield {m}, clean {clean}, yield' \
                             {calculated_yield}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "mirrors the C++ test")]
fn test_cached() {
    let vars = CommonVars::new();
    // with implicit settlement calculation:
    let today = date(22, Month::November, 2004);
    let bond_calendar = Calendar::new(NullCalendar::new());
    let settlement_days = 1;
    let curve = flat_rate(today, 0.03, DayCounter::new(Actual360::new()));
    let engine = DiscountingBondEngine::new(curve, today);
    let freq = Frequency::Semiannual;
    let isma = || DayCounter::new(ActualActual::new(ActualActualConvention::ISMA));
    let isma_with = |s: &Schedule| {
        DayCounter::new(ActualActual::with_schedule(ActualActualConvention::ISMA, s).unwrap())
    };
    let bond_pair = |sch: &Schedule, coupon: Rate, issue: Date| {
        let make = |dc: DayCounter| {
            fixed_bond(
                settlement_days,
                vars.face_amount,
                sch.clone(),
                vec![coupon],
                dc,
                BusinessDayConvention::ModifiedFollowing,
                100.0,
                Some(issue),
            )
        };
        (
            (make(isma_with(sch)), isma_with(sch)),
            (make(isma()), isma()),
        )
    };
    let tolerance = 1.0e-6;
    let options = YieldSolverOptions::default();
    let yield_of = |bond: &FixedRateBond,
                    price: Real,
                    dc: &DayCounter,
                    comp: Compounding,
                    settlement: Option<Date>| {
        BondFunctions::yield_rate(
            bond.bond(),
            BondPrice::clean(price),
            dc,
            comp,
            freq,
            settlement,
            today,
            options,
        )
        .unwrap()
    };
    let clean_at =
        |bond: &FixedRateBond, y: Rate, dc: &DayCounter, settlement: Option<Date>, eval: Date| {
            BondFunctions::clean_price(
                bond.bond(),
                &rate(y, dc, Compounding::Compounded, freq),
                settlement,
                eval,
            )
            .unwrap()
        };
    let engine_clean = |bond: &FixedRateBond| {
        let results = engine.calculate(bond).unwrap();
        bond.bond().clean_price(&results, today).unwrap()
    };

    // This means that this bond has a short first coupon, as the first
    // coupon payment is april 30th and therefore the notional first coupon
    // is on October 30th 2004. Changing the EOM convention to true will
    // correct this so that the coupon starts on October 31st and the first
    // coupon is complete. This is effectively assumed by the no-schedule
    // daycounter.
    let sch1 = schedule(
        date(31, Month::October, 2004),
        date(31, Month::October, 2006),
        freq,
        bond_calendar.clone(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        true,
    );
    let sch2 = schedule(
        date(15, Month::November, 2004),
        date(15, Month::November, 2009),
        freq,
        bond_calendar,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    // (bond, coupon, issue, market price, market yield, cached values)
    let cases = [
        (
            &sch1,
            0.025,
            date(1, Month::November, 2004),
            99.203125,
            0.02925,
            [99.204505, 98.943393, 0.029257, 0.029045, 0.030423],
        ),
        (
            &sch2,
            0.035,
            date(15, Month::November, 2004),
            99.6875,
            0.03569,
            [99.687192, 101.986794, 0.035689, 0.035375, 0.030432],
        ),
    ];
    for (i, (sch, coupon, issue, market_price, market_yield, cached)) in
        cases.into_iter().enumerate()
    {
        let [price_a, price_b, yield_a, yield_b, yield_c] = cached;
        let (with_schedule, no_schedule) = bond_pair(sch, coupon, issue);
        for (which, (bond, dc)) in [
            ("with schedule", &with_schedule),
            ("no schedule", &no_schedule),
        ] {
            let msg = |what: &str| {
                format!(
                    "failed to reproduce cached {what} {which} for bond {}",
                    i + 1
                )
            };
            check_value(
                clean_at(bond, market_yield, dc, None, today),
                price_a,
                tolerance,
                &msg("price"),
            );
            check_value(engine_clean(bond), price_b, tolerance, &msg("clean price"));
            check_value(
                yield_of(bond, market_price, dc, Compounding::Compounded, None),
                yield_a,
                tolerance,
                &msg("compounded yield"),
            );
            check_value(
                yield_of(bond, market_price, dc, Compounding::Continuous, None),
                yield_b,
                tolerance,
                &msg("continuous yield"),
            );
            // C++ settles bond 1's no-schedule version on bond 1's date: the same
            let settlement = with_schedule.0.bond().settlement_date(today).unwrap();
            check_value(
                yield_of(
                    bond,
                    engine_clean(bond),
                    dc,
                    Compounding::Continuous,
                    Some(settlement),
                ),
                yield_c,
                tolerance,
                &msg("continuous yield from the engine's price"),
            );
        }
    }

    // with explicit settlement date:
    let sch3 = schedule(
        date(30, Month::November, 2004),
        date(30, Month::November, 2006),
        freq,
        Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    let (with_schedule, no_schedule) = bond_pair(&sch3, 0.02875, date(30, Month::November, 2004));
    let market_yield3 = 0.02997;
    let settlement_date = date(30, Month::November, 2004);
    let cached_price3 = 99.764759;
    for (which, (bond, dc)) in [
        ("with schedule", &with_schedule),
        ("no schedule", &no_schedule),
    ] {
        check_value(
            clean_at(bond, market_yield3, dc, Some(settlement_date), today),
            cached_price3,
            tolerance,
            &format!("Failed to reproduce cached price for bond 3 {which}"),
        );
        // this should give the same result since the issue date is the
        // earliest possible settlement date
        check_value(
            clean_at(
                bond,
                market_yield3,
                dc,
                None,
                date(22, Month::November, 2004),
            ),
            cached_price3,
            tolerance,
            &format!(
                "Failed to reproduce the cached price for bond 3 {which} and the earliest possible settlement date"
            ),
        );
    }
}

fn engine_clean_price<B>(engine: &DiscountingBondEngine, bond: &B, today: Date) -> Real
where
    B: AsRef<Bond> + rustingale_instruments::Instrument,
{
    let results = engine.calculate(bond).unwrap();
    bond.as_ref().clean_price(&results, today).unwrap()
}

fn us_government_bond() -> Calendar {
    Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
}

#[test]
fn test_cached_zero() {
    let vars = CommonVars::new();
    let today = date(22, Month::November, 2004);
    let engine = DiscountingBondEngine::new(
        flat_rate(today, 0.03, DayCounter::new(Actual360::new())),
        today,
    );
    let tolerance = 1.0e-6;
    for (year, cached) in [(2008, 88.551726), (2007, 91.278949), (2006, 94.098006)] {
        let bond = ZeroCouponBond::new(
            1,
            us_government_bond(),
            vars.face_amount,
            date(30, Month::November, year),
            BusinessDayConvention::ModifiedFollowing,
            100.0,
            Some(date(30, Month::November, 2004)),
        )
        .unwrap();
        check_value(
            engine_clean_price(&engine, &bond, today),
            cached,
            tolerance,
            "failed to reproduce cached price",
        );
    }
}

#[test]
fn test_cached_fixed() {
    let vars = CommonVars::new();
    let today = date(22, Month::November, 2004);
    let engine = DiscountingBondEngine::new(
        flat_rate(today, 0.03, DayCounter::new(Actual360::new())),
        today,
    );
    let tolerance = 1.0e-6;
    let isma = DayCounter::new(ActualActual::new(ActualActualConvention::ISMA));
    let sch = schedule(
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    let make = |sch: Schedule, coupons: Vec<Rate>| {
        fixed_bond(
            1,
            vars.face_amount,
            sch,
            coupons,
            isma.clone(),
            BusinessDayConvention::ModifiedFollowing,
            100.0,
            Some(date(30, Month::November, 2004)),
        )
    };
    // plain
    let bond1 = make(sch.clone(), vec![0.02875]);
    check_value(
        engine_clean_price(&engine, &bond1, today),
        99.298100,
        tolerance,
        "plain",
    );
    // varying coupons
    let coupon_rates = vec![0.02875, 0.03, 0.03125, 0.0325];
    let bond2 = make(sch, coupon_rates.clone());
    check_value(
        engine_clean_price(&engine, &bond2, today),
        100.334149,
        tolerance,
        "varying coupons",
    );
    // stub date
    let sch3 = Schedule::new(
        date(30, Month::November, 2004),
        date(30, Month::March, 2009),
        Period::from_frequency(Frequency::Semiannual).unwrap(),
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        Some(date(30, Month::November, 2008)),
    )
    .unwrap();
    let bond3 = make(sch3, coupon_rates);
    check_value(
        engine_clean_price(&engine, &bond3, today),
        100.382794,
        tolerance,
        "stub date",
    );
}

#[test]
fn test_cached_floating() {
    let vars = CommonVars::new();
    let today = date(22, Month::November, 2004);
    let risk_free = flat_rate(today, 0.025, DayCounter::new(Actual360::new()));
    let discount = flat_rate(today, 0.03, DayCounter::new(Actual360::new()));
    let index = Arc::new(
        USDLibor::with_forwarding(
            Period::new(6, TimeUnit::Months),
            Some(Arc::clone(&risk_free)),
        )
        .unwrap()
        .into_ibor(),
    );
    let tolerance = 1.0e-6;
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(BlackIborCouponPricer::new(None));
    let sch = schedule(
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Backward,
        false,
    );
    let make = |sch: Schedule, spreads: Vec<Rate>, issue: Date, ex_coupon: Option<ExCoupon>| {
        let mut terms = FloatingRateBondTerms::new(
            1,
            vars.face_amount,
            sch,
            Arc::clone(&index),
            DayCounter::new(ActualActual::new(ActualActualConvention::ISMA)),
        );
        terms.payment_convention = BusinessDayConvention::ModifiedFollowing;
        terms.fixing_days = Some(1);
        terms.gearings = Vec::new();
        terms.spreads = spreads;
        terms.issue_date = Some(issue);
        terms.ex_coupon = ex_coupon;
        let bond = FloatingRateBond::new(terms).unwrap();
        set_coupon_pricer(bond.bond().cashflows(), Arc::clone(&pricer)).unwrap();
        bond
    };
    let issue = date(30, Month::November, 2004);
    // plain (C++'s value with at-par coupons, its default)
    let engine = DiscountingBondEngine::new(Arc::clone(&risk_free), today);
    let bond1 = make(sch.clone(), Vec::new(), issue, None);
    check_value(
        engine_clean_price(&engine, &bond1, today),
        99.874646,
        tolerance,
        "plain",
    );
    // different risk-free and discount curve
    let engine2 = DiscountingBondEngine::new(discount, today);
    let bond2 = make(sch.clone(), Vec::new(), issue, None);
    check_value(
        engine_clean_price(&engine2, &bond2, today),
        97.955904,
        tolerance,
        "other discount curve",
    );
    // varying spread
    let spreads = vec![0.001, 0.0012, 0.0014, 0.0016];
    let bond3 = make(sch, spreads.clone(), issue, None);
    check_value(
        engine_clean_price(&engine2, &bond3, today),
        98.495459,
        tolerance,
        "varying spread",
    );
    // seasoned, with an ex-coupon period and a past fixing
    let sch2 = schedule(
        date(26, Month::November, 2003),
        date(26, Month::November, 2007),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Backward,
        false,
    );
    let bond4 = make(
        sch2,
        spreads,
        date(29, Month::October, 2004),
        Some(ExCoupon::new(Period::new(6, TimeUnit::Days))),
    );
    index
        .add_fixing(date(25, Month::May, 2004), 0.0402, false)
        .unwrap();
    check_value(
        engine_clean_price(&engine2, &bond4, today),
        98.892055,
        tolerance,
        "ex-coupon",
    );
}

#[test]
fn test_brazilian_cached() {
    let face_amount = 1000.0;
    let today = date(6, Month::June, 2007);
    let issue_date = date(1, Month::January, 2007);
    // The tolerance is high because Andima truncate yields
    let tolerance = 1.0e-4;
    // NTN-F maturity dates, Andima yields and prices
    let cases = [
        (date(1, Month::January, 2008), 0.114614, 1034.63031372),
        (date(1, Month::January, 2010), 0.105726, 1030.09919487),
        (date(1, Month::July, 2010), 0.105328, 1029.98307160),
        (date(1, Month::January, 2012), 0.104283, 1028.13585068),
        (date(1, Month::January, 2014), 0.103218, 1028.33383817),
        (date(1, Month::January, 2017), 0.102948, 1026.19716497),
    ];
    let coupon_rate = rate(
        0.1,
        &bond_basis(),
        Compounding::Compounded,
        Frequency::Annual,
    );
    let b252 = DayCounter::new(Business252::new(Calendar::new(Brazil::new(
        BrazilMarket::Settlement,
    ))));
    for (maturity, y, cached_price) in cases {
        let y = rate(y, &b252, Compounding::Compounded, Frequency::Annual);
        let sch = schedule(
            date(1, Month::January, 2007),
            maturity,
            Frequency::Semiannual,
            Calendar::new(Brazil::new(BrazilMarket::Settlement)),
            BusinessDayConvention::Unadjusted,
            DateGenerationRule::Backward,
            false,
        );
        let coupons = FixedRateLeg::new(sch.clone())
            .with_notionals(vec![face_amount])
            .with_interest_rates(vec![coupon_rate.clone()])
            .with_payment_adjustment(BusinessDayConvention::Following)
            .build()
            .unwrap();
        let bond = Bond::new(1, sch.calendar().clone(), Some(issue_date), coupons).unwrap();
        let price = face_amount
            * (BondFunctions::clean_price(&bond, &y, Some(today), today).unwrap()
                + bond.accrued_amount(Some(today), today).unwrap())
            / 100.0;
        check_value(
            price,
            cached_price,
            tolerance,
            "failed to reproduce Andima cached price",
        );
    }
}

/// One settlement date of an ex-coupon bond checked against market values.
struct ExCouponCase {
    settlement_date: Date,
    test_price: Real,
    accrued_amount: Real,
    npv: Real,
    yield_rate: Rate,
    duration: Real,
    convexity: Real,
}

/// Checks C++'s sequence: accrued, NPV, yield, duration, convexity, NPV
/// and price from the yield, each within its tolerance.
fn check_ex_coupon_cases(
    bond: &FixedRateBond,
    dc: &DayCounter,
    cases: &[ExCouponCase],
    tolerances: [Real; 5],
) {
    let [money_tol, yield_tol, duration_tol, convexity_tol, npv_tol] = tolerances;
    let (comp, freq) = (Compounding::Compounded, Frequency::Semiannual);
    let leg = bond.bond().cashflows();
    for c in cases {
        let s = c.settlement_date;
        let eval = s;
        let accrued = bond.bond().accrued_amount(Some(s), eval).unwrap();
        check_value(
            accrued,
            c.accrued_amount,
            money_tol,
            &format!("accrued amount at {s}"),
        );
        let npv = c.test_price + accrued;
        check_value(npv, c.npv, money_tol, &format!("NPV at {s}"));
        let y = CashFlows::yield_rate(
            leg, npv, dc, comp, freq, false, s, s, eval, 1.0e-10, 100, 0.05,
        )
        .unwrap();
        check_value(y, c.yield_rate, yield_tol, &format!("yield at {s}"));
        let y = rate(y, dc, comp, freq);
        let duration =
            CashFlows::duration(leg, &y, DurationType::Modified, false, s, s, eval).unwrap();
        check_value(
            duration,
            c.duration,
            duration_tol,
            &format!("duration at {s}"),
        );
        let convexity = CashFlows::convexity(leg, &y, false, s, s, eval).unwrap();
        check_value(
            convexity,
            c.convexity,
            convexity_tol,
            &format!("convexity at {s}"),
        );
        let calc_npv = CashFlows::npv_yield(leg, &y, false, s, s, eval).unwrap();
        check_value(calc_npv, c.npv, npv_tol, &format!("NPV from yield at {s}"));
        check_value(
            calc_npv - accrued,
            c.test_price,
            npv_tol,
            &format!("price from yield at {s}"),
        );
    }
}

/// C++'s ex-coupon bonds: an 8%/6% bond with a short first coupon, on
/// `calendar`, ex `ex_days` days on `ex_calendar`.
#[expect(clippy::too_many_arguments, reason = "the bond's terms")]
fn ex_coupon_bond(
    start: Date,
    first_coupon: Date,
    maturity: Date,
    issue: Date,
    coupon: Rate,
    calendar: Calendar,
    ex_days: i32,
    ex_calendar: Calendar,
) -> (FixedRateBond, DayCounter) {
    let sch = Schedule::new(
        start,
        maturity,
        Period::new(6, TimeUnit::Months),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        true,
        Some(first_coupon),
        None,
    )
    .unwrap();
    let dc =
        DayCounter::new(ActualActual::with_schedule(ActualActualConvention::ISMA, &sch).unwrap());
    let mut terms = FixedRateBondTerms::new(3, 100.0, sch, vec![coupon], dc.clone());
    terms.payment_convention = BusinessDayConvention::Unadjusted;
    terms.issue_date = Some(issue);
    terms.payment_calendar = Some(calendar);
    terms.ex_coupon =
        Some(ExCoupon::new(Period::new(ex_days, TimeUnit::Days)).with_calendar(ex_calendar));
    (FixedRateBond::new(terms).unwrap(), dc)
}

#[test]
fn test_ex_coupon_gilt() {
    // UK Gilts go ex-coupon 7 business days before the coupon; on that
    // day they still trade cum-coupon, so 6 days on the UK calendar.
    // Verified with Bloomberg (GB0009997999).
    let uk = Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement));
    let (bond, dc) = ex_coupon_bond(
        date(29, Month::February, 1996),
        date(7, Month::June, 1996),
        date(7, Month::June, 2021),
        date(29, Month::February, 1996),
        0.08,
        uk.clone(),
        6,
        uk,
    );
    let cases = [
        ExCouponCase {
            settlement_date: date(29, Month::May, 2013),
            test_price: 103.0,
            accrued_amount: 3.8021978,
            npv: 106.8021978,
            yield_rate: 0.0749518,
            duration: 5.6760445,
            convexity: 42.1531486,
        },
        ExCouponCase {
            settlement_date: date(30, Month::May, 2013),
            test_price: 103.0,
            accrued_amount: -0.1758242,
            npv: 102.8241758,
            yield_rate: 0.0749618,
            duration: 5.8928163,
            convexity: 43.7562186,
        },
        ExCouponCase {
            settlement_date: date(31, Month::May, 2013),
            test_price: 103.0,
            accrued_amount: -0.1538462,
            npv: 102.8461538,
            yield_rate: 0.0749599,
            duration: 5.8901860,
            convexity: 43.7239438,
        },
    ];
    check_ex_coupon_cases(&bond, &dc, &cases, [1e-6; 5]);
}

#[test]
fn test_ex_coupon_australian_bond() {
    // Australian Government Bonds go ex-coupon 7 calendar days before the
    // coupon, and trade ex on that day. Verified with Bloomberg
    // (AU300TB01208); accrued interest is rounded to 3dp.
    let (bond, dc) = ex_coupon_bond(
        date(15, Month::February, 2004),
        date(15, Month::August, 2004),
        date(15, Month::February, 2017),
        date(10, Month::June, 2004),
        0.06,
        Calendar::new(Australia::new(AustraliaMarket::Settlement)),
        7,
        Calendar::new(NullCalendar::new()),
    );
    let cases = [
        ExCouponCase {
            settlement_date: date(7, Month::August, 2014),
            test_price: 103.0,
            accrued_amount: 2.8670,
            npv: 105.867,
            yield_rate: 0.04723,
            duration: 2.26276,
            convexity: 6.54870,
        },
        ExCouponCase {
            settlement_date: date(8, Month::August, 2014),
            test_price: 103.0,
            accrued_amount: -0.1160,
            npv: 102.884,
            yield_rate: 0.047235,
            duration: 2.32536,
            convexity: 6.72531,
        },
        ExCouponCase {
            settlement_date: date(11, Month::August, 2014),
            test_price: 103.0,
            accrued_amount: -0.0660,
            npv: 102.934,
            yield_rate: 0.04719,
            duration: 2.31732,
            convexity: 6.68407,
        },
    ];
    check_ex_coupon_cases(&bond, &dc, &cases, [1e-3, 1e-5, 1e-5, 1e-4, 1e-3]);
}

#[test]
fn test_bond_from_schedule_with_date_vector() {
    // South African R2048: coupons on 31 August and the end of February,
    // paid on 28 February even in leap years.
    let calendar = Calendar::new(NullCalendar::new());
    let issue_date = date(29, Month::June, 2012);
    let evaluation_date = calendar.adjust(
        date(7, Month::September, 2015),
        BusinessDayConvention::Following,
    );
    let settlement_date = calendar
        .advance(
            evaluation_date,
            3,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let generated = Schedule::new(
        issue_date,
        date(29, Month::February, 2048),
        Period::new(6, TimeUnit::Months),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        true,
        None,
        None,
    )
    .unwrap();
    let dates = generated
        .dates()
        .iter()
        .map(|&d| {
            if d.month() == Month::February && d.day_of_month() == 29 {
                date(28, Month::February, d.year())
            } else {
                d
            }
        })
        .collect();
    let sch = Schedule::from_dates(
        dates,
        generated.calendar().clone(),
        generated.business_day_convention(),
        generated.termination_date_business_day_convention(),
        generated.tenor(),
        generated.rule(),
        generated.end_of_month(),
        generated.is_regular().unwrap().to_vec(),
    )
    .unwrap();
    let dc =
        DayCounter::new(ActualActual::with_schedule(ActualActualConvention::Bond, &sch).unwrap());
    let mut terms = FixedRateBondTerms::new(0, 100.0, sch, vec![0.0875], dc.clone());
    terms.issue_date = Some(issue_date);
    terms.payment_calendar = Some(calendar.clone());
    terms.ex_coupon = Some(ExCoupon::new(Period::new(10, TimeUnit::Days)).with_calendar(calendar));
    let bond = FixedRateBond::new(terms).unwrap();
    // yield as quoted in the market
    let y = rate(0.09185, &dc, Compounding::Compounded, Frequency::Semiannual);
    let calculated =
        BondFunctions::dirty_price(bond.bond(), &y, Some(settlement_date), evaluation_date)
            .unwrap();
    check_value(
        calculated,
        95.75706,
        1e-5,
        "failed to reproduce R2048 dirty price",
    );
}

/// C++'s `Schedule(dates, calendar, Unadjusted, Unadjusted, Period(freq),
/// Backward, false, regular)` copy of a generated schedule.
fn schedule_copy(original: &Schedule, frequency: Frequency) -> Schedule {
    Schedule::from_dates(
        original.dates().to_vec(),
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        Some(BusinessDayConvention::Unadjusted),
        Some(Period::from_frequency(frequency).unwrap()),
        Some(DateGenerationRule::Backward),
        Some(false),
        vec![true; original.dates().len() - 1],
    )
    .unwrap()
}

#[test]
fn test_fixed_bond_with_given_dates() {
    let vars = CommonVars::new();
    let today = date(22, Month::November, 2004);
    let engine = DiscountingBondEngine::new(
        flat_rate(today, 0.03, DayCounter::new(Actual360::new())),
        today,
    );
    let tolerance = 1.0e-6;
    let isma = DayCounter::new(ActualActual::new(ActualActualConvention::ISMA));
    let make = |sch: &Schedule, coupons: &[Rate], dc: &DayCounter| {
        fixed_bond(
            1,
            vars.face_amount,
            sch.clone(),
            coupons.to_vec(),
            dc.clone(),
            BusinessDayConvention::ModifiedFollowing,
            100.0,
            Some(date(30, Month::November, 2004)),
        )
    };
    let sch1 = schedule(
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    let sch1_copy = schedule_copy(&sch1, Frequency::Semiannual);
    let sch3 = Schedule::new(
        date(30, Month::November, 2004),
        date(30, Month::March, 2009),
        Period::from_frequency(Frequency::Semiannual).unwrap(),
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        Some(date(30, Month::November, 2008)),
    )
    .unwrap();
    let sch3_copy = schedule_copy(&sch3, Frequency::Semiannual);
    let varying = [0.02875, 0.03, 0.03125, 0.0325];
    let a360 = DayCounter::new(Actual360::new());
    // plain, varying coupons, stub date
    for (name, sch, copy, coupons, dc) in [
        ("plain", &sch1, &sch1_copy, &[0.02875][..], &isma),
        ("varying coupons", &sch1, &sch1_copy, &varying[..], &isma),
        ("stub date", &sch3, &sch3_copy, &varying[..], &a360),
    ] {
        let expected = engine_clean_price(&engine, &make(sch, coupons, dc), today);
        let calculated = engine_clean_price(&engine, &make(copy, coupons, dc), today);
        check_value(calculated, expected, tolerance, name);
    }
}

#[test]
fn test_risky_bond_with_given_dates() {
    let vars = CommonVars::new();
    let today = date(22, Month::November, 2005);
    let default_curve: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        FlatHazardRate::from_settlement_days(
            today,
            0,
            Calendar::new(Target::new()),
            0.1,
            DayCounter::new(Actual360::new()),
        )
        .unwrap(),
    );
    let risk_free = flat_rate(today, 0.02, DayCounter::new(Actual360::new()));
    let sch1 = schedule(
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    );
    let bond = fixed_bond(
        1,
        vars.face_amount,
        sch1,
        vec![0.02875, 0.03, 0.03125, 0.0325],
        DayCounter::new(ActualActual::new(ActualActualConvention::ISMA)),
        BusinessDayConvention::ModifiedFollowing,
        100.0,
        Some(date(20, Month::November, 2004)),
    );
    let engine = RiskyBondEngine::new(default_curve, 0.4, risk_free, today);
    let results = engine.calculate(&bond).unwrap();
    let tolerance = 1.0e-6;
    check_value(
        results.value,
        888458.819055,
        tolerance,
        "Failed to reproduce risky bond NPV",
    );
    check_value(
        bond.bond().clean_price(&results, today).unwrap(),
        87.407883,
        tolerance,
        "Failed to reproduce risky bond price",
    );
}

#[test]
fn test_fixed_rate_bond_with_arbitrary_schedule() {
    let today = date(1, Month::January, 2019);
    let dates = vec![
        date(1, Month::February, 2019),
        date(7, Month::February, 2019),
        date(1, Month::April, 2019),
        date(27, Month::May, 2019),
    ];
    let sch = Schedule::from_dates(
        dates,
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();
    let bond = fixed_bond(
        3,
        100.0,
        sch,
        vec![0.01],
        DayCounter::new(Actual365Fixed::new()),
        BusinessDayConvention::Following,
        100.0,
        None,
    );
    assert_eq!(
        bond.frequency(),
        Frequency::NoFrequency,
        "unexpected frequency"
    );
    let engine = DiscountingBondEngine::new(
        flat_rate(today, 0.03, DayCounter::new(Actual360::new())),
        today,
    );
    let results = engine.calculate(&bond).unwrap();
    assert!(bond.bond().clean_price(&results, today).is_ok());
}

#[test]
fn test_thirty360_bond_with_settlement_on_31st() {
    // cusip 3130A0X70, data from Bloomberg
    let today = date(28, Month::July, 2017);
    let settlement = date(31, Month::July, 2017);
    let dc = DayCounter::new(Thirty360::new(Thirty360Convention::USA));
    let sch = schedule(
        date(13, Month::February, 2014),
        date(13, Month::August, 2018),
        Frequency::Semiannual,
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        false,
    );
    let bond = fixed_bond(
        1,
        100.0,
        sch,
        vec![0.015],
        dc.clone(),
        BusinessDayConvention::Unadjusted,
        100.0,
        None,
    );
    let bond = bond.bond();
    let (comp, freq) = (Compounding::Compounded, Frequency::Semiannual);
    let y = BondFunctions::yield_rate(
        bond,
        BondPrice::clean(100.0),
        &dc,
        comp,
        freq,
        Some(settlement),
        today,
        YieldSolverOptions::default(),
    )
    .unwrap();
    check_value(y, 0.015, 1e-4, "yield");
    let ir = rate(y, &dc, comp, freq);
    let duration =
        BondFunctions::duration(bond, &ir, DurationType::Macaulay, Some(settlement), today)
            .unwrap();
    check_value(duration, 1.022, 1e-3, "duration");
    let convexity = BondFunctions::convexity(bond, &ir, Some(settlement), today).unwrap() / 100.0;
    check_value(convexity, 0.015, 1e-3, "convexity");
    let accrued = BondFunctions::accrued_amount(bond, Some(settlement), today).unwrap();
    check_value(accrued, 0.7, 1e-6, "accrued");
}

#[test]
fn test_basis_point_value() {
    let vars = CommonVars::new();
    let today = date(29, Month::January, 2024);
    let dc = DayCounter::new(Thirty360::new(Thirty360Convention::USA));
    let (comp, freq) = (Compounding::Compounded, Frequency::Semiannual);
    let sch = schedule(
        date(15, Month::November, 2023),
        date(15, Month::August, 2033),
        freq,
        us_government_bond(),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        false,
    );
    let fixed = fixed_bond(
        1,
        vars.face_amount,
        sch,
        vec![0.045],
        dc.clone(),
        BusinessDayConvention::Unadjusted,
        100.0,
        None,
    );
    let bond = fixed.bond();
    let default_settlement = bond.settlement_date(today).unwrap();
    let tolerance = 1e-6;
    let bpv_tolerance = 1e-3;
    let y = BondFunctions::yield_rate(
        bond,
        BondPrice::clean(102.890625),
        &dc,
        comp,
        freq,
        None,
        today,
        YieldSolverOptions::default(),
    )
    .unwrap();
    check_value(y, 0.041301, tolerance, "yield");
    let ir = rate(y, &dc, comp, freq);
    let shifted = rate(y + 0.0001, &dc, comp, freq);
    for (settlement, bpv, yvbp) in [
        (None, -795.098043, -0.0012571287),
        (Some(default_settlement), -795.098043, -0.0012571287),
        (
            Some(date(12, Month::February, 2024)),
            -792.789400,
            -0.0012607913,
        ),
    ] {
        let bpv1 = BondFunctions::basis_point_value(bond, &ir, settlement, today).unwrap();
        check_value(
            bpv1,
            bpv,
            tolerance,
            &format!("basisPointValue at {settlement:?}"),
        );
        let clean1 = BondFunctions::clean_price(bond, &ir, settlement, today).unwrap();
        let clean2 = BondFunctions::clean_price(bond, &shifted, settlement, today).unwrap();
        let npv_change = (clean2 - clean1) * vars.face_amount / 100.0;
        check_value(
            bpv1,
            npv_change,
            bpv_tolerance,
            "basisPointValue against 1bp reprice",
        );
        let yvbp1 = BondFunctions::yield_value_basis_point(bond, &ir, settlement, today).unwrap()
            * vars.face_amount;
        check_value(
            yvbp1,
            yvbp,
            tolerance,
            &format!("yieldValueBasisPoint at {settlement:?}"),
        );
    }
}

#[test]
fn test_fixing_convention() {
    // June 22, 2024 is a Saturday. With an unadjusted quarterly schedule
    // and no fixing days, the fixing date depends on the convention:
    // Preceding gives Friday June 21, Following Monday June 24.
    let today = date(1, Month::January, 2024);
    let calendar = Calendar::new(Australia::new(AustraliaMarket::Settlement));
    let sch = schedule(
        date(22, Month::March, 2024),
        date(22, Month::December, 2024),
        Frequency::Quarterly,
        calendar,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
        false,
    );
    let curve = flat_rate(today, 0.05, DayCounter::new(Actual365Fixed::new()));
    let index = Arc::new(
        AUDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(curve))
            .unwrap()
            .into_ibor(),
    );
    let make = |fixing_convention: Option<BusinessDayConvention>| {
        let mut terms = FloatingRateBondTerms::new(
            0,
            100.0,
            sch.clone(),
            Arc::clone(&index),
            DayCounter::new(Actual365Fixed::new()),
        );
        terms.fixing_days = Some(0);
        if let Some(convention) = fixing_convention {
            terms.fixing_convention = convention;
        }
        FloatingRateBond::new(terms).unwrap()
    };
    let june22 = date(22, Month::June, 2024);
    let fixing_date_of = |bond: &FloatingRateBond| {
        bond.bond()
            .cashflows()
            .iter()
            .filter_map(|cf| cf.as_floating_coupon())
            .find(|c| c.accrual_start_date() == june22)
            .expect("a coupon starting on June 22")
            .fixing_date()
            .unwrap()
    };
    // the default is Preceding
    assert_eq!(fixing_date_of(&make(None)), date(21, Month::June, 2024));
    assert_eq!(
        fixing_date_of(&make(Some(BusinessDayConvention::Following))),
        date(24, Month::June, 2024)
    );
}

/// Checks the modified duration and convexity against central finite
/// differences of the dirty price.
fn check_sensitivities(
    bond: &Bond,
    dc: &DayCounter,
    settlement: Date,
    y: Rate,
    compounding: Compounding,
    convention: &str,
) {
    let shift = 1.0e-4;
    let at = |r: Rate| rate(r, dc, compounding, Frequency::Semiannual);
    let dirty =
        |r: Rate| BondFunctions::dirty_price(bond, &at(r), Some(settlement), settlement).unwrap();
    let (price, up, down) = (dirty(y), dirty(y + shift), dirty(y - shift));
    let expected_duration = -(up - down) / (2.0 * shift * price);
    let expected_convexity = (up - 2.0 * price + down) / (shift * shift * price);
    let duration = BondFunctions::duration(
        bond,
        &at(y),
        DurationType::Modified,
        Some(settlement),
        settlement,
    )
    .unwrap();
    check_value(
        duration,
        expected_duration,
        1e-7,
        &format!("{convention} modified duration"),
    );
    let convexity = BondFunctions::convexity(bond, &at(y), Some(settlement), settlement).unwrap();
    check_value(
        convexity,
        expected_convexity,
        1e-5,
        &format!("{convention} convexity"),
    );
}

/// The ten-year 2.125% semiannual bond of the final-coupon-period tests,
/// whose last coupon falls on June 1st 2026.
struct FinalCouponPeriodVars {
    issue: Date,
    maturity: Date,
    settlement: Date,
    coupon_rate: Rate,
    day_counter: DayCounter,
    schedule: Schedule,
    clean_price: BondPrice,
}

impl FinalCouponPeriodVars {
    fn new() -> Self {
        let issue = date(1, Month::June, 2016);
        let maturity = date(1, Month::June, 2026);
        Self {
            issue,
            maturity,
            settlement: date(5, Month::March, 2026),
            coupon_rate: 0.02125,
            day_counter: DayCounter::new(ActualActual::new(ActualActualConvention::ISMA)),
            schedule: schedule(
                issue,
                maturity,
                Frequency::Semiannual,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Unadjusted,
                DateGenerationRule::Backward,
                false,
            ),
            clean_price: BondPrice::clean(100.185),
        }
    }

    fn yield_rate(
        &self,
        bond: &Bond,
        price: BondPrice,
        compounding: Compounding,
        settlement: Date,
    ) -> Rate {
        BondFunctions::yield_rate(
            bond,
            price,
            &self.day_counter,
            compounding,
            Frequency::Semiannual,
            Some(settlement),
            settlement,
            YieldSolverOptions::default(),
        )
        .unwrap()
    }
}

#[test]
fn test_yield_in_final_coupon_period() {
    // Settling in the final coupon period, the last coupon and the
    // redemption both fall at maturity: with one period left, both mixed
    // conventions describe the same simple period. Excel and Bloomberg
    // agree on 1.349867886%.
    let vars = FinalCouponPeriodVars::new();
    let fixed = fixed_bond(
        0,
        100.0,
        vars.schedule.clone(),
        vec![vars.coupon_rate],
        vars.day_counter.clone(),
        BusinessDayConvention::Unadjusted,
        100.0,
        Some(vars.issue),
    );
    for comp in [
        Compounding::SimpleThenCompounded,
        Compounding::CompoundedThenSimple,
    ] {
        let y = vars.yield_rate(fixed.bond(), vars.clean_price, comp, vars.settlement);
        check_value(y, 0.013498678862, 1e-9, &format!("{comp:?} yield"));
    }
}

#[test]
fn test_yield_in_final_coupon_period_with_late_redemption() {
    // The redemption is paid three days after the final coupon:
    // SimpleThenCompounded discounts simply to the final coupon and
    // compounds over the gap, CompoundedThenSimple the other way round.
    let vars = FinalCouponPeriodVars::new();
    let mut leg = FixedRateLeg::new(vars.schedule.clone())
        .with_notionals(vec![100.0])
        .with_coupon_rate(
            vars.coupon_rate,
            vars.day_counter.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .with_payment_adjustment(BusinessDayConvention::Unadjusted)
        .build()
        .unwrap();
    let redemption_date = vars.maturity + 3;
    leg.push(Arc::new(Redemption::new(100.0, redemption_date).unwrap()));
    let bond = Bond::with_redemption_flow(
        0,
        Calendar::new(NullCalendar::new()),
        100.0,
        Some(redemption_date),
        Some(vars.issue),
        leg,
    )
    .unwrap();
    let stc = vars.yield_rate(
        &bond,
        vars.clean_price,
        Compounding::SimpleThenCompounded,
        vars.settlement,
    );
    check_value(stc, 0.013059382713, 1e-9, "simple-then-compounded yield");
    // the closed form dirty = D_compounded(t1) (coupon + 100 D_simple(t2))
    let cts = vars.yield_rate(
        &bond,
        vars.clean_price,
        Compounding::CompoundedThenSimple,
        vars.settlement,
    );
    check_value(cts, 0.013079316928, 1e-9, "compounded-then-simple yield");
    check_sensitivities(
        &bond,
        &vars.day_counter,
        vars.settlement,
        stc,
        Compounding::SimpleThenCompounded,
        "simple-then-compounded",
    );
    check_sensitivities(
        &bond,
        &vars.day_counter,
        vars.settlement,
        cts,
        Compounding::CompoundedThenSimple,
        "compounded-then-simple",
    );
    // after the final coupon only the redemption is left: its interval is
    // both first and last, so both conventions are simple; two days from a
    // par redemption a clean 99.99 yields 365/2 * 0.01/99.99 (on the faked
    // one-year quasi-period)
    let after = date(2, Month::June, 2026);
    let late = BondPrice::clean(99.99);
    let late_stc = vars.yield_rate(&bond, late, Compounding::SimpleThenCompounded, after);
    check_value(
        late_stc,
        0.018251825183,
        1e-9,
        "simple-then-compounded yield after the final coupon",
    );
    let late_cts = vars.yield_rate(&bond, late, Compounding::CompoundedThenSimple, after);
    check_value(
        late_cts,
        late_stc,
        1e-12,
        "compounded-then-simple yield with one interval remaining",
    );
}

fn long_first_coupon_dates() -> Vec<Date> {
    vec![
        date(1, Month::January, 2026),
        date(1, Month::January, 2027),
        date(1, Month::July, 2027),
        date(1, Month::January, 2028),
        date(1, Month::July, 2028),
        date(1, Month::January, 2029),
    ]
}

/// Accrued, clean prices under both mixed conventions, the round trip back
/// to 5% (from a 2% guess) and the risk measures.
fn check_long_first_coupon_bond(
    bond: &Bond,
    dc: &DayCounter,
    settlement: Date,
    accrued: Real,
    price_stc: Real,
    price_cts: Real,
) {
    let calculated = BondFunctions::accrued_amount(bond, Some(settlement), settlement).unwrap();
    check_value(calculated, accrued, 1e-8, "accrued interest");
    for (comp, expected) in [
        (Compounding::SimpleThenCompounded, price_stc),
        (Compounding::CompoundedThenSimple, price_cts),
    ] {
        let y = rate(0.05, dc, comp, Frequency::Semiannual);
        let price = BondFunctions::clean_price(bond, &y, Some(settlement), settlement).unwrap();
        check_value(price, expected, 1e-8, &format!("{comp:?} price"));
        let back = BondFunctions::yield_rate(
            bond,
            BondPrice::clean(expected),
            dc,
            comp,
            Frequency::Semiannual,
            Some(settlement),
            settlement,
            YieldSolverOptions {
                accuracy: 1e-10,
                max_iterations: 100,
                guess: 0.02,
            },
        )
        .unwrap();
        check_value(back, 0.05, 1e-9, &format!("{comp:?} yield"));
        check_sensitivities(bond, dc, settlement, 0.05, comp, &format!("{comp:?}"));
    }
}

#[test]
fn test_yield_with_long_first_coupon() {
    // Settled on its dated date, the first coupon spans a full year
    // (w = 2 periods) with no accrued; at 5% the flows left at the first
    // coupon come to 105, so each convention is one step over the stub:
    // 105 / (1 + w y/m) = 100 and 105 (1 + y/m)^-w = 99.9405116002.
    let issue = date(1, Month::January, 2026);
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISMA));
    let sch = Schedule::from_dates(
        long_first_coupon_dates(),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();
    let fixed = fixed_bond(
        0,
        100.0,
        sch,
        vec![0.05],
        dc.clone(),
        BusinessDayConvention::Unadjusted,
        100.0,
        Some(issue),
    );
    check_long_first_coupon_bond(fixed.bond(), &dc, issue, 0.0, 100.0, 99.9405116002);
    // 90 days into the long first coupon (bare dates: Act/365-like
    // fractions without reference periods)
    check_long_first_coupon_bond(
        fixed.bond(),
        &dc,
        date(1, Month::April, 2026),
        1.2328767123,
        99.9552420996,
        99.9320683103,
    );
}

#[test]
fn test_yield_with_long_first_coupon_and_quasi_periods() {
    // The same bond with its schedule tagged with its tenor and its first
    // period irregular: ActualActual(ISMA) uses the quasi-coupon periods.
    let issue = date(1, Month::January, 2026);
    let sch = Schedule::from_dates(
        long_first_coupon_dates(),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        Some(BusinessDayConvention::Unadjusted),
        Some(Period::from_frequency(Frequency::Semiannual).unwrap()),
        Some(DateGenerationRule::Backward),
        Some(false),
        vec![false, true, true, true, true],
    )
    .unwrap();
    let dc =
        DayCounter::new(ActualActual::with_schedule(ActualActualConvention::ISMA, &sch).unwrap());
    let fixed = fixed_bond(
        0,
        100.0,
        sch,
        vec![0.05],
        dc.clone(),
        BusinessDayConvention::Unadjusted,
        100.0,
        Some(issue),
    );
    check_long_first_coupon_bond(
        fixed.bond(),
        &dc,
        date(1, Month::April, 2026),
        1.2430939227,
        99.9549891444,
        99.9320607612,
    );
}

// ---------------------------------------------------------------------------
// Rust-only checks of the bond base, its functions and the engines.

use rustingale_cashflows::{AmortizingPayment, downcast_cashflow};
use rustingale_instruments::Instrument;

/// A 4-year semiannual 4% Actual/360 bond issued 15 January 2020 on
/// TARGET, with `notionals` per period.
fn simple_schedule() -> Schedule {
    schedule(
        date(15, Month::January, 2020),
        date(15, Month::January, 2024),
        Frequency::Semiannual,
        Calendar::new(Target::new()),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
    )
}

fn coupon_leg(notionals: Vec<Real>) -> rustingale_cashflows::Leg {
    FixedRateLeg::new(simple_schedule())
        .with_notionals(notionals)
        .with_coupon_rate(
            0.04,
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn test_bond_notional_schedule_and_redemptions() {
    // 100 for two periods, 60 for three and one close to it, then 20
    let nominal = 60.0 * (1.0 + 1.0e-15);
    let bond = Bond::new(
        2,
        Calendar::new(Target::new()),
        None,
        coupon_leg(vec![100.0, 100.0, 60.0, 60.0, 60.0, nominal, 20.0, 20.0]),
    )
    .unwrap();
    assert_eq!(bond.notionals(), &[100.0, 60.0, 20.0, 0.0]);
    let (d1, d2, d3) = (
        date(15, Month::January, 2021),
        // a Sunday: paid on Monday
        date(16, Month::January, 2023),
        date(15, Month::January, 2024),
    );
    assert_eq!(bond.notional_dates(), &[d1, d2, d3]);
    // the notional changes after each payment date
    assert_eq!(bond.notional(d1 - 1), 100.0);
    assert_eq!(bond.notional(d1), 60.0);
    assert_eq!(bond.notional(d2), 20.0);
    assert_eq!(bond.notional(d3), 0.0);
    assert_eq!(bond.notional(d3 + 1), 0.0);
    assert!(bond.is_tradable(d3 - 1));
    assert!(!bond.is_tradable(d3));
    // amortizing payments of the changes, then the redemption
    let redemptions = bond.redemptions();
    assert_eq!(redemptions.len(), 3);
    let eval = date(1, Month::January, 2020);
    for (flow, (d, amount)) in redemptions.iter().zip([(d1, 40.0), (d2, 40.0), (d3, 20.0)]) {
        assert_eq!(flow.date(), d);
        assert!((flow.amount(eval).unwrap() - amount).abs() < 1e-12);
    }
    assert!(downcast_cashflow::<AmortizingPayment>(&*redemptions[1]).is_some());
    assert!(downcast_cashflow::<Redemption>(&*redemptions[2]).is_some());
    let err = bond.redemption().map(|_| ()).unwrap_err().to_string();
    assert!(
        err.contains("multiple redemption cash flows given"),
        "{err}"
    );
    // each coupon comes before the payment on its date
    let cashflows = bond.cashflows();
    assert_eq!(cashflows.len(), 11);
    assert!(cashflows.windows(2).all(|w| w[0].date() <= w[1].date()));
    assert!(cashflows[1].as_coupon().is_some() && cashflows[2].as_coupon().is_none());
    assert_eq!(bond.maturity_date(), Some(d3));
    assert_eq!(bond.start_date(), Some(date(15, Month::January, 2020)));
}

#[test]
fn test_bond_redemption_percentages() {
    // one redemption percentage per change, the last one repeating (C++ skips
    // the first of several)
    let leg = coupon_leg(vec![100.0, 60.0, 30.0]);
    let bond = Bond::from_coupons(
        0,
        Calendar::new(Target::new()),
        None,
        date(15, Month::January, 2024),
        leg.clone(),
        &[50.0, 90.0],
    )
    .unwrap();
    let eval = date(1, Month::January, 2020);
    let amounts: Vec<Real> = bond
        .redemptions()
        .iter()
        .map(|r| r.amount(eval).unwrap())
        .collect();
    // 50% of 40, then 90% of 30, then 90% of the rest
    let expected = [20.0, 27.0, 27.0];
    for (a, e) in amounts.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "{amounts:?}");
    }
    // a single percentage applies to every change
    let single = Bond::from_coupons(
        0,
        Calendar::new(Target::new()),
        None,
        date(15, Month::January, 2024),
        leg,
        &[50.0],
    )
    .unwrap();
    let amounts: Vec<Real> = single
        .redemptions()
        .iter()
        .map(|r| r.amount(eval).unwrap())
        .collect();
    assert!(
        (amounts[0] - 20.0).abs() < 1e-12 && (amounts[2] - 15.0).abs() < 1e-12,
        "{amounts:?}"
    );
    // with no coupon at all
    let err = Bond::from_coupons(
        0,
        Calendar::new(Target::new()),
        None,
        date(15, Month::January, 2024),
        Vec::new(),
        &[],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("no coupons provided"), "{err}");
}

#[test]
fn test_bond_issue_date_and_redemption_flow() {
    let leg = coupon_leg(vec![100.0]);
    let err = Bond::new(
        2,
        Calendar::new(Target::new()),
        Some(date(15, Month::July, 2020)),
        leg.clone(),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("must be earlier than first payment date"),
        "{err}"
    );
    assert!(
        Bond::new(
            2,
            Calendar::new(Target::new()),
            Some(date(14, Month::July, 2020)),
            leg.clone()
        )
        .is_ok()
    );
    // the coupons before the redemption are sorted
    let mut flows: rustingale_cashflows::Leg = leg.into_iter().rev().collect();
    flows.push(Arc::new(
        Redemption::new(100.0, date(15, Month::January, 2024)).unwrap(),
    ));
    let bond =
        Bond::with_redemption_flow(2, Calendar::new(Target::new()), 100.0, None, None, flows)
            .unwrap();
    assert!(
        bond.cashflows()
            .windows(2)
            .all(|w| w[0].date() <= w[1].date())
    );
    assert_eq!(bond.maturity_date(), Some(date(15, Month::January, 2024)));
    assert_eq!(bond.notionals(), &[100.0, 0.0]);
    assert!(bond.redemption().is_ok());
    // settlement is never before issue
    let issued = Bond::new(
        2,
        Calendar::new(Target::new()),
        Some(date(1, Month::June, 2020)),
        coupon_leg(vec![100.0]),
    )
    .unwrap();
    assert_eq!(
        issued.settlement_date(date(1, Month::March, 2020)).unwrap(),
        date(1, Month::June, 2020)
    );
    assert_eq!(
        issued.settlement_date(date(1, Month::July, 2020)).unwrap(),
        date(3, Month::July, 2020)
    );
}

/// The simple bond on a flat 3% curve, valued on 1 March 2021.
fn priced_simple_bond() -> (FixedRateBond, Arc<dyn YieldTermStructure>, Date) {
    let today = date(1, Month::March, 2021);
    let bond = fixed_bond(
        2,
        1_000_000.0,
        simple_schedule(),
        vec![0.04],
        DayCounter::new(Actual360::new()),
        BusinessDayConvention::Following,
        100.0,
        None,
    );
    (
        bond,
        flat_rate(today, 0.03, DayCounter::new(Actual360::new())),
        today,
    )
}

#[test]
fn test_bond_prices_from_results() {
    let (fixed, curve, today) = priced_simple_bond();
    let bond = fixed.bond();
    let engine = DiscountingBondEngine::new(Arc::clone(&curve), today);
    let results = engine.calculate(&fixed).unwrap();
    let settlement = bond.settlement_date(today).unwrap();
    let dirty = bond.dirty_price(&results, today).unwrap();
    assert!((dirty - results.settlement_value * 100.0 / 1_000_000.0).abs() < 1e-12);
    let accrued = bond.accrued_amount(None, today).unwrap();
    assert!((bond.clean_price(&results, today).unwrap() - (dirty - accrued)).abs() < 1e-12);
    // the settlement value of a trade at a clean price
    let value = bond.settlement_value_at(99.0, today).unwrap();
    assert!((value - (99.0 + accrued) / 100.0 * 1_000_000.0).abs() < 1e-6);
    // the dirty price and BPS on the curve
    let npv = CashFlows::npv(
        bond.cashflows(),
        &*curve,
        false,
        Some(settlement),
        Some(settlement),
        today,
    )
    .unwrap();
    let from_curve = BondFunctions::dirty_price_from_curve(bond, &*curve, None, today).unwrap();
    assert!((from_curve - npv * 100.0 / 1_000_000.0).abs() < 1e-10);
    assert!((from_curve - dirty).abs() < 1e-10);
    let bps = CashFlows::bps(
        bond.cashflows(),
        &*curve,
        false,
        Some(settlement),
        Some(settlement),
        today,
    )
    .unwrap();
    let bps_from_curve = BondFunctions::bps_from_curve(bond, &*curve, None, today).unwrap();
    assert!((bps_from_curve - bps * 100.0 / 1_000_000.0).abs() < 1e-14);
    // the yields of the engine's clean and dirty prices
    let dc = DayCounter::new(Actual360::new());
    let (comp, freq) = (Compounding::Compounded, Frequency::Semiannual);
    for price_type in [
        rustingale_termstructures::yields::BondPriceType::Clean,
        rustingale_termstructures::yields::BondPriceType::Dirty,
    ] {
        let y = bond
            .yield_rate(&results, &dc, comp, freq, price_type, today)
            .unwrap();
        let exact = BondFunctions::yield_rate(
            bond,
            BondPrice::dirty(dirty),
            &dc,
            comp,
            freq,
            None,
            today,
            YieldSolverOptions {
                accuracy: 1e-14,
                ..YieldSolverOptions::default()
            },
        )
        .unwrap();
        assert!((y - exact).abs() < 1e-8, "{price_type:?}: {y} vs {exact}");
    }
    // prices at a yield
    let ir = rate(0.035, &dc, comp, freq);
    let clean = bond.clean_price_from_yield(&ir, settlement, today).unwrap();
    let dirty_at = bond.dirty_price_from_yield(&ir, settlement, today).unwrap();
    assert!((dirty_at - clean - accrued).abs() < 1e-10);
    let back = bond
        .yield_from_price(
            BondPrice::clean(clean),
            &dc,
            comp,
            freq,
            settlement,
            today,
            YieldSolverOptions::default(),
        )
        .unwrap();
    assert!((back - 0.035).abs() < 1e-9);
}

#[test]
fn test_bond_after_maturity() {
    let (fixed, curve, _) = priced_simple_bond();
    let bond = fixed.bond();
    let after = date(1, Month::February, 2024);
    let dc = DayCounter::new(Actual360::new());
    let ir = rate(0.035, &dc, Compounding::Compounded, Frequency::Semiannual);
    // nothing outstanding: no accrued, no price, no yield
    assert_eq!(bond.accrued_amount(Some(after), after).unwrap(), 0.0);
    assert_eq!(
        BondFunctions::accrued_amount(bond, Some(after), after).unwrap(),
        0.0
    );
    assert_eq!(bond.dirty_price_from_yield(&ir, after, after).unwrap(), 0.0);
    let y = bond
        .yield_from_price(
            BondPrice::clean(100.0),
            &dc,
            Compounding::Compounded,
            Frequency::Semiannual,
            after,
            after,
            YieldSolverOptions::default(),
        )
        .unwrap();
    assert_eq!(y, 0.0);
    let err = BondFunctions::clean_price(bond, &ir, Some(after), after)
        .unwrap_err()
        .to_string();
    assert!(err.contains("non tradable at"), "{err}");
    let err = BondFunctions::dirty_price_from_curve(bond, &*curve, Some(after), after)
        .unwrap_err()
        .to_string();
    assert!(err.contains("non tradable at"), "{err}");
    // an expired bond is worth nothing to either engine
    let engine = DiscountingBondEngine::new(flat_rate(after, 0.03, dc.clone()), after);
    assert!(fixed.is_expired(after).unwrap());
    let results = engine.calculate(&fixed).unwrap();
    assert_eq!((results.value, results.settlement_value), (0.0, 0.0));
}

#[test]
fn test_fixed_rate_bond_options() {
    let sch = simple_schedule();
    let a360 = DayCounter::new(Actual360::new());
    let base = FixedRateBondTerms::new(2, 100.0, sch.clone(), vec![0.04], a360.clone());
    let plain = FixedRateBond::new(base.clone()).unwrap();
    assert_eq!(plain.frequency(), Frequency::Semiannual);
    assert_eq!(plain.day_counter(), &a360);
    assert!(plain.first_period_day_counter().is_none());
    let eval = date(1, Month::January, 2020);
    let first_amount = |bond: &FixedRateBond| bond.bond().cashflows()[0].amount(eval).unwrap();
    // a different day counter for the first period only
    let mut terms = base.clone();
    terms.first_period_day_counter = Some(DayCounter::new(Actual365Fixed::new()));
    let first = FixedRateBond::new(terms).unwrap();
    assert!((first_amount(&first) - 4.0 * 182.0 / 365.0).abs() < 1e-12);
    assert!((first_amount(&plain) - 4.0 * 182.0 / 360.0).abs() < 1e-12);
    // the payment calendar: 15 January 2022 is a Saturday, paid on Monday
    // on TARGET, on the Saturday on a null calendar
    let mut terms = base.clone();
    terms.payment_calendar = Some(Calendar::new(NullCalendar::new()));
    let null_paid = FixedRateBond::new(terms).unwrap();
    let pays_on =
        |bond: &FixedRateBond, d: Date| bond.bond().cashflows().iter().any(|cf| cf.date() == d);
    assert!(pays_on(&plain, date(17, Month::January, 2022)));
    assert!(pays_on(&null_paid, date(15, Month::January, 2022)));
    assert_eq!(
        null_paid.bond().calendar(),
        &Calendar::new(NullCalendar::new())
    );
    // the redemption percentage
    let mut terms = base.clone();
    terms.redemption = 101.5;
    let premium = FixedRateBond::new(terms).unwrap();
    assert!((premium.bond().redemption().unwrap().amount(eval).unwrap() - 101.5).abs() < 1e-12);
    // an ex-coupon period needs its calendar
    let mut terms = base;
    terms.ex_coupon = Some(ExCoupon::new(Period::new(7, TimeUnit::Days)));
    let err = FixedRateBond::new(terms)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(err.contains("no ex-coupon calendar given"), "{err}");
}

#[test]
fn test_floating_rate_bond_ex_coupon_calendar() {
    // without a calendar, the ex-coupon period is counted on the
    // schedule's: 6 business days before Monday 17 January 2022 on TARGET
    let index = Arc::new(
        USDLibor::with_forwarding(
            Period::new(6, TimeUnit::Months),
            Some(flat_rate(
                date(1, Month::January, 2020),
                0.02,
                DayCounter::new(Actual360::new()),
            )),
        )
        .unwrap()
        .into_ibor(),
    );
    let make = |ex: ExCoupon| {
        let mut terms = FloatingRateBondTerms::new(
            2,
            100.0,
            simple_schedule(),
            Arc::clone(&index),
            DayCounter::new(Actual360::new()),
        );
        terms.ex_coupon = Some(ex);
        FloatingRateBond::new(terms).unwrap()
    };
    let ex_date = |bond: &FloatingRateBond| {
        bond.bond()
            .cashflows()
            .iter()
            .find(|cf| cf.date() == date(17, Month::January, 2022))
            .and_then(|cf| cf.ex_coupon_date())
            .unwrap()
    };
    let six_days = Period::new(6, TimeUnit::Days);
    assert_eq!(
        ex_date(&make(ExCoupon::new(six_days))),
        date(7, Month::January, 2022)
    );
    assert_eq!(
        ex_date(&make(
            ExCoupon::new(six_days).with_calendar(Calendar::new(NullCalendar::new()))
        )),
        date(11, Month::January, 2022)
    );
}

#[test]
fn test_risky_bond_settlement_value() {
    // a coupon paid between the valuation and settlement dates counts in
    // the value but not in the settlement value
    let today = date(13, Month::July, 2021);
    let fixed = fixed_bond(
        3,
        100.0,
        simple_schedule(),
        vec![0.04],
        DayCounter::new(Actual360::new()),
        BusinessDayConvention::Following,
        100.0,
        None,
    );
    let settlement = fixed.bond().settlement_date(today).unwrap();
    assert!(settlement > date(15, Month::July, 2021));
    let default_curve: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        FlatHazardRate::from_settlement_days(
            today,
            0,
            Calendar::new(Target::new()),
            0.0,
            DayCounter::new(Actual360::new()),
        )
        .unwrap(),
    );
    let curve = flat_rate(today, 0.03, DayCounter::new(Actual360::new()));
    let risky = RiskyBondEngine::new(default_curve, 0.4, Arc::clone(&curve), today)
        .calculate(&fixed)
        .unwrap();
    // with no default risk, the discounting engine's values
    let riskless = DiscountingBondEngine::new(curve, today)
        .calculate(&fixed)
        .unwrap();
    assert!((risky.value - riskless.value).abs() < 1e-10);
    assert!((risky.settlement_value - riskless.settlement_value).abs() < 1e-10);
    assert!(risky.value > risky.settlement_value * 0.99 + 1.0);
}

#[test]
fn test_cash_flow_yield_checks_and_simple_duration() {
    let (fixed, _, today) = priced_simple_bond();
    let leg = fixed.bond().cashflows();
    let dc = DayCounter::new(Actual360::new());
    let (comp, freq) = (Compounding::Compounded, Frequency::Semiannual);
    let s = fixed.bond().settlement_date(today).unwrap();
    // flows of one sign cannot be worth nothing
    for target in [0.0, -1000.0] {
        let err = CashFlows::yield_rate(
            leg, target, &dc, comp, freq, false, s, s, today, 1e-10, 100, 0.05,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("cannot result in the given market price"),
            "{err}"
        );
    }
    // Newton converges in a handful of steps from a close guess
    let y = rate(0.035, &dc, comp, freq);
    let npv = CashFlows::npv_yield(leg, &y, false, s, s, today).unwrap();
    let solved = CashFlows::yield_rate(
        leg, npv, &dc, comp, freq, false, s, s, today, 1e-12, 6, 0.034,
    )
    .unwrap();
    assert!((solved - 0.035).abs() < 1e-10);
    // the simple duration is the time-weighted average of the discounted
    // flows, times accumulated from settlement
    let mut t = 0.0;
    let mut last = s;
    let (mut weighted, mut total) = (0.0, 0.0);
    let mut discount = 1.0;
    for cf in leg.iter().filter(|cf| cf.date() > s) {
        let c = cf.as_coupon();
        let dt = match c {
            Some(c) if last != c.accrual_start_date() => {
                let (rs, re) = (
                    Some(c.reference_period_start()),
                    Some(c.reference_period_end()),
                );
                dc.year_fraction_with_ref(c.accrual_start_date(), cf.date(), rs, re)
                    - dc.year_fraction_with_ref(c.accrual_start_date(), last, rs, re)
            }
            Some(c) => dc.year_fraction_with_ref(
                last,
                cf.date(),
                Some(c.reference_period_start()),
                Some(c.reference_period_end()),
            ),
            None => dc.year_fraction(last, cf.date()),
        };
        t += dt;
        discount *= y.discount_factor(dt).unwrap();
        let amount = cf.amount(today).unwrap();
        weighted += t * amount * discount;
        total += amount * discount;
        last = cf.date();
    }
    let simple = CashFlows::duration(leg, &y, DurationType::Simple, false, s, s, today).unwrap();
    assert!(
        (simple - weighted / total).abs() < 1e-12,
        "{simple} vs {}",
        weighted / total
    );
    // Macaulay needs a compounded yield
    let continuous = rate(0.035, &dc, Compounding::Continuous, Frequency::Annual);
    let err = CashFlows::duration(leg, &continuous, DurationType::Macaulay, false, s, s, today)
        .unwrap_err()
        .to_string();
    assert!(err.contains("compounded rate required"), "{err}");
}

#[test]
fn test_z_spread_shifts_the_curve() {
    // on a flat continuous curve, a continuous zero spread is a parallel
    // shift: the z-spread price at 3% + 50bp is the price on a 3.5% curve
    let (fixed, curve, today) = priced_simple_bond();
    let bond = fixed.bond();
    let dc = DayCounter::new(Actual360::new());
    let shifted = flat_rate(today, 0.035, dc);
    for (z, flat) in [(0.005, &shifted), (0.0, &curve)] {
        let spreaded = BondFunctions::dirty_price_z_spread(
            bond,
            &*curve,
            z,
            Compounding::Continuous,
            Frequency::Annual,
            None,
            today,
        )
        .unwrap();
        let expected = BondFunctions::dirty_price_from_curve(bond, &**flat, None, today).unwrap();
        assert!(
            (spreaded - expected).abs() < 1e-10,
            "z {z}: {spreaded} vs {expected}"
        );
    }
}
