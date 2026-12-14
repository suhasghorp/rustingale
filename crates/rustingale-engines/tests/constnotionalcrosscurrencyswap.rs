//! Port of QuantLib `test-suite/constnotionalcrosscurrencyswap.cpp`.
//!
//! C++ sets the global evaluation date to 11 September 2018; here it is
//! passed to the engine. The cached values are C++'s at-par Ibor coupon
//! values, the default of both libraries.

mod xccy_curves;

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FixedRateLeg, IborLeg, Leg, SimpleCashFlow};
use rustingale_core::{Compounding, Quote, Real, Result, SimpleQuote};
use rustingale_currencies::{CHFCurrency, Currency, GBPCurrency, TRYCurrency, USDCurrency};
use rustingale_engines::DiscountingConstNotionalCrossCurrencySwapEngine;
use rustingale_indexes::ibor::{GBPLibor, USDLibor};
use rustingale_instruments::{
    ConstNotionalCrossCurrencySwap, CrossCurrencySwap, CrossCurrencySwapResults, PricingEngine,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, Switzerland, Turkey, UnitedKingdom, UnitedStates,
    UnitedStatesMarket,
};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

fn today() -> Date {
    Date::new(11, Month::September, 2018).unwrap()
}

fn us() -> Calendar {
    Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement))
}

fn joint(calendars: Vec<Calendar>) -> Calendar {
    Calendar::new(JointCalendar::new(
        calendars,
        JointCalendarRule::JoinHolidays,
    ))
}

/// C++'s `CommonVars` schedule: from two business days after today to five
/// years after it, on `calendar`.
fn schedule(
    calendar: &Calendar,
    tenor: Period,
    convention: BusinessDayConvention,
    rule: DateGenerationRule,
) -> Result<Schedule> {
    let start = calendar.advance(
        today(),
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let end = calendar.advance(
        today(),
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    Schedule::new(
        start,
        end,
        tenor,
        calendar.clone(),
        convention,
        convention,
        rule,
        false,
        None,
        None,
    )
}

fn dc() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

/// Adds C++'s hand-made notional exchanges: paid on `start`, received with
/// the last coupon.
fn with_exchanges(mut leg: Leg, nominal: Real, start: Date) -> Result<Leg> {
    let end = leg.last().expect("coupons").date();
    leg.insert(
        0,
        Arc::new(SimpleCashFlow::new(-nominal, start)?) as Arc<dyn CashFlow>,
    );
    leg.push(Arc::new(SimpleCashFlow::new(nominal, end)?));
    Ok(leg)
}

fn fixed_leg(
    schedule: &Schedule,
    nominal: Real,
    rate: Real,
    payment_convention: BusinessDayConvention,
    calendar: &Calendar,
) -> Result<Leg> {
    FixedRateLeg::new(schedule.clone())
        .with_notional(nominal)
        .with_coupon_rates(&[rate], dc(), Compounding::Simple, Frequency::Annual)?
        .with_payment_adjustment(payment_convention)
        .with_payment_calendar(calendar.clone())
        .build()
}

fn engine(
    foreign: Currency,
    foreign_curve: Arc<dyn YieldTermStructure>,
    spot_fx: Real,
) -> DiscountingConstNotionalCrossCurrencySwapEngine {
    DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        xccy_curves::usd_discount(),
        foreign,
        foreign_curve,
        Arc::new(SimpleQuote::new(1.0 / spot_fx)) as Arc<dyn Quote>,
        today(),
    )
}

#[track_caller]
fn check(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "failed to reproduce {what}: expected {expected}, calculated {calculated}, error {}",
        (calculated - expected).abs()
    );
}

/// The checks every C++ case makes; `spot_on_leg` scales the in-currency
/// values of the foreign leg.
fn check_results(
    results: &CrossCurrencySwapResults,
    npv: Real,
    legs: [(Real, Real); 2],
    foreign_leg: usize,
    spot_fx: Real,
) -> Result<()> {
    let tolerance = 0.01;
    check("NPV", results.value(), npv, tolerance);
    for (j, (leg_npv, leg_bps)) in legs.into_iter().enumerate() {
        let fx = if j == foreign_leg { spot_fx } else { 1.0 };
        check(
            &format!("leg {j} NPV"),
            results.leg_npv(j)?,
            leg_npv,
            tolerance,
        );
        check(
            &format!("leg {j} BPS"),
            results.leg_bps(j)?,
            leg_bps,
            tolerance,
        );
        check(
            &format!("leg {j} inCcyNPV"),
            results.in_ccy_leg_npv(j)?,
            leg_npv * fx,
            tolerance * fx,
        );
        check(
            &format!("leg {j} inCcyBPS"),
            results.in_ccy_leg_bps(j)?,
            leg_bps * fx,
            tolerance * fx,
        );
    }
    Ok(())
}

fn fix_fix_swap(nominal: Real, spot_fx: Real) -> Result<ConstNotionalCrossCurrencySwap> {
    let calendar = joint(vec![us(), Calendar::new(Switzerland::new())]);
    let convention = BusinessDayConvention::Following;
    let schedule = schedule(
        &calendar,
        months(3),
        convention,
        DateGenerationRule::Forward,
    )?;
    let start = calendar.adjust(schedule.dates()[0], convention);
    let usd = fixed_leg(&schedule, nominal, 0.0575, convention, &calendar)?;
    let chf = fixed_leg(&schedule, nominal * spot_fx, 0.0201, convention, &calendar)?;
    Ok(CrossCurrencySwap::new(
        with_exchanges(usd, nominal, start)?,
        USDCurrency::new(),
        with_exchanges(chf, nominal * spot_fx, start)?,
        CHFCurrency::new(),
    ))
}

#[test]
fn fix_fix_xccy_swap_pricing() -> Result<()> {
    let spot_fx = 1.22;
    let swap = fix_fix_swap(125_000_000.0, spot_fx)?;
    let results =
        engine(CHFCurrency::new(), xccy_curves::chf_discount(), spot_fx).calculate(&swap)?;
    check_results(
        &results,
        -21_108_172.67,
        [(-17_892_458.36, -58_317.61), (-3_215_714.30, 58_542.62)],
        1,
        spot_fx,
    )
}

#[test]
fn float_fix_xccy_swap_pricing() -> Result<()> {
    let nominal = 10_000_000.0;
    let spot_fx = 6.4304;
    let calendar = joint(vec![
        us(),
        Calendar::new(UnitedKingdom::default()),
        Calendar::new(Turkey::new()),
    ]);
    let convention = BusinessDayConvention::ModifiedFollowing;
    let payment_convention = BusinessDayConvention::Following;
    let rule = DateGenerationRule::Backward;
    let float_schedule = schedule(&calendar, months(3), convention, rule)?;
    let fixed_schedule = schedule(&calendar, months(12), convention, rule)?;

    let try_leg = fixed_leg(
        &fixed_schedule,
        nominal * spot_fx,
        0.249,
        payment_convention,
        &calendar,
    )?;
    let start = calendar.adjust(fixed_schedule.dates()[0], convention);
    let try_leg = with_exchanges(try_leg, nominal * spot_fx, start)?;

    let libor = Arc::new(
        USDLibor::with_forwarding(months(3), Some(xccy_curves::usd_projection()))?.into_ibor(),
    );
    let usd_leg = IborLeg::new(float_schedule.clone(), libor)
        .with_notional(nominal)
        .with_payment_adjustment(payment_convention)
        .with_payment_calendar(calendar.clone())
        .build()?;
    let start = calendar.adjust(float_schedule.dates()[0], convention);
    let usd_leg = with_exchanges(usd_leg, nominal, start)?;

    let swap = CrossCurrencySwap::new(try_leg, TRYCurrency::new(), usd_leg, USDCurrency::new());
    let results =
        engine(TRYCurrency::new(), xccy_curves::try_discount(), spot_fx).calculate(&swap)?;
    check_results(
        &results,
        218_961.99,
        [(77_054.99, -2_591.34), (141_906.99, 4_730.19)],
        0,
        spot_fx,
    )
}

#[test]
fn float_float_xccy_swap_pricing() -> Result<()> {
    let nominal = 125_000_000.0;
    let spot_fx = 1.35;
    let calendar = joint(vec![us(), Calendar::new(UnitedKingdom::default())]);
    let convention = BusinessDayConvention::Following;
    let schedule = schedule(
        &calendar,
        months(3),
        convention,
        DateGenerationRule::Forward,
    )?;
    let start = calendar.adjust(schedule.dates()[0], BusinessDayConvention::Following);
    let float_leg = |index, nominal| {
        IborLeg::new(schedule.clone(), index)
            .with_notional(nominal)
            .with_payment_adjustment(convention)
            .with_payment_calendar(calendar.clone())
            .build()
    };
    let usd_libor = Arc::new(
        USDLibor::with_forwarding(months(3), Some(xccy_curves::usd_projection()))?.into_ibor(),
    );
    let gbp_libor = Arc::new(
        GBPLibor::with_forwarding(months(3), Some(xccy_curves::gbp_projection()))?.into_ibor(),
    );
    let usd = with_exchanges(float_leg(usd_libor, nominal)?, nominal, start)?;
    let gbp = with_exchanges(
        float_leg(gbp_libor, nominal * spot_fx)?,
        nominal * spot_fx,
        start,
    )?;

    let swap = CrossCurrencySwap::new(usd, USDCurrency::new(), gbp, GBPCurrency::new());
    let results =
        engine(GBPCurrency::new(), xccy_curves::gbp_discount(), spot_fx).calculate(&swap)?;
    check_results(
        &results,
        0.0,
        [(-1_773_829.64, -59_127.58), (1_773_829.64, 58_317.61)],
        1,
        spot_fx,
    )
}

// Rust-only tests of the engine and the instruments.

fn flat(reference: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(
        rustingale_termstructures::yields::FlatForward::continuous(reference, rate, dc()).unwrap(),
    )
}

fn flat_engine(spot_fx: Real) -> DiscountingConstNotionalCrossCurrencySwapEngine {
    DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        flat(today(), 0.03),
        CHFCurrency::new(),
        flat(today(), 0.01),
        Arc::new(SimpleQuote::new(spot_fx)) as Arc<dyn Quote>,
        today(),
    )
}

fn error_message<T: std::fmt::Debug>(result: Result<T>) -> String {
    result.expect_err("expected an error").to_string()
}

#[test]
fn engine_errors() -> Result<()> {
    let swap = fix_fix_swap(1_000_000.0, 1.0)?;
    let later = today() + Period::new(1, TimeUnit::Days);
    let earlier = today() - Period::new(1, TimeUnit::Days);

    let mismatched = DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        flat(today(), 0.03),
        CHFCurrency::new(),
        flat(later, 0.01),
        Arc::new(SimpleQuote::new(1.0)) as Arc<dyn Quote>,
        today(),
    );
    assert!(
        error_message(mismatched.calculate(&swap))
            .contains("Term structures should have the same reference date.")
    );
    let settlement = flat_engine(1.0).with_settlement_date(earlier);
    assert!(
        error_message(settlement.calculate(&swap)).contains(&format!(
            "Settlement date ({earlier}) cannot be before discount curve reference date ({})",
            today()
        ))
    );
    let npv_date = flat_engine(1.0).with_npv_date(earlier);
    assert!(error_message(npv_date.calculate(&swap)).contains("NPV date ("));
    let fx_date = flat_engine(1.0).with_spot_fx_settle_date(earlier);
    assert!(error_message(fx_date.calculate(&swap)).contains("FX settlement date ("));

    // the second leg's currency is neither the domestic nor the foreign one
    let usd_gbp = CrossCurrencySwap::new(
        swap.swap().legs()[0].clone(),
        USDCurrency::new(),
        swap.swap().legs()[1].clone(),
        GBPCurrency::new(),
    );
    let message = error_message(flat_engine(1.0).calculate(&usd_gbp));
    assert!(
        message.starts_with("invalid operation: 2nd leg: ")
            && message.contains("leg ccy (GBP) must be domesticCcy (USD) or foreignCcy (CHF)"),
        "{message}"
    );
    // a broken first leg is reported as such
    let gbp_usd = CrossCurrencySwap::new(
        swap.swap().legs()[0].clone(),
        GBPCurrency::new(),
        swap.swap().legs()[1].clone(),
        USDCurrency::new(),
    );
    assert!(
        error_message(flat_engine(1.0).calculate(&gbp_usd))
            .contains("1st leg: invalid argument: leg ccy (GBP)")
    );

    assert!(error_message(swap.leg_currency(2)).contains("leg# 2 doesn't exist!"));
    assert_eq!(swap.leg_currency(1)?, &CHFCurrency::new());
    assert_eq!(swap.currencies().len(), 2);
    let sizes = CrossCurrencySwap::from_legs(
        swap.swap().legs().to_vec(),
        &[true, false],
        vec![USDCurrency::new()],
    );
    assert!(error_message(sizes).contains("Size mismatch between payer (2) and currencies (1)"));
    let sizes = CrossCurrencySwap::from_legs(
        swap.swap().legs()[..1].to_vec(),
        &[true],
        vec![USDCurrency::new(), CHFCurrency::new()],
    );
    assert!(error_message(sizes).contains("Size mismatch between payer (1) and currencies (2)"));
    let three = CrossCurrencySwap::from_legs(
        swap.swap().legs().to_vec(),
        &[true, false],
        vec![USDCurrency::new(), CHFCurrency::new()],
    )?;
    assert_eq!(three.swap().payer_signs(), &[-1.0, 1.0]);
    let results = flat_engine(1.0).calculate(&swap)?;
    assert!(error_message(results.in_ccy_leg_npv(2)).contains("leg #2 doesn't exist!"));
    assert!(results.in_ccy_leg_bps(2).is_err());
    assert!(results.npv_date_discount(2).is_err());
    assert!(results.leg_npv(2).is_err() && results.leg_bps(2).is_err());
    Ok(())
}

#[test]
fn engine_dates_and_fx_settlement() -> Result<()> {
    let spot_fx = 1.1;
    let swap = fix_fix_swap(1_000_000.0, 1.0 / spot_fx)?;
    let base = flat_engine(spot_fx).calculate(&swap)?;
    let usd = flat(today(), 0.03);
    let chf = flat(today(), 0.01);

    // the leg in the domestic currency is never converted
    assert_eq!(base.leg_npv(0)?, base.in_ccy_leg_npv(0)?);
    assert_eq!(base.leg_npv(1)?, base.in_ccy_leg_npv(1)? * spot_fx);
    assert_eq!(base.leg_bps(1)?, base.in_ccy_leg_bps(1)? * spot_fx);
    assert_eq!(base.value(), base.leg_npv(0)? + base.leg_npv(1)?);
    assert_eq!(base.swap.valuation_date, Some(today()));
    assert_eq!(base.npv_date_discount(0)?, 1.0);
    assert_eq!(base.npv_date_discount(1)?, 1.0);
    assert_eq!(base.swap.npv_date_discount, None);
    let start = swap.swap().legs()[1][0].date();
    let end = swap.swap().legs()[1].last().unwrap().date();
    assert_eq!(
        base.swap.start_discounts[1],
        Some(chf.discount(start, false)?)
    );
    assert_eq!(base.swap.end_discounts[0], Some(usd.discount(end, false)?));
    // a paid leg is negative in both currencies
    assert!(base.in_ccy_leg_bps(0)? < 0.0 && base.in_ccy_leg_bps(1)? > 0.0);

    // a spot quote for later settlement is brought back through both curves
    let fx_date = today() + Period::new(2, TimeUnit::Days);
    let forwarded = flat_engine(spot_fx)
        .with_spot_fx_settle_date(fx_date)
        .calculate(&swap)?;
    let fx = spot_fx * usd.discount(fx_date, false)? / chf.discount(fx_date, false)?;
    assert!((forwarded.leg_npv(1)? - forwarded.in_ccy_leg_npv(1)? * fx).abs() < 1e-9);
    assert!((forwarded.leg_bps(1)? - forwarded.in_ccy_leg_bps(1)? * fx).abs() < 1e-9);
    assert_eq!(forwarded.leg_npv(0)?, base.leg_npv(0)?);
    let same_day = flat_engine(spot_fx)
        .with_spot_fx_settle_date(today())
        .calculate(&swap)?;
    assert_eq!(same_day, base);

    // values discounted to a later date
    let npv_date = today() + Period::new(1, TimeUnit::Months);
    let at_npv_date = flat_engine(spot_fx)
        .with_npv_date(npv_date)
        .calculate(&swap)?;
    assert_eq!(at_npv_date.swap.valuation_date, Some(npv_date));
    let df = chf.discount(npv_date, false)?;
    assert_eq!(at_npv_date.npv_date_discount(1)?, df);
    assert_eq!(
        at_npv_date.npv_date_discount(0)?,
        usd.discount(npv_date, false)?
    );
    assert!((at_npv_date.in_ccy_leg_npv(1)? - base.in_ccy_leg_npv(1)? / df).abs() < 1e-6);

    // a leg starting on the curves' reference date has its start discount
    let at_start = DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        flat(start, 0.03),
        CHFCurrency::new(),
        flat(start, 0.01),
        Arc::new(SimpleQuote::new(spot_fx)) as Arc<dyn Quote>,
        start,
    )
    .calculate(&swap)?;
    assert_eq!(at_start.swap.start_discounts, vec![Some(1.0); 2]);

    // the initial exchange is on the start date: excluded when settling then,
    // unless settlement-date flows are included
    let settled = flat_engine(spot_fx)
        .with_settlement_date(start)
        .calculate(&swap)?;
    let included = flat_engine(spot_fx)
        .with_settlement_date(start)
        .with_include_settlement_date_flows(true)
        .calculate(&swap)?;
    let exchange = 1_000_000.0 / spot_fx * chf.discount(start, false)?;
    assert!((included.in_ccy_leg_npv(1)? - settled.in_ccy_leg_npv(1)? + exchange).abs() < 1e-6);
    Ok(())
}

#[test]
fn expired_swap() -> Result<()> {
    let swap = fix_fix_swap(1_000_000.0, 1.0)?;
    let end = swap.swap().legs()[0].last().unwrap().date();
    let engine = DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        flat(end, 0.03),
        CHFCurrency::new(),
        flat(end, 0.01),
        Arc::new(SimpleQuote::new(1.0)) as Arc<dyn Quote>,
        end,
    );
    let results = engine.calculate(&swap)?;
    assert_eq!(results, CrossCurrencySwapResults::expired(2));
    assert_eq!(results.value(), 0.0);
    assert_eq!(results.in_ccy_leg_npv, vec![0.0; 2]);
    assert_eq!(results.npv_date_discounts, vec![0.0; 2]);
    // still alive the day before
    let before = end - Period::new(1, TimeUnit::Days);
    let alive = DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        flat(before, 0.03),
        CHFCurrency::new(),
        flat(before, 0.01),
        Arc::new(SimpleQuote::new(1.0)) as Arc<dyn Quote>,
        before,
    )
    .calculate(&swap)?;
    assert!(alive.value().abs() > 0.0);
    Ok(())
}
