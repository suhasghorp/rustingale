//! Rust-only checks of `NonstandardSwap`; C++ has no test file of its own
//! for it (its conversions are tested in `overnightindexedswap.rs` and
//! `multipleresetsswap.rs`).

use std::sync::Arc;

use rustingale_cashflows::Leg;
use rustingale_core::{QL_EPSILON, Real};
use rustingale_engines::{DiscountingSwapEngine, MakeVanillaSwap};
use rustingale_indexes::ibor::{Estr, Euribor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{
    FloatingLegIndex, NonstandardSwap, NonstandardSwapTerms, OvernightConventions, PricingEngine,
    SwapResults, SwapType, VanillaSwap,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Month, Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

struct Market {
    today: Date,
    curve: Arc<dyn YieldTermStructure>,
    index: Arc<IborIndex>,
}

fn market() -> Market {
    let today = date(15, Month::March, 2024);
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.04, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let index = Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&curve)))
            .unwrap()
            .into_ibor(),
    );
    Market {
        today,
        curve,
        index,
    }
}

fn schedule(m: &Market, months: i32) -> Schedule {
    Schedule::new(
        date(20, Month::March, 2024),
        date(20, Month::March, 2028),
        Period::new(months, TimeUnit::Months),
        m.index.fixing_calendar(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap()
}

fn thirty360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

/// A 4Y amortizing swap: annual fixed nominals 100, 75, 50, 25 and the
/// semiannual floating nominals following them.
fn amortizing_terms(m: &Market, swap_type: SwapType) -> NonstandardSwapTerms {
    NonstandardSwapTerms::new(
        swap_type,
        vec![100.0, 75.0, 50.0, 25.0],
        vec![100.0, 100.0, 75.0, 75.0, 50.0, 50.0, 25.0, 25.0],
        schedule(m, 12),
        vec![0.03, 0.035, 0.04, 0.045],
        thirty360(),
        schedule(m, 6),
        FloatingLegIndex::Ibor(Arc::clone(&m.index)),
        m.index.day_counter().clone(),
    )
}

fn price(m: &Market, swap: &NonstandardSwap) -> SwapResults {
    DiscountingSwapEngine::new(Arc::clone(&m.curve), m.today)
        .calculate(swap)
        .unwrap()
}

fn leg_value(m: &Market, leg: &Leg) -> Real {
    leg.iter()
        .map(|cf| cf.amount(m.today).unwrap() * m.curve.discount(cf.date(), false).unwrap())
        .sum()
}

#[test]
fn vanilla_conversion_keeps_legs_and_value() {
    let m = market();
    let vanilla: VanillaSwap = MakeVanillaSwap::new(
        Period::new(5, TimeUnit::Years),
        Arc::clone(&m.index),
        m.today,
    )
    .with_fixed_rate(0.035)
    .with_floating_leg_spread(0.001)
    .with_type(SwapType::Receiver)
    .build()
    .unwrap();
    let swap = NonstandardSwap::from_vanilla(&vanilla).unwrap();
    assert_eq!(swap.swap_type(), SwapType::Receiver);
    assert_eq!(swap.spread().unwrap(), 0.001);
    assert_eq!(swap.gearing().unwrap(), 1.0);
    assert_eq!(swap.fixed_leg().len(), vanilla.fixed_leg().len());
    assert_eq!(swap.fixed_rates(), vec![0.035; swap.fixed_leg().len()]);
    for (a, b) in swap.floating_leg().iter().zip(vanilla.floating_leg()) {
        assert_eq!(a.date(), b.date());
        assert!((a.amount(m.today).unwrap() - b.amount(m.today).unwrap()).abs() < 1e-12);
    }
    let engine = DiscountingSwapEngine::new(Arc::clone(&m.curve), m.today);
    let expected = engine.calculate(&vanilla).unwrap().value;
    let value = engine.calculate(&swap).unwrap().value;
    assert!(
        (value - expected).abs() < 1e-8 * expected.abs().max(1.0),
        "{value} vs {expected}"
    );
}

#[test]
fn amortizing_swap_with_capital_exchanges() {
    let m = market();
    let plain = NonstandardSwap::new(amortizing_terms(&m, SwapType::Payer)).unwrap();
    assert_eq!(plain.fixed_leg().len(), 4);
    assert_eq!(plain.floating_leg().len(), 8);

    let swap = NonstandardSwap::new(
        amortizing_terms(&m, SwapType::Payer)
            .with_intermediate_capital_exchange(true)
            .with_final_capital_exchange(true),
    )
    .unwrap();
    // a redemption of each 25 step after the coupon before it, and the
    // final 25 after the last coupon
    let amounts = |leg: &Leg, is_coupon: bool| -> Vec<(Date, Real)> {
        leg.iter()
            .filter(|cf| cf.as_coupon().is_some() == is_coupon)
            .map(|cf| (cf.date(), cf.amount(m.today).unwrap()))
            .collect()
    };
    let fixed_redemptions = amounts(swap.fixed_leg(), false);
    let fixed_coupon_dates: Vec<Date> = plain.fixed_leg().iter().map(|cf| cf.date()).collect();
    assert_eq!(
        fixed_redemptions,
        vec![
            (fixed_coupon_dates[0], 25.0),
            (fixed_coupon_dates[1], 25.0),
            (fixed_coupon_dates[2], 25.0),
            (fixed_coupon_dates[3], 25.0),
        ]
    );
    assert_eq!(swap.fixed_leg().len(), 8);
    assert!(swap.fixed_leg()[1].as_coupon().is_none());
    assert_eq!(
        swap.fixed_nominals(),
        [100.0, 100.0, 75.0, 75.0, 50.0, 50.0, 25.0, 25.0]
    );
    assert_eq!(
        swap.fixed_rates(),
        [0.03, 0.0, 0.035, 0.0, 0.04, 0.0, 0.045, 0.0]
    );
    // floating steps happen every other coupon
    assert_eq!(swap.floating_leg().len(), 12);
    let floating_redemptions = amounts(swap.floating_leg(), false);
    assert_eq!(floating_redemptions.len(), 4);
    assert!(
        floating_redemptions
            .iter()
            .all(|&(_, a)| (a - 25.0).abs() < 1e-14)
    );
    assert_eq!(swap.floating_nominals().len(), 12);

    // the engine values every flow, redemptions included
    let results = price(&m, &swap);
    let expected = leg_value(&m, swap.floating_leg()) - leg_value(&m, swap.fixed_leg());
    assert!(
        (results.value - expected).abs() < 1e-10,
        "{} vs {expected}",
        results.value
    );
    // and a receiver is the mirror image
    let receiver = NonstandardSwap::new(
        amortizing_terms(&m, SwapType::Receiver)
            .with_intermediate_capital_exchange(true)
            .with_final_capital_exchange(true),
    )
    .unwrap();
    assert!((price(&m, &receiver).value + results.value).abs() < 1e-10);
}

#[test]
fn engine_arguments_describe_redemptions() {
    let m = market();
    let swap = NonstandardSwap::new(
        amortizing_terms(&m, SwapType::Payer)
            .with_gearings_and_spreads(vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], vec![0.001; 8])
            .with_intermediate_capital_exchange(true),
    )
    .unwrap();
    let args = swap.arguments(m.today).unwrap();
    assert_eq!(
        args.fixed_is_redemption_flow,
        [false, true, false, true, false, true, false]
    );
    assert_eq!(args.fixed_reset_dates[1], args.fixed_reset_dates[0]);
    assert_eq!(args.fixed_pay_dates[1], args.fixed_pay_dates[0]);
    assert!((args.fixed_coupons[1] - 25.0).abs() < 1e-14);
    assert_eq!(args.fixed_rates.len(), args.fixed_pay_dates.len());
    assert_eq!(args.fixed_nominals.len(), args.fixed_pay_dates.len());

    let n = args.floating_pay_dates.len();
    assert_eq!(n, 11);
    for v in [
        args.floating_reset_dates.len(),
        args.floating_fixing_dates.len(),
        args.floating_accrual_times.len(),
        args.floating_spreads.len(),
        args.floating_gearings.len(),
        args.floating_coupons.len(),
        args.floating_nominals.len(),
    ] {
        assert_eq!(v, n);
    }
    // the first floating redemption follows the second coupon
    assert!(args.floating_is_redemption_flow[2]);
    assert_eq!(args.floating_reset_dates[2], args.floating_reset_dates[1]);
    assert_eq!(args.floating_fixing_dates[2], args.floating_fixing_dates[1]);
    assert_eq!(args.floating_accrual_times[2], 0.0);
    assert_eq!(args.floating_spreads[2], 0.0);
    assert_eq!(args.floating_gearings[2], 1.0);
    assert_eq!(args.floating_coupons[2], Some(25.0));
    // a zero gearing is kept as machine epsilon, and coupons carry theirs
    assert_eq!(args.floating_gearings[1], QL_EPSILON);
    assert_eq!(swap.gearings()[1], QL_EPSILON);
    assert_eq!(args.floating_gearings[10], 2.0);
    assert_eq!(args.floating_spreads[0], 0.001);
    assert!(args.floating_coupons[0].is_some());
    assert!(swap.spread().is_err());
    assert!(swap.gearing().is_err());
}

#[test]
fn overnight_leg_and_size_checks() {
    let m = market();
    let estr = Arc::new(Estr::with_forwarding(Some(Arc::clone(&m.curve))).into_overnight());
    let terms = |nominals: Vec<Real>| {
        NonstandardSwapTerms::new(
            SwapType::Payer,
            vec![100.0; 4],
            nominals,
            schedule(&m, 12),
            vec![0.04; 4],
            thirty360(),
            schedule(&m, 12),
            FloatingLegIndex::Overnight(Arc::clone(&estr), OvernightConventions::default()),
            estr.day_counter().clone(),
        )
    };
    let swap =
        NonstandardSwap::new(terms(vec![100.0; 4]).with_gearing_and_spread(1.0, 0.002)).unwrap();
    let coupon = swap.floating_leg()[0]
        .as_any()
        .downcast_ref::<rustingale_cashflows::OvernightIndexedCoupon>()
        .unwrap();
    assert_eq!(
        rustingale_cashflows::FloatingRateCoupon::spread(coupon),
        0.002
    );
    assert_eq!(swap.spread().unwrap(), 0.002);

    let err = NonstandardSwap::new(terms(vec![100.0; 3]))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("Floating nominal size (3) does not match schedule size (5) - 1"),
        "{err}"
    );
    let mut bad = terms(vec![100.0; 4]);
    bad = bad.with_gearings_and_spreads(vec![1.0; 4], vec![0.0; 3]);
    let err = NonstandardSwap::new(bad).unwrap_err().to_string();
    assert!(err.contains("does not match spread size (3)"), "{err}");
    let bad = terms(vec![100.0; 4]).with_gearings_and_spreads(vec![1.0; 3], vec![0.0; 4]);
    let err = NonstandardSwap::new(bad).unwrap_err().to_string();
    assert!(err.contains("does not match gearing size (3)"), "{err}");
    let bad = NonstandardSwapTerms::new(
        SwapType::Payer,
        vec![100.0; 4],
        vec![100.0; 4],
        schedule(&m, 12),
        vec![0.04; 3],
        thirty360(),
        schedule(&m, 12),
        FloatingLegIndex::Ibor(Arc::clone(&m.index)),
        thirty360(),
    );
    let err = NonstandardSwap::new(bad).unwrap_err().to_string();
    assert!(err.contains("does not match fixed rate size (3)"), "{err}");
    let bad = NonstandardSwapTerms::new(
        SwapType::Payer,
        vec![100.0; 3],
        vec![100.0; 4],
        schedule(&m, 12),
        vec![0.04; 3],
        thirty360(),
        schedule(&m, 12),
        FloatingLegIndex::Ibor(Arc::clone(&m.index)),
        thirty360(),
    );
    let err = NonstandardSwap::new(bad).unwrap_err().to_string();
    assert!(
        err.contains("Fixed nominal size (3) does not match schedule size (5) - 1"),
        "{err}"
    );
}

#[test]
fn payment_conventions_reach_both_legs() {
    let m = market();
    let swap = NonstandardSwap::new(
        amortizing_terms(&m, SwapType::Payer)
            .with_payment_lag(2)
            .with_payment_convention(BusinessDayConvention::Following),
    )
    .unwrap();
    assert_eq!(swap.payment_convention(), BusinessDayConvention::Following);
    let calendar = m.index.fixing_calendar();
    let lagged = |d: Date| {
        calendar
            .advance(
                d,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    };
    let fixed_end = swap.fixed_schedule().dates()[1];
    assert_eq!(swap.fixed_leg()[0].date(), lagged(fixed_end));
    let floating_end = swap.floating_schedule().dates()[1];
    assert_eq!(swap.floating_leg()[0].date(), lagged(floating_end));
    // without a convention the floating schedule's applies
    let plain = NonstandardSwap::new(amortizing_terms(&m, SwapType::Payer)).unwrap();
    assert_eq!(
        plain.payment_convention(),
        BusinessDayConvention::ModifiedFollowing
    );
    assert!(plain.payment_calendar().is_none());
}
