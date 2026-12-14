//! Port of QuantLib `test-suite/floatfloatswap.cpp`.
//!
//! The evaluation date is the test suite's default, 16 September 2015, and is
//! passed to the engine instead of being set globally.

use std::sync::Arc;

use rustingale_cashflows::{BlackIborCouponPricer, set_coupon_pricer};
use rustingale_core::{Real, Spread};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::{IborIndex, InterestRateIndex};
use rustingale_instruments::{
    FloatFloatLegTerms, FloatFloatSwap, FloatingIndex, Instrument, PricingEngine, SwapResults,
    SwapType,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Month, Period, Schedule,
    TimeUnit,
};

const TOLERANCE: Real = 1.0e-10;
const TYPES: [SwapType; 2] = [SwapType::Payer, SwapType::Receiver];

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    settlement: Date,
    nominal: Real,
    calendar: Calendar,
    term_structure: Arc<dyn YieldTermStructure>,
    index1: Arc<IborIndex>,
    index2: Arc<IborIndex>,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(
            Date::new(16, Month::September, 2015).unwrap(),
            BusinessDayConvention::Following,
        );
        let settlement = calendar
            .advance(
                today,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(settlement, 0.05, DayCounter::new(Actual365Fixed::new()))
                .unwrap(),
        );
        let euribor = |months| {
            Arc::new(
                Euribor::with_forwarding(
                    Period::new(months, TimeUnit::Months),
                    Some(Arc::clone(&term_structure)),
                )
                .unwrap()
                .into_ibor(),
            )
        };
        Self {
            today,
            settlement,
            nominal: 100.0,
            calendar,
            index1: euribor(3),
            index2: euribor(6),
            term_structure,
        }
    }

    fn leg(&self, index: &Arc<IborIndex>, maturity: Date, spread: Spread) -> FloatFloatLegTerms {
        let schedule = Schedule::new(
            self.settlement,
            maturity,
            index.tenor(),
            self.calendar.clone(),
            BusinessDayConvention::ModifiedFollowing,
            BusinessDayConvention::ModifiedFollowing,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();
        FloatFloatLegTerms::new(
            self.nominal,
            schedule,
            FloatingIndex::Ibor(Arc::clone(index)),
            index.day_counter().clone(),
        )
        .with_gearing(1.0)
        .with_spread(spread)
    }

    fn make_swap(&self, swap_type: SwapType, spread1: Spread, spread2: Spread) -> FloatFloatSwap {
        let maturity = self
            .calendar
            .advance(
                self.settlement,
                10,
                TimeUnit::Years,
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .unwrap();
        let swap = FloatFloatSwap::new(
            swap_type,
            self.leg(&self.index1, maturity, spread1),
            self.leg(&self.index2, maturity, spread2),
            false,
            false,
        )
        .unwrap();
        let pricer = Arc::new(BlackIborCouponPricer::new(None));
        set_coupon_pricer(swap.leg1(), Arc::clone(&pricer) as _).unwrap();
        set_coupon_pricer(swap.leg2(), pricer).unwrap();
        swap
    }

    fn price_on(&self, swap: &FloatFloatSwap, evaluation_date: Date) -> SwapResults {
        DiscountingSwapEngine::new(Arc::clone(&self.term_structure), evaluation_date)
            .calculate(swap)
            .unwrap()
    }

    fn price(&self, swap: &FloatFloatSwap) -> SwapResults {
        self.price_on(swap, self.today)
    }
}

const OTHER_SPREADS: [Spread; 4] = [-0.002, 0.0, 0.002, 0.005];

#[test]
fn test_fair_spread1() {
    let vars = CommonVars::new();
    for swap_type in TYPES {
        for spread2 in OTHER_SPREADS {
            let swap = vars.make_swap(swap_type, 0.0, spread2);
            let fair = swap.fair_spread1(&vars.price(&swap)).unwrap();
            let npv = vars.price(&vars.make_swap(swap_type, fair, spread2)).value;
            assert!(
                npv.abs() <= TOLERANCE,
                "{swap_type}, spread 2 {spread2}, fair spread 1 {fair}: NPV {npv}"
            );
        }
    }
}

#[test]
fn test_fair_spread2() {
    let vars = CommonVars::new();
    for swap_type in TYPES {
        for spread1 in OTHER_SPREADS {
            let swap = vars.make_swap(swap_type, spread1, 0.0);
            let fair = swap.fair_spread2(&vars.price(&swap)).unwrap();
            let npv = vars.price(&vars.make_swap(swap_type, spread1, fair)).value;
            assert!(
                npv.abs() <= TOLERANCE,
                "{swap_type}, spread 1 {spread1}, fair spread 2 {fair}: NPV {npv}"
            );
        }
    }
}

#[test]
fn test_payer_receiver_symmetry() {
    let vars = CommonVars::new();
    let payer = vars
        .price(&vars.make_swap(SwapType::Payer, 0.001, 0.003))
        .value;
    let receiver = vars
        .price(&vars.make_swap(SwapType::Receiver, 0.001, 0.003))
        .value;
    assert!(
        (payer + receiver).abs() <= TOLERANCE,
        "payer {payer} and receiver {receiver} do not cancel"
    );
}

#[test]
fn test_fair_spread_payer_receiver_consistency() {
    let vars = CommonVars::new();
    let spread2 = 0.002;
    let fair1 = |swap_type| {
        let swap = vars.make_swap(swap_type, 0.0, spread2);
        swap.fair_spread1(&vars.price(&swap)).unwrap()
    };
    let (payer, receiver) = (fair1(SwapType::Payer), fair1(SwapType::Receiver));
    assert!(
        (payer - receiver).abs() <= TOLERANCE,
        "fair spread 1: payer {payer}, receiver {receiver}"
    );

    let fair2 = |swap_type| {
        let swap = vars.make_swap(swap_type, spread2, 0.0);
        swap.fair_spread2(&vars.price(&swap)).unwrap()
    };
    let (payer, receiver) = (fair2(SwapType::Payer), fair2(SwapType::Receiver));
    assert!(
        (payer - receiver).abs() <= TOLERANCE,
        "fair spread 2: payer {payer}, receiver {receiver}"
    );
}

fn check_fair_spreads_unavailable(swap: &FloatFloatSwap, results: &SwapResults) {
    for (n, err) in [
        (1, swap.fair_spread1(results).unwrap_err()),
        (2, swap.fair_spread2(results).unwrap_err()),
    ] {
        let expected = format!("fair spread {n} not available");
        assert!(err.to_string().contains(&expected), "{err}");
    }
}

#[test]
fn test_zero_bps_fair_spread() {
    let mut vars = CommonVars::new();
    vars.nominal = 0.0;
    let swap = vars.make_swap(SwapType::Payer, 0.0, 0.0);
    assert!(!swap.is_expired(vars.today).unwrap());
    let results = vars.price(&swap);
    assert_eq!(results.leg_bps(0).unwrap(), 0.0);
    assert_eq!(results.leg_bps(1).unwrap(), 0.0);
    check_fair_spreads_unavailable(&swap, &results);
}

#[test]
fn test_expired_swap_fair_spread() {
    let vars = CommonVars::new();
    let swap = vars.make_swap(SwapType::Payer, 0.0, 0.0);
    let later = vars.settlement + Period::new(20, TimeUnit::Years);
    assert!(swap.is_expired(later).unwrap());
    check_fair_spreads_unavailable(&swap, &vars.price_on(&swap, later));
}

/// Rust-only: on one curve, par Ibor legs are worth the same, so the swap is
/// worth its spreads' BPS; the fair spread does not depend on the leg's
/// current spread.
#[test]
fn test_spreads_value_and_fair_spread_from_nonzero_spread() {
    let vars = CommonVars::new();
    for swap_type in TYPES {
        let (spread1, spread2) = (0.001, 0.003);
        let results = vars.price(&vars.make_swap(swap_type, spread1, spread2));
        let from_spreads = (results.leg_bps(0).unwrap() * spread1
            + results.leg_bps(1).unwrap() * spread2)
            / 1.0e-4;
        assert!(from_spreads.abs() > 1.0e-3);
        assert!(
            (results.value - from_spreads).abs() <= 1.0e-8,
            "{swap_type}: NPV {} vs spreads {from_spreads}",
            results.value
        );

        let fair = |s1| {
            let swap = vars.make_swap(swap_type, s1, spread2);
            swap.fair_spread1(&vars.price(&swap)).unwrap()
        };
        assert!((fair(0.0) - fair(0.004)).abs() <= TOLERANCE);
    }
}
