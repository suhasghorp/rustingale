//! Port of QuantLib `test-suite/zerocouponswap.cpp`.
//!
//! The evaluation date is passed to the engine instead of being set globally.

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, CompoundingMultipleResetsPricer, MultipleResetsCoupon};
use rustingale_core::{Real, Result};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_indexes::ibor::Euribor6M;
use rustingale_indexes::{FixingHistory, IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{
    PricingEngine, SwapResults, SwapType, ZeroCouponFixedLeg, ZeroCouponSwap, ZeroCouponSwapTerms,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, MakeSchedule, Month, TimeUnit,
};

const TOLERANCE: Real = 1.0e-8;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    settlement: Date,
    calendar: Calendar,
    settlement_days: u32,
    payment_delay: u32,
    day_count: DayCounter,
    business_convention: BusinessDayConvention,
    base_nominal: Real,
    final_payment: Real,
    euribor: Arc<IborIndex>,
    curve: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let day_count = DayCounter::new(Actual365Fixed::new());
        let today = calendar.adjust(
            date(15, Month::March, 2021),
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
        let curve: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(settlement, 0.007, day_count.clone()).unwrap());
        let euribor = Euribor6M::with_forwarding(Some(Arc::clone(&curve)))
            .with_fixing_history(FixingHistory::new())
            .into_ibor()
            .into_arc();
        euribor
            .add_fixing(date(10, Month::February, 2021), 0.0085, false)
            .unwrap();
        Self {
            today,
            settlement,
            calendar,
            settlement_days: 2,
            payment_delay: 1,
            day_count,
            business_convention: BusinessDayConvention::ModifiedFollowing,
            base_nominal: 1.0e6,
            final_payment: 1.2e6,
            euribor,
            curve,
        }
    }

    fn payment_date(&self, end: Date) -> Date {
        self.calendar
            .advance(
                end,
                self.payment_delay as i32,
                TimeUnit::Days,
                self.business_convention,
                false,
            )
            .unwrap()
    }

    fn multiple_resets_coupon(&self, start: Date, end: Date) -> MultipleResetsCoupon {
        let schedule = MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(self.euribor.tenor())
            .with_calendar(self.euribor.fixing_calendar())
            .build()
            .unwrap();
        MultipleResetsCoupon::new(
            self.payment_date(end),
            self.base_nominal,
            &schedule,
            Some(self.settlement_days),
            Arc::clone(&self.euribor),
            1.0,
            0.0,
            0.0,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_pricer(CompoundingMultipleResetsPricer::new().into_arc())
        .unwrap()
    }

    fn terms(
        &self,
        swap_type: SwapType,
        start: Date,
        end: Date,
        base_nominal: Real,
    ) -> ZeroCouponSwapTerms {
        ZeroCouponSwapTerms {
            swap_type,
            base_nominal,
            start_date: start,
            maturity_date: end,
            ibor_index: Arc::clone(&self.euribor),
            payment_calendar: self.calendar.clone(),
            payment_convention: self.business_convention,
            payment_delay: self.payment_delay,
        }
    }

    fn zc_swap_with(
        &self,
        swap_type: SwapType,
        start: Date,
        end: Date,
        base_nominal: Real,
        final_payment: Real,
    ) -> Result<ZeroCouponSwap> {
        ZeroCouponSwap::new(
            self.terms(swap_type, start, end, base_nominal),
            ZeroCouponFixedLeg::Payment(final_payment),
        )
    }

    fn zc_swap(&self, swap_type: SwapType, start: Date, end: Date) -> ZeroCouponSwap {
        self.zc_swap_with(swap_type, start, end, self.base_nominal, self.final_payment)
            .unwrap()
    }

    fn zc_swap_from_rate(&self, start: Date, end: Date, rate: Real) -> Result<ZeroCouponSwap> {
        ZeroCouponSwap::new(
            self.terms(SwapType::Receiver, start, end, self.base_nominal),
            ZeroCouponFixedLeg::Rate {
                rate,
                day_counter: self.day_count.clone(),
            },
        )
    }

    fn price(&self, swap: &ZeroCouponSwap) -> SwapResults {
        DiscountingSwapEngine::new(Arc::clone(&self.curve), self.today)
            .calculate(swap)
            .unwrap()
    }
}

/// C++'s `Swap::Type` as a number: payer +1, receiver -1.
fn type_sign(swap_type: SwapType) -> Real {
    match swap_type {
        SwapType::Payer => 1.0,
        SwapType::Receiver => -1.0,
    }
}

fn check_replication_of_npv(start: Date, end: Date, swap_type: SwapType) {
    let vars = CommonVars::new();
    let swap = vars.zc_swap(swap_type, start, end);
    let results = vars.price(&swap);
    let actual_npv = results.value;
    let actual_fixed = results.leg_npv(0).unwrap();
    let actual_float = results.leg_npv(1).unwrap();

    let payment_date = vars.payment_date(end);
    let discount = if payment_date < vars.settlement {
        0.0
    } else {
        vars.curve.discount(payment_date, false).unwrap()
    };
    let sign = type_sign(swap_type);
    let expected_fixed = -sign * discount * vars.final_payment;
    let expected_float = if payment_date < vars.settlement {
        0.0
    } else {
        sign * discount
            * vars
                .multiple_resets_coupon(start, end)
                .amount(vars.today)
                .unwrap()
    };
    let expected_npv = expected_fixed + expected_float;
    for (what, actual, expected) in [
        ("NPV", actual_npv, expected_npv),
        ("fixed leg NPV", actual_fixed, expected_fixed),
        ("floating leg NPV", actual_float, expected_float),
    ] {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "{what} of {swap_type} {start}-{end}: actual {actual}, expected {expected}"
        );
    }
}

fn check_fair_fixed_payment(start: Date, end: Date, swap_type: SwapType) {
    let vars = CommonVars::new();
    let swap = vars.zc_swap(swap_type, start, end);
    let fair = swap.fair_fixed_payment(&vars.price(&swap)).unwrap();
    let par = vars
        .zc_swap_with(swap_type, start, end, vars.base_nominal, fair)
        .unwrap();
    let npv = vars.price(&par).value;
    assert!(
        npv.abs() <= TOLERANCE,
        "fair fixed payment {fair} of {swap_type} {start}-{end}: NPV {npv}"
    );
}

fn check_fair_fixed_rate(start: Date, end: Date, swap_type: SwapType) {
    let vars = CommonVars::new();
    let swap = vars.zc_swap(swap_type, start, end);
    let fair = swap
        .fair_fixed_rate(&vars.price(&swap), vars.day_count.clone())
        .unwrap();
    // C++ prices the par swap as a receiver whatever the type
    let par = vars.zc_swap_from_rate(start, end, fair).unwrap();
    let npv = vars.price(&par).value;
    assert!(
        npv.abs() <= TOLERANCE,
        "fair fixed rate {fair} of {swap_type} {start}-{end}: NPV {npv}"
    );
}

#[test]
fn test_instrument_valuation() {
    // ongoing
    check_replication_of_npv(
        date(12, Month::February, 2021),
        date(12, Month::February, 2041),
        SwapType::Receiver,
    );
    // forward starting
    check_replication_of_npv(
        date(15, Month::April, 2021),
        date(12, Month::February, 2041),
        SwapType::Payer,
    );
    // expired
    check_replication_of_npv(
        date(12, Month::February, 2000),
        date(12, Month::February, 2020),
        SwapType::Receiver,
    );
}

#[test]
fn test_fair_fixed_payment() {
    check_fair_fixed_payment(
        date(12, Month::February, 2021),
        date(12, Month::February, 2041),
        SwapType::Receiver,
    );
    check_fair_fixed_payment(
        date(17, Month::March, 2021),
        date(12, Month::February, 2041),
        SwapType::Payer,
    );
}

#[test]
fn test_fair_fixed_rate() {
    check_fair_fixed_rate(
        date(12, Month::February, 2021),
        date(12, Month::February, 2041),
        SwapType::Receiver,
    );
    check_fair_fixed_rate(
        date(17, Month::March, 2021),
        date(12, Month::February, 2041),
        SwapType::Payer,
    );
}

#[test]
fn test_fixed_payment_from_rate() {
    let vars = CommonVars::new();
    let fixed_rate = 0.01;
    let start = date(12, Month::February, 2021);
    let end = date(12, Month::February, 2041);
    let swap = vars.zc_swap_from_rate(start, end, fixed_rate).unwrap();
    let actual = swap.fixed_payment(vars.today).unwrap();
    let t = vars.day_count.year_fraction(start, end);
    let expected = swap.base_nominal() * ((1.0_f64 + fixed_rate).powf(t) - 1.0);
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "fixed payment from rate: actual {actual}, expected {expected}"
    );
}

#[test]
fn test_arguments_validation() {
    let vars = CommonVars::new();
    let start = date(12, Month::February, 2021);
    let end = date(12, Month::February, 2041);
    // negative base nominal
    assert!(
        vars.zc_swap_with(SwapType::Payer, start, end, -1.0e6, 1.0e6)
            .is_err()
    );
    // start after end
    let err = vars
        .zc_swap_from_rate(end, start, 0.01)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("later than or equal to maturity date"),
        "{err}"
    );
}

#[test]
fn test_expected_cash_flows_in_legs() {
    let vars = CommonVars::new();
    let start = date(12, Month::February, 2021);
    let end = date(12, Month::February, 2041);
    let swap = vars.zc_swap_from_rate(start, end, 0.01).unwrap();
    let fixed = &swap.fixed_leg()[0];
    let floating = &swap.floating_leg()[0];
    let payment_date = vars.payment_date(end);

    let fixed_payment = swap.fixed_payment(vars.today).unwrap();
    assert!((fixed.amount(vars.today).unwrap() - fixed_payment).abs() <= TOLERANCE);
    assert_eq!(fixed.date(), payment_date);

    let expected = vars
        .multiple_resets_coupon(start, end)
        .amount(vars.today)
        .unwrap();
    assert!((floating.amount(vars.today).unwrap() - expected).abs() <= TOLERANCE);
    assert_eq!(floating.date(), payment_date);
}

/// Rust-only: an expired swap has no fair fixed payment or rate.
#[test]
fn test_expired_fair_fixed_payment() {
    let vars = CommonVars::new();
    let swap = vars.zc_swap(
        SwapType::Receiver,
        date(12, Month::February, 2000),
        date(12, Month::February, 2020),
    );
    let results = vars.price(&swap);
    for err in [
        swap.fair_fixed_payment(&results).unwrap_err(),
        swap.fair_fixed_rate(&results, vars.day_count.clone())
            .unwrap_err(),
    ] {
        assert!(err.to_string().contains("result not available"), "{err}");
    }
}
