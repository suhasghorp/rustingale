//! Port of QuantLib `test-suite/swap.cpp`.
//!
//! C++ relinks handles and moves the global evaluation date; here each
//! scenario builds its own curve, index and engine, and the evaluation date is
//! passed to the engine and to `MakeVanillaSwap`. The default evaluation date
//! is the test suite's known-good date, 16 September 2015.
//! `testNotifications` only checks observer notification, which this design
//! does not have.

use std::sync::Arc;

use rustingale_cashflows::{BlackIborCouponPricer, FixedRateLeg, IborLeg, set_coupon_pricer};
use rustingale_core::{Compounding, Rate, Real, Result, Spread};
use rustingale_currencies::{EURCurrency, TWDCurrency};
use rustingale_engines::{DiscountingSwapEngine, MakeVanillaSwap};
use rustingale_indexes::ibor::{Bbsw, Euribor, GBPLibor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{
    Instrument, PricingEngine, Swap, SwapResults, SwapType, VanillaSwap, VanillaSwapTerms,
};
use rustingale_termstructures::volatility::{
    ConstantOptionletVolatility, OptionletVolatilityStructure, VolatilityType,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NullCalendar, Taiwan, TaiwanMarket, Target, UnitedStates,
    UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual365Fixed, SimpleDayCounter, Thirty360, Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

/// The test suite's default evaluation date.
fn known_good_date() -> Date {
    Date::new(16, Month::September, 2015).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat_rate(reference: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, dc).unwrap())
}

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    settlement: Date,
    swap_type: SwapType,
    nominal: Real,
    calendar: Calendar,
    fixed_convention: BusinessDayConvention,
    floating_convention: BusinessDayConvention,
    fixed_tenor: Period,
    floating_tenor: Period,
    fixed_day_count: DayCounter,
    index: Arc<IborIndex>,
    term_structure: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    /// The market as of `evaluation_date`.
    fn new(evaluation_date: Date) -> Self {
        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(evaluation_date, BusinessDayConvention::Following);
        let settlement = calendar
            .advance(
                today,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let term_structure = flat_rate(settlement, 0.05, act365());
        let floating_tenor = months(6);
        let index = Arc::new(
            Euribor::with_forwarding(floating_tenor, Some(Arc::clone(&term_structure)))
                .unwrap()
                .into_ibor(),
        );
        Self {
            today,
            settlement,
            swap_type: SwapType::Payer,
            nominal: 100.0,
            calendar,
            fixed_convention: BusinessDayConvention::Unadjusted,
            floating_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_tenor: years(1),
            floating_tenor,
            fixed_day_count: DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            index,
            term_structure,
        }
    }

    fn engine(&self) -> DiscountingSwapEngine {
        DiscountingSwapEngine::new(Arc::clone(&self.term_structure), self.today)
    }

    fn make_swap_with_rule(
        &self,
        length: i32,
        fixed_rate: Rate,
        floating_spread: Spread,
        rule: DateGenerationRule,
    ) -> VanillaSwap {
        let maturity = self
            .calendar
            .advance(
                self.settlement,
                length,
                TimeUnit::Years,
                self.floating_convention,
                false,
            )
            .unwrap();
        let schedule = |tenor, convention| {
            Schedule::new(
                self.settlement,
                maturity,
                tenor,
                self.calendar.clone(),
                convention,
                convention,
                rule,
                false,
                None,
                None,
            )
            .unwrap()
        };
        VanillaSwap::new(VanillaSwapTerms {
            swap_type: self.swap_type,
            nominal: self.nominal,
            fixed_schedule: schedule(self.fixed_tenor, self.fixed_convention),
            fixed_rate,
            fixed_day_count: self.fixed_day_count.clone(),
            floating_schedule: schedule(self.floating_tenor, self.floating_convention),
            ibor_index: Arc::clone(&self.index),
            spread: floating_spread,
            floating_day_count: self.index.day_counter().clone(),
            payment_convention: None,
            use_indexed_coupons: None,
        })
        .unwrap()
    }

    fn make_swap(&self, length: i32, fixed_rate: Rate, floating_spread: Spread) -> VanillaSwap {
        self.make_swap_with_rule(
            length,
            fixed_rate,
            floating_spread,
            DateGenerationRule::Forward,
        )
    }

    fn price(&self, swap: &VanillaSwap) -> SwapResults {
        self.engine().calculate(swap).unwrap()
    }
}

const LENGTHS: [i32; 5] = [1, 2, 5, 10, 20];

#[test]
fn test_fair_rate() {
    let vars = CommonVars::new(known_good_date());
    for length in LENGTHS {
        for spread in [-0.001, -0.01, 0.0, 0.01, 0.001] {
            let swap = vars.make_swap(length, 0.0, spread);
            let fair = swap.fair_rate(&vars.price(&swap)).unwrap();
            let swap = vars.make_swap(length, fair, spread);
            let npv = vars.price(&swap).value;
            assert!(
                npv.abs() <= 1.0e-10,
                "recalculating with implied rate: length {length}, spread {spread}: {npv}"
            );
        }
    }
}

#[test]
fn test_fair_spread() {
    let vars = CommonVars::new(known_good_date());
    for length in LENGTHS {
        for rate in [0.04, 0.05, 0.06, 0.07] {
            let swap = vars.make_swap(length, rate, 0.0);
            let fair = swap.fair_spread(&vars.price(&swap)).unwrap();
            let swap = vars.make_swap(length, rate, fair);
            let npv = vars.price(&swap).value;
            assert!(
                npv.abs() <= 1.0e-10,
                "recalculating with implied spread: length {length}, rate {rate}: {npv}"
            );
        }
    }
}

#[test]
fn test_rate_dependency() {
    let vars = CommonVars::new(known_good_date());
    let rates = [0.03, 0.04, 0.05, 0.06, 0.07];
    for length in LENGTHS {
        for spread in [-0.001, -0.01, 0.0, 0.01, 0.001] {
            let values: Vec<Real> = rates
                .iter()
                .map(|&rate| vars.price(&vars.make_swap(length, rate, spread)).value)
                .collect();
            // paying a higher fixed rate is worth less
            for (pair, r) in values.windows(2).zip(rates.windows(2)) {
                assert!(
                    pair[0] >= pair[1],
                    "NPV increasing with the fixed rate: length {length}: {} at {}, {} at {}",
                    pair[0],
                    r[0],
                    pair[1],
                    r[1]
                );
            }
        }
    }
}

#[test]
fn test_spread_dependency() {
    let vars = CommonVars::new(known_good_date());
    let spreads = [-0.01, -0.002, -0.001, 0.0, 0.001, 0.002, 0.01];
    for length in LENGTHS {
        for rate in [0.04, 0.05, 0.06, 0.07] {
            let values: Vec<Real> = spreads
                .iter()
                .map(|&spread| vars.price(&vars.make_swap(length, rate, spread)).value)
                .collect();
            // receiving a higher spread is worth more
            for (pair, s) in values.windows(2).zip(spreads.windows(2)) {
                assert!(
                    pair[0] <= pair[1],
                    "NPV decreasing with the spread: length {length}: {} at {}, {} at {}",
                    pair[0],
                    s[0],
                    pair[1],
                    s[1]
                );
            }
        }
    }
}

#[test]
fn test_in_arrears() -> Result<()> {
    // Hull, 4th ed., page 550 (the book's adjustment is wrong; it should be
    // 0.05 + 0.000115 T1)
    let vars = CommonVars::new(known_good_date());
    let today = vars.today;
    let maturity = today + years(5);
    let calendar = Calendar::new(NullCalendar::new());
    let schedule = Schedule::new(
        today,
        maturity,
        years(1),
        calendar.clone(),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )?;
    let day_counter = DayCounter::new(SimpleDayCounter::new());
    let one_year = 0.05;
    let curve = flat_rate(today, (1.0_f64 + one_year).ln(), day_counter.clone());
    let index = Arc::new(IborIndex::with_forwarding(
        "dummy",
        years(1),
        0,
        EURCurrency::new(),
        calendar.clone(),
        BusinessDayConvention::Following,
        false,
        day_counter.clone(),
        Some(Arc::clone(&curve)),
    ));
    let nominal = 100_000_000.0;

    let fixed_leg = FixedRateLeg::new(schedule.clone())
        .with_notional(nominal)
        .with_coupon_rate(
            one_year,
            day_counter.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .build()?;

    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(ConstantOptionletVolatility::new(
        today,
        calendar,
        BusinessDayConvention::Following,
        0.22,
        day_counter.clone(),
        VolatilityType::ShiftedLognormal,
        0.0,
    ));
    let floating_leg = IborLeg::new(schedule, index)
        .with_notional(nominal)
        .with_payment_day_counter(day_counter)
        .with_fixing_days(0)
        .in_arrears(true)
        .build()?;
    set_coupon_pricer(
        &floating_leg,
        Arc::new(BlackIborCouponPricer::new(Some(vol))),
    )?;

    let swap = Swap::new(floating_leg, fixed_leg);
    let npv = DiscountingSwapEngine::new(curve, today)
        .calculate(&swap)?
        .value;
    let stored_value = -144_813.0;
    assert!(
        (npv - stored_value).abs() <= 1.0,
        "in-arrears swap: expected {stored_value}, calculated {npv}"
    );
    Ok(())
}

#[test]
fn test_cached_value() {
    let vars = CommonVars::new(Date::new(17, Month::June, 2002).unwrap());
    let swap = vars.make_swap(10, 0.06, 0.001);
    assert_eq!(swap.swap().number_of_legs(), 2);
    // C++ default: par coupons
    let cached_npv = -5.872_863_313_209;
    let npv = vars.price(&swap).value;
    assert!(
        (npv - cached_npv).abs() <= 1.0e-11,
        "cached swap value: expected {cached_npv:.12}, calculated {npv:.12}"
    );
}

#[test]
fn test_third_wednesday_adjustment() {
    let vars = CommonVars::new(known_good_date());
    let swap =
        vars.make_swap_with_rule(1, 0.0, -0.001, DateGenerationRule::ThirdWednesdayInclusive);
    assert_eq!(
        swap.floating_schedule().start_date().unwrap(),
        Date::new(16, Month::September, 2015).unwrap()
    );
    assert_eq!(
        swap.floating_schedule().end_date().unwrap(),
        Date::new(21, Month::September, 2016).unwrap()
    );
}

fn fixed_periods(swap: &VanillaSwap) -> usize {
    swap.fixed_schedule().len() - 1
}

#[test]
fn test_fixed_tenor_inference_with_termination_date() -> Result<()> {
    let today = Date::new(15, Month::January, 2026)?;
    let yts = flat_rate(today, 0.03, act365());
    let gbp = Arc::new(GBPLibor::with_forwarding(months(6), Some(Arc::clone(&yts)))?.into_ibor());
    let aud = Arc::new(Bbsw::with_forwarding(months(6), Some(Arc::clone(&yts)))?.into_ibor());
    let start = Date::new(19, Month::January, 2026)?;
    let periods = |tenor: Period, index: &Arc<IborIndex>, end: Date| -> Result<usize> {
        let swap = MakeVanillaSwap::new(tenor, Arc::clone(index), today)
            .with_fixed_rate(0.03)
            .with_effective_date(start)
            .with_termination_date(end)
            .build()?;
        Ok(fixed_periods(&swap))
    };
    // GBP 10Y: semiannual; GBP 6M: annual
    assert_eq!(periods(years(10), &gbp, start + years(10))?, 20);
    assert_eq!(periods(months(6), &gbp, start + months(6))?, 1);
    // AUD 5Y and 4Y (boundary): semiannual; 2Y and 3Y: quarterly
    assert_eq!(periods(years(5), &aud, start + years(5))?, 10);
    assert_eq!(periods(years(2), &aud, start + years(2))?, 8);
    assert_eq!(periods(years(4), &aud, start + years(4))?, 8);
    assert_eq!(periods(years(3), &aud, start + years(3))?, 12);

    // GBP 10Y with a settlement-derived start
    let no_effective_date = MakeVanillaSwap::new(years(10), Arc::clone(&gbp), today)
        .with_fixed_rate(0.03)
        .with_termination_date(today + years(10))
        .build()?;
    assert_eq!(fixed_periods(&no_effective_date), 20);

    // the termination date clears the constructor tenor: the 10Y span
    // decides, not the 6M argument
    assert_eq!(periods(months(6), &gbp, start + years(10))?, 20);

    // an explicit fixed-leg tenor takes precedence
    let overridden = MakeVanillaSwap::new(years(10), Arc::clone(&gbp), today)
        .with_fixed_rate(0.03)
        .with_effective_date(start)
        .with_termination_date(start + years(10))
        .with_fixed_leg_tenor(months(3))
        .build()?;
    assert_eq!(fixed_periods(&overridden), 40);
    Ok(())
}

#[test]
fn test_settlement_days_effective_date_conflict() -> Result<()> {
    let today = Date::new(15, Month::January, 2026)?;
    let yts = flat_rate(today, 0.03, act365());
    let index = Arc::new(Euribor::with_forwarding(months(6), Some(yts))?.into_ibor());
    let effective_date = Date::new(19, Month::January, 2026)?;
    let make = || MakeVanillaSwap::new(years(5), Arc::clone(&index), today).with_fixed_rate(0.03);

    for builder in [
        make()
            .with_settlement_days(2)
            .with_effective_date(effective_date),
        make()
            .with_effective_date(effective_date)
            .with_settlement_days(2),
    ] {
        let err = builder.build().unwrap_err().to_string();
        assert!(err.contains("cannot set both"), "unexpected error: {err}");
    }
    // either alone, or neither, works
    make().with_settlement_days(2).build()?.start_date()?;
    assert_eq!(
        make()
            .with_effective_date(effective_date)
            .build()?
            .start_date()?,
        effective_date
    );
    make().build()?.start_date()?;
    Ok(())
}

#[test]
fn test_spot_date_uses_fixing_calendar() -> Result<()> {
    // issue #2546: with a local fixing calendar and a joint payment calendar,
    // the spot date was pre-adjusted on the payment calendar, then advanced
    // on the fixing calendar, landing a business day late
    let fixing_calendar = Calendar::new(Taiwan::new(TaiwanMarket::default()));
    let payment_calendar = Calendar::new(JointCalendar::new(
        vec![
            fixing_calendar.clone(),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::FederalReserve)),
        ],
        JointCalendarRule::JoinHolidays,
    ));
    // 19 January 2026, Martin Luther King's birthday: a Fed holiday but a
    // Taiwan business day
    let today = Date::new(19, Month::January, 2026)?;
    let yts = flat_rate(today, 0.03, act365());
    let index = Arc::new(IborIndex::with_forwarding(
        "Taibor3M",
        months(3),
        2,
        TWDCurrency::new(),
        fixing_calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        true,
        act365(),
        Some(yts),
    ));
    let expected_start =
        index.value_date(fixing_calendar.adjust(today, BusinessDayConvention::Following))?;

    let swap = MakeVanillaSwap::new(years(1), Arc::clone(&index), today)
        .with_fixed_rate(0.03)
        .with_fixed_leg_tenor(years(1))
        .with_fixed_leg_day_count(act365())
        .with_floating_leg_calendar(payment_calendar.clone())
        .with_fixed_leg_calendar(payment_calendar.clone())
        .build()?;
    assert_eq!(swap.start_date()?, expected_start);

    // the buggy path lands elsewhere
    let buggy_start =
        index.value_date(payment_calendar.adjust(today, BusinessDayConvention::Following))?;
    assert_ne!(buggy_start, expected_start);
    Ok(())
}

#[test]
fn test_spot_date_from_non_business_evaluation_date() -> Result<()> {
    // a Saturday: settlement days count from it, not from the next business day
    let today = Date::new(20, Month::June, 2026)?;
    let index = Arc::new(Euribor::new(months(6))?.into_ibor());
    let calendar = index.fixing_calendar();
    let expected_start = calendar.advance(
        today,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let swap = MakeVanillaSwap::new(years(5), index, today)
        .with_fixed_rate(0.03)
        .with_settlement_days(2)
        .build()?;
    assert_eq!(swap.start_date()?, expected_start);
    Ok(())
}

#[test]
fn test_settlement_calendar() -> Result<()> {
    // 3 July 2026 is a TARGET business day but a US holiday
    let today = Date::new(2, Month::July, 2026)?;
    let index = Arc::new(Euribor::new(months(6))?.into_ibor());
    let settlement_calendar = Calendar::new(JointCalendar::new(
        vec![
            Calendar::new(Target::new()),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
        ],
        JointCalendarRule::JoinHolidays,
    ));
    let two_days = |calendar: &Calendar| {
        calendar.advance(
            today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    };
    let expected_start = two_days(&settlement_calendar)?;
    let swap = MakeVanillaSwap::new(years(5), Arc::clone(&index), today)
        .with_fixed_rate(0.03)
        .with_settlement_days(2)
        .with_settlement_calendar(settlement_calendar)
        .build()?;
    assert_eq!(swap.start_date()?, expected_start);
    // the calendars do diverge here
    assert_ne!(expected_start, two_days(&index.fixing_calendar())?);
    Ok(())
}

#[test]
fn test_zero_bps_fair_rate_and_spread() {
    let mut vars = CommonVars::new(known_good_date());
    vars.nominal = 0.0;
    let swap = vars.make_swap(10, 0.0, 0.0);
    assert!(!swap.is_expired(vars.today).unwrap());
    let results = vars.price(&swap);
    assert_eq!(results.leg_bps(0).unwrap(), 0.0);
    assert_eq!(results.leg_bps(1).unwrap(), 0.0);
    for err in [
        swap.fair_rate(&results).unwrap_err(),
        swap.fair_spread(&results).unwrap_err(),
    ] {
        assert!(err.to_string().contains("result not available"), "{err}");
    }
}

#[test]
fn test_expired_swap_fair_rate_and_spread() {
    let vars = CommonVars::new(known_good_date());
    let swap = vars.make_swap(10, 0.0, 0.0);
    let later = vars.settlement + years(20);
    assert!(swap.is_expired(later).unwrap());
    let results = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), later)
        .calculate(&swap)
        .unwrap();
    for err in [
        swap.fair_rate(&results).unwrap_err(),
        swap.fair_spread(&results).unwrap_err(),
    ] {
        assert!(err.to_string().contains("result not available"), "{err}");
    }
}

/// Rust-only: without a fixed rate `MakeVanillaSwap` strikes the swap at par,
/// on the index's forwarding curve or on the given discount curve.
#[test]
fn test_make_vanilla_swap_struck_at_par() -> Result<()> {
    let vars = CommonVars::new(known_good_date());
    let make = || {
        MakeVanillaSwap::new(years(5), Arc::clone(&vars.index), vars.today)
            .with_floating_leg_spread(0.001)
            .with_nominal(1.0e6)
    };
    for builder in [
        make(),
        make().with_discounting_term_structure(Arc::clone(&vars.term_structure)),
    ] {
        let swap = builder.build()?;
        let npv = builder.pricing_engine()?.calculate(&swap)?.value;
        assert!(npv.abs() <= 1.0e-8, "par swap NPV {npv}");
        assert!(swap.fixed_rate() > 0.04, "fixed rate {}", swap.fixed_rate());
    }
    // a curve 1% higher discounts more and strikes higher
    let higher = flat_rate(vars.settlement, 0.06, act365());
    let index =
        Arc::new(Euribor::with_forwarding(months(6), Some(Arc::clone(&higher)))?.into_ibor());
    let high_rate = MakeVanillaSwap::new(years(5), index, vars.today)
        .build()?
        .fixed_rate();
    let base_rate = make().build()?.fixed_rate();
    assert!(high_rate > base_rate + 0.009, "{high_rate} vs {base_rate}");
    Ok(())
}

/// Rust-only: without a fixed rate or forwarding curve there is no engine.
#[test]
fn test_make_vanilla_swap_needs_a_curve_for_par() {
    let index = Arc::new(Euribor::new(months(6)).unwrap().into_ibor());
    let err = MakeVanillaSwap::new(years(5), index, known_good_date())
        .build()
        .unwrap_err()
        .to_string();
    assert!(err.contains("null term structure"), "{err}");
}

/// Rust-only: an expired swap's results are all zero (C++ `setupExpired`).
#[test]
fn test_expired_results_are_zero() {
    let vars = CommonVars::new(known_good_date());
    let swap = vars.make_swap(10, 0.05, 0.0);
    let later = vars.settlement + years(20);
    let results = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), later)
        .calculate(&swap)
        .unwrap();
    assert_eq!(results, SwapResults::expired(2));
    assert_eq!(results.start_discounts, [Some(0.0); 2]);
    assert_eq!(results.leg_npv, [0.0; 2]);
}

/// Rust-only: leg start and end discounts, the leg on the curve's reference
/// date included.
#[test]
fn test_leg_discounts() {
    let vars = CommonVars::new(known_good_date());
    let swap = vars.make_swap(5, 0.05, 0.0);
    let results = vars.price(&swap);
    let curve = &vars.term_structure;
    assert_eq!(swap.start_date().unwrap(), curve.reference_date());
    for i in 0..2 {
        assert_eq!(results.start_discounts[i], Some(1.0));
        let end = rustingale_cashflows::CashFlows::maturity_date(&swap.swap().legs()[i]).unwrap();
        assert_eq!(
            results.end_discounts[i],
            Some(curve.discount(end, false).unwrap())
        );
    }
    assert_eq!(results.valuation_date, Some(curve.reference_date()));
    assert_eq!(results.npv_date_discount, Some(1.0));
}

/// Rust-only: flows on the settlement date are excluded unless asked for,
/// and the NPV date rescales the value.
#[test]
fn test_settlement_date_flows_and_npv_date() -> Result<()> {
    let vars = CommonVars::new(known_good_date());
    let curve = Arc::clone(&vars.term_structure);
    let reference = curve.reference_date();
    let later = reference + years(1);
    let flow = |amount, date| {
        Arc::new(rustingale_cashflows::SimpleCashFlow::new(amount, date).unwrap())
            as Arc<dyn rustingale_cashflows::CashFlow>
    };
    let swap = Swap::new(vec![], vec![flow(10.0, reference), flow(100.0, later)]);
    let df = curve.discount(later, false)?;
    let engine = DiscountingSwapEngine::new(Arc::clone(&curve), vars.today);
    assert!((engine.calculate(&swap)?.value - 100.0 * df).abs() < 1e-12);
    let including = engine.clone().with_include_settlement_date_flows(true);
    assert!((including.calculate(&swap)?.value - (10.0 + 100.0 * df)).abs() < 1e-12);
    let at_later = engine.with_npv_date(later).calculate(&swap)?;
    assert!((at_later.value - 100.0).abs() < 1e-10);
    assert_eq!(at_later.npv_date_discount, Some(df));
    Ok(())
}

/// Rust-only: `MakeVanillaSwap` conventions C++'s tests do not reach: the GBP
/// 1Y boundary, the rounding of the inferred length, forward starts, the
/// end-of-month maturity and the default fixed day counters.
#[test]
fn test_make_vanilla_swap_conventions() -> Result<()> {
    let today = Date::new(15, Month::January, 2026)?;
    let yts = flat_rate(today, 0.03, act365());
    let gbp = Arc::new(GBPLibor::with_forwarding(months(6), Some(Arc::clone(&yts)))?.into_ibor());
    let aud = Arc::new(Bbsw::with_forwarding(months(6), Some(Arc::clone(&yts)))?.into_ibor());
    let eur = Arc::new(Euribor::with_forwarding(months(6), Some(Arc::clone(&yts)))?.into_ibor());

    // GBP up to 1Y: annual fixed leg
    let gbp_1y = MakeVanillaSwap::new(years(1), Arc::clone(&gbp), today)
        .with_fixed_rate(0.03)
        .build()?;
    assert_eq!(fixed_periods(&gbp_1y), 1);
    assert_eq!(gbp_1y.fixed_vs_floating().fixed_day_count(), &act365());

    // 4Y less 5 days rounds to 48 months: semiannual for AUD
    let start = Date::new(19, Month::January, 2026)?;
    let aud_short = MakeVanillaSwap::new(years(4), aud, today)
        .with_fixed_rate(0.03)
        .with_effective_date(start)
        .with_termination_date(start + years(4) - 5)
        .build()?;
    assert_eq!(aud_short.fixed_schedule().tenor(), Some(months(6)));

    // EUR: 30/360 bond basis by default
    let eur_swap = MakeVanillaSwap::new(years(2), Arc::clone(&eur), today)
        .with_fixed_rate(0.03)
        .build()?;
    assert_eq!(
        eur_swap.fixed_vs_floating().fixed_day_count(),
        &DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
    );

    // forward starts are rolled off weekends: spot is Friday 18 September
    // 2015; a day later is Saturday, rolled forward, six days earlier is
    // Saturday 12, rolled back
    let eval = known_good_date();
    let forward = |period| {
        MakeVanillaSwap::new(years(2), Arc::clone(&eur), eval)
            .with_fixed_rate(0.03)
            .with_forward_start(period)
            .build()
            .unwrap()
            .start_date()
            .unwrap()
    };
    assert_eq!(
        forward(Period::new(1, TimeUnit::Days)),
        Date::new(21, Month::September, 2015)?
    );
    assert_eq!(
        forward(Period::new(-6, TimeUnit::Days)),
        Date::new(11, Month::September, 2015)?
    );

    // spot on 30 November 2015, a month end: one month later is 30 December
    // unless the maturity follows the month end
    let eval = Date::new(26, Month::November, 2015)?;
    let one_month = |eom: Option<bool>| {
        let mut make = MakeVanillaSwap::new(months(1), Arc::clone(&eur), eval)
            .with_fixed_rate(0.03)
            .with_fixed_leg_tenor(years(1));
        if let Some(flag) = eom {
            make = make.with_maturity_end_of_month(flag);
        }
        make.build().unwrap().maturity_date().unwrap()
    };
    assert_eq!(one_month(None), Date::new(30, Month::December, 2015)?);
    assert_eq!(one_month(Some(true)), Date::new(31, Month::December, 2015)?);
    Ok(())
}
