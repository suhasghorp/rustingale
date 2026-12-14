//! Port of QuantLib `test-suite/multipleresetsswap.cpp`.

use std::sync::Arc;

use rustingale_cashflows::MultipleResetsCoupon;
use rustingale_core::{Quote, Rate, Real, SimpleQuote};
use rustingale_engines::{
    DiscountingSwapEngine, MakeMultipleResetsSwap, MultipleResetsSwapRateHelper,
};
use rustingale_indexes::ibor::Euribor3M;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, RateAveragingType};
use rustingale_instruments::{
    MultipleResetsSwap, MultipleResetsSwapTerms, NonstandardSwap, PricingEngine, SwapResults,
    SwapType,
};
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::{
    FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::calendars::{Target, UnitedKingdom, UnitedKingdomMarket};
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

/// C++ `CommonVars`: a flat 5% curve, 3M Euribor, 2 resets per
/// semiannual coupon.
struct CommonVars {
    today: Date,
    calendar: Calendar,
    curve: Arc<dyn YieldTermStructure>,
    euribor3m: Arc<IborIndex>,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(
            date(15, Month::January, 2024),
            BusinessDayConvention::Following,
        );
        let curve: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(today, 0.05, a365()).unwrap());
        let euribor3m = Arc::new(Euribor3M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
        euribor3m
            .add_fixing(date(11, Month::January, 2024), 0.05, false)
            .unwrap();
        Self {
            today,
            calendar,
            curve,
            euribor3m,
        }
    }

    fn make(&self, tenor: Period, resets: usize) -> MakeMultipleResetsSwap {
        MakeMultipleResetsSwap::new(tenor, Arc::clone(&self.euribor3m), resets, self.today)
            .with_settlement_days(0)
    }

    fn make_swap(&self, fixed_rate: Option<Rate>, method: RateAveragingType) -> MultipleResetsSwap {
        let mut make = self
            .make(years(2), 2)
            .with_nominal(1.0e6)
            .with_averaging_method(method);
        if let Some(rate) = fixed_rate {
            make = make.with_fixed_rate(rate);
        }
        make.build().unwrap()
    }

    fn price(&self, swap: &MultipleResetsSwap) -> SwapResults {
        DiscountingSwapEngine::new(Arc::clone(&self.curve), self.today)
            .calculate(swap)
            .unwrap()
    }
}

#[test]
fn test_fair_rate() {
    let vars = CommonVars::new();
    let swap = vars.make_swap(Some(0.06), RateAveragingType::Compound);
    let results = vars.price(&swap);
    let fair = swap.fair_rate(&results).unwrap();
    // rebuilt at the fair rate the swap is worth zero
    let npv = vars
        .price(&vars.make_swap(Some(fair), RateAveragingType::Compound))
        .value;
    assert!(npv.abs() <= 1.0e-8, "NPV at the fair rate: {npv}");
    // the legs add up to the swap
    let legs = results.leg_npv(0).unwrap() + results.leg_npv(1).unwrap();
    assert!((legs - results.value).abs() <= 1.0e-10);
    // without a fixed rate the swap is struck at par
    let npv = vars
        .price(&vars.make_swap(None, RateAveragingType::Compound))
        .value;
    assert!(npv.abs() <= 1.0e-8, "NPV of the par swap: {npv}");
}

#[test]
fn test_consistency_with_leg() {
    let vars = CommonVars::new();
    for swap_type in [SwapType::Payer, SwapType::Receiver] {
        let swap = vars
            .make(years(2), 2)
            .with_fixed_rate(0.05)
            .with_nominal(1.0e6)
            .with_type(swap_type)
            .build()
            .unwrap();
        let results = vars.price(&swap);
        let legs = results.leg_npv(0).unwrap() + results.leg_npv(1).unwrap();
        assert!((legs - results.value).abs() <= 1.0e-10, "{swap_type}");
    }
}

#[test]
fn test_averaging_vs_compounding() {
    let vars = CommonVars::new();
    let fair = |method| {
        let swap = vars.make_swap(Some(0.05), method);
        swap.fair_rate(&vars.price(&swap)).unwrap()
    };
    let (compound, average) = (
        fair(RateAveragingType::Compound),
        fair(RateAveragingType::Simple),
    );
    assert!(
        (compound - average).abs() > 1.0e-10,
        "{compound} vs {average}"
    );
}

#[test]
fn test_payment_lag_preserved_on_conversion() {
    let vars = CommonVars::new();
    let base = vars.make_swap(Some(0.05), RateAveragingType::Compound);
    let mut terms = base.terms().clone();
    terms.swap_type = SwapType::Payer;
    terms.nominal = 1.0e6;
    terms.fixed_rate = 0.05;
    terms.spread = 0.0;
    terms.averaging_method = RateAveragingType::Compound;
    terms.payment_convention = None;
    terms.payment_lag = 3;
    terms.payment_calendar = Some(vars.calendar.clone());
    let lagged = MultipleResetsSwap::new(terms).unwrap();

    let converted = NonstandardSwap::from_multiple_resets(&lagged).unwrap();
    assert_eq!(converted.payment_lag(), 3);
    assert_eq!(converted.payment_calendar(), Some(&vars.calendar));
    assert_eq!(converted.fixed_leg().len(), lagged.fixed_leg().len());
    assert_eq!(converted.floating_leg().len(), lagged.floating_leg().len());
    for (c, l) in converted.fixed_leg().iter().zip(lagged.fixed_leg()) {
        assert_eq!(c.date(), l.date());
    }
    for (c, l) in converted.floating_leg().iter().zip(lagged.floating_leg()) {
        assert_eq!(c.date(), l.date());
    }
}

#[test]
fn test_rate_helper() {
    let vars = CommonVars::new();
    // a flat 5% input bootstraps to a flat 5% output
    let input_rate = 0.05;
    let helpers: Vec<Helper> = [1, 2, 3]
        .map(|n| -> Helper {
            Arc::new(
                MultipleResetsSwapRateHelper::new(
                    0,
                    years(n),
                    quote(input_rate),
                    Arc::clone(&vars.euribor3m),
                    2,
                    vars.today,
                )
                .unwrap(),
            )
        })
        .to_vec();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::new(
            vars.today,
            helpers,
            a365(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    );
    let index_on_curve = Arc::new(
        vars.euribor3m
            .clone_with_forwarding(Some(Arc::clone(&curve))),
    );
    for n in [1, 2, 3] {
        let check =
            MakeMultipleResetsSwap::new(years(n), Arc::clone(&index_on_curve), 2, vars.today)
                .with_fixed_rate(0.0)
                .with_settlement_days(0)
                .with_nominal(1.0e6)
                .with_discounting_term_structure(Arc::clone(&curve))
                .build()
                .unwrap();
        let results = DiscountingSwapEngine::new(Arc::clone(&curve), vars.today)
            .calculate(&check)
            .unwrap();
        let implied = check.fair_rate(&results).unwrap();
        assert!((implied - input_rate).abs() <= 1.0e-6, "{n}Y: {implied}");
    }
}

#[test]
fn test_rate_helper_swap() {
    let vars = CommonVars::new();
    let helper = |today| {
        MultipleResetsSwapRateHelper::new(
            0,
            years(2),
            quote(0.05),
            Arc::clone(&vars.euribor3m),
            2,
            today,
        )
        .unwrap()
    };
    let h = helper(vars.today);
    assert_eq!(h.swap().start_date().unwrap(), h.earliest_date());
    assert_eq!(h.swap().floating_leg().len(), 4);
    // C++ moves the global evaluation date and the helper rebuilds its
    // swap; here a helper for the later date has its own
    let later = vars
        .calendar
        .advance(
            vars.today,
            1,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let moved = helper(later);
    assert_ne!(
        moved.swap().start_date().unwrap(),
        h.swap().start_date().unwrap()
    );
    assert_eq!(moved.swap().start_date().unwrap(), moved.earliest_date());
}

#[test]
fn test_maturity_on_holiday() {
    let vars = CommonVars::new();
    // four years from 15 January 2024 is Saturday 15 January 2028; the
    // schedules still start on the start date, without a stub
    let swap = vars
        .make(years(4), 2)
        .with_fixed_rate(0.05)
        .build()
        .unwrap();
    assert_eq!(swap.floating_leg().len(), 8);
    assert_eq!(swap.fixed_leg().len(), 8);
    assert_eq!(swap.fixed_schedule().dates()[0], vars.today);
    assert_eq!(swap.floating_schedule().dates()[0], vars.today);
    assert_eq!(
        swap.maturity_date().unwrap(),
        date(17, Month::January, 2028)
    );
    // with one reset per coupon no error is raised, so a stub would go
    // unnoticed
    let single = vars
        .make(years(4), 1)
        .with_fixed_rate(0.05)
        .build()
        .unwrap();
    assert_eq!(single.floating_leg().len(), 16);
    assert_eq!(single.fixed_leg().len(), 16);
    assert_eq!(single.fixed_schedule().dates()[0], vars.today);
    assert_eq!(
        single.fixed_schedule().dates()[1],
        date(15, Month::April, 2024)
    );
}

#[test]
fn test_rate_helper_last_relevant_date() {
    // The last reset starts on Monday 10 October 2016 (the 8th is a
    // Saturday), so its fixing forecasts Euribor until 10 January 2017, a
    // day after the end of the swap; the curve must reach that date.
    let today = date(6, Month::January, 2016);
    let euribor3m = Arc::new(Euribor3M::new().into_ibor());
    let helper = MultipleResetsSwapRateHelper::new(
        2,
        years(1),
        quote(0.02),
        Arc::clone(&euribor3m),
        2,
        today,
    )
    .unwrap();
    let last_coupon = helper
        .swap()
        .floating_leg()
        .last()
        .unwrap()
        .as_any()
        .downcast_ref::<MultipleResetsCoupon>()
        .unwrap();
    let last_fixing_end = euribor3m
        .maturity_date(
            euribor3m
                .value_date(*last_coupon.fixing_dates().last().unwrap())
                .unwrap(),
        )
        .unwrap();
    assert!(
        helper.latest_relevant_date() >= last_fixing_end,
        "latest relevant date {} before the end of the last fixing period {last_fixing_end}",
        helper.latest_relevant_date()
    );
    assert_eq!(
        helper.maturity_date(),
        helper.swap().maturity_date().unwrap()
    );
    let curve = PiecewiseYieldCurve::new(
        today,
        vec![Arc::new(helper) as Helper],
        a365(),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )
    .unwrap();
    curve.discount_time(1.0, false).unwrap();
}

// ---------------------------------------------------------------------------
// Rust-only checks of conventions the C++ cases leave untested.

/// A 2Y swap with 3M resets compounded semiannually, from `start`.
fn schedules(
    vars: &CommonVars,
    start: Date,
) -> (rustingale_time::Schedule, rustingale_time::Schedule) {
    MakeMultipleResetsSwap::new(years(2), Arc::clone(&vars.euribor3m), 2, vars.today)
        .with_effective_date(start)
        .schedules()
        .unwrap()
}

fn terms_from(vars: &CommonVars, start: Date) -> MultipleResetsSwapTerms {
    let (fixed, resets) = schedules(vars, start);
    MultipleResetsSwapTerms::new(
        SwapType::Payer,
        1.0e6,
        fixed,
        0.05,
        a365(),
        resets,
        Arc::clone(&vars.euribor3m),
        2,
    )
}

#[test]
fn test_coupon_schedule_and_reset_count() {
    let vars = CommonVars::new();
    let swap = MultipleResetsSwap::new(terms_from(&vars, vars.today)).unwrap();
    let resets = swap.full_reset_schedule().dates();
    let coupons = swap.floating_schedule().dates();
    assert_eq!(resets.len(), 9);
    assert_eq!(
        coupons,
        [resets[0], resets[2], resets[4], resets[6], resets[8]]
    );
    let mut terms = terms_from(&vars, vars.today);
    terms.resets_per_coupon = 3;
    let err = MultipleResetsSwap::new(terms).unwrap_err().to_string();
    assert!(
        err.contains("is not a multiple of resetsPerCoupon"),
        "{err}"
    );
}

#[test]
fn test_payments_unadjusted_by_default() {
    // Monday 26 August 2024 is a UK bank holiday but a TARGET business day:
    // payments on the UK calendar stay there, as the coupon schedule is
    // unadjusted (C++ `Schedule(dates)`)
    let vars = CommonVars::new();
    let mut terms = terms_from(&vars, date(26, Month::February, 2024));
    terms.payment_calendar = Some(Calendar::new(UnitedKingdom::new(
        UnitedKingdomMarket::Settlement,
    )));
    let swap = MultipleResetsSwap::new(terms).unwrap();
    assert_eq!(swap.floating_leg()[0].date(), date(26, Month::August, 2024));
    assert_eq!(swap.fixed_leg()[0].date(), date(26, Month::August, 2024));
}

#[test]
fn test_payment_lag_on_the_reset_calendar() {
    // the first coupon ends on Thursday 18 July 2024: two business days
    // later is Monday
    let vars = CommonVars::new();
    let mut terms = terms_from(&vars, date(18, Month::January, 2024));
    terms.payment_lag = 2;
    let swap = MultipleResetsSwap::new(terms).unwrap();
    assert_eq!(swap.floating_leg()[0].date(), date(22, Month::July, 2024));
    assert_eq!(swap.fixed_leg()[0].date(), date(22, Month::July, 2024));
}

#[test]
fn test_spread_raises_the_fair_rate() {
    let vars = CommonVars::new();
    let fair = |spread| {
        let swap = vars
            .make(years(2), 2)
            .with_fixed_rate(0.05)
            .with_floating_leg_spread(spread)
            .build()
            .unwrap();
        swap.fair_rate(&vars.price(&swap)).unwrap()
    };
    let shift = fair(0.001) - fair(0.0);
    assert!((shift - 0.001).abs() < 1.0e-4, "fair-rate shift {shift}");
}

#[test]
fn test_make_multiple_resets_swap_start_dates() {
    let vars = CommonVars::new();
    let start = |make: MakeMultipleResetsSwap| make.build().unwrap().start_date().unwrap();
    let base = |today| {
        MakeMultipleResetsSwap::new(years(2), Arc::clone(&vars.euribor3m), 2, today)
            .with_fixed_rate(0.05)
    };
    // the index's two fixing days by default
    assert_eq!(start(base(vars.today)), date(17, Month::January, 2024));
    // a Saturday is adjusted first: Monday, then two days
    let saturday = date(13, Month::January, 2024);
    assert_eq!(start(base(saturday)), date(17, Month::January, 2024));
    // forward start, on the calendar: Following, or Preceding when
    // negative (17 December 2023 is a Sunday)
    let spot = date(17, Month::January, 2024);
    assert_eq!(
        start(base(vars.today).with_forward_start(Period::new(3, TimeUnit::Days))),
        spot + 5
    );
    assert_eq!(
        start(base(vars.today).with_forward_start(Period::new(-1, TimeUnit::Months))),
        date(15, Month::December, 2023)
    );
    // settlement days and an effective date exclude each other
    let err = base(vars.today)
        .with_settlement_days(0)
        .with_effective_date(vars.today)
        .build()
        .unwrap_err()
        .to_string();
    assert!(err.contains("mutually exclusive"), "{err}");
}

#[test]
fn test_schedules_end_on_the_adjusted_maturity() {
    // 15 January 2028 is a Saturday: both schedules end on Monday 17th
    let vars = CommonVars::new();
    let swap = vars
        .make(years(4), 2)
        .with_fixed_rate(0.05)
        .build()
        .unwrap();
    let last = |schedule: &rustingale_time::Schedule| *schedule.dates().last().unwrap();
    assert_eq!(last(swap.fixed_schedule()), date(17, Month::January, 2028));
    assert_eq!(
        last(swap.full_reset_schedule()),
        date(17, Month::January, 2028)
    );
}

#[test]
fn test_rate_helper_conventions_and_discounting() {
    let vars = CommonVars::new();
    let discount: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(vars.today, 0.03, a365()).unwrap());
    let thirty360 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let helper = MultipleResetsSwapRateHelper::with_conventions(
        0,
        years(3),
        quote(0.0),
        Arc::clone(&vars.euribor3m),
        2,
        Some(Arc::clone(&discount)),
        RateAveragingType::Simple,
        0.002,
        Some(Frequency::Annual),
        Some(thirty360.clone()),
        BusinessDayConvention::Following,
        vars.today,
    )
    .unwrap();
    let terms = helper.swap().terms();
    assert_eq!(terms.averaging_method, RateAveragingType::Simple);
    assert!((terms.spread - 0.002).abs() < 1.0e-16);
    assert_eq!(terms.fixed_day_count, thirty360);
    assert_eq!(helper.swap().fixed_leg().len(), 3);
    assert_eq!(
        terms.fixed_schedule.business_day_convention(),
        BusinessDayConvention::Following
    );
    // the implied quote discounts on the given curve
    let swap = vars
        .make(years(3), 2)
        .with_fixed_rate(0.0)
        .with_averaging_method(RateAveragingType::Simple)
        .with_floating_leg_spread(0.002)
        .with_fixed_leg_frequency(Frequency::Annual)
        .with_fixed_leg_day_count(thirty360)
        .with_fixed_leg_convention(BusinessDayConvention::Following)
        .build()
        .unwrap();
    let results = DiscountingSwapEngine::new(discount, vars.today)
        .calculate(&swap)
        .unwrap();
    let expected = swap.fair_rate(&results).unwrap();
    let implied = helper.implied_quote(&*vars.curve).unwrap();
    assert!(
        (implied - expected).abs() < 1.0e-12,
        "{implied} vs {expected}"
    );
    assert!((implied - swap.fair_rate(&vars.price(&swap)).unwrap()).abs() > 1.0e-6);
}
