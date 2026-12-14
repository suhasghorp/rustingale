//! Port of QuantLib `test-suite/defaultprobabilitycurves.cpp`, and cases for
//! the CDS helpers' options with values from QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::{Compounding, Quote, Rate, Real, SimpleQuote};
use rustingale_engines::{CdsHelperTerms, MidPointCdsEngine, SpreadCdsHelper, UpfrontCdsHelper};
use rustingale_instruments::{
    CdsPricingModel, CreditDefaultSwap, CreditDefaultSwapResults, PricingEngine, ProtectionSide,
};
use rustingale_math::interpolations::{BackwardFlat, Interpolator, Linear, LogLinear};
use rustingale_termstructures::bootstrap::{BootstrapHelper, IterativeBootstrap};
use rustingale_termstructures::credit::{
    CreditBootstrapTrait, DefaultProbabilityHelper, DefaultProbabilityTermStructure,
    FlatHazardRate, InterpolatedHazardRateCurve, PiecewiseDefaultCurve,
};
use rustingale_termstructures::yields::{
    FlatForward, InterpolatedDiscountCurve, InterpolatedZeroCurve, YieldTermStructure,
};
use rustingale_time::calendars::{Target, WeekendsOnly};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, TimeUnit, cds_maturity,
};

fn eval_today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn calendar() -> Calendar {
    Calendar::new(Target::new())
}

fn thirty_360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn actual_360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

/// Actual/360 counting the last day too.
fn actual_360_with_last_day() -> DayCounter {
    DayCounter::new(Actual360::with_include_last_day(true))
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

const RECOVERY_RATE: Real = 0.4;

/// The curve of the bootstrap cases.
fn discount_curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(eval_today(), 0.06, actual_360()).unwrap())
}

/// `swap` priced on `curve`.
fn price<I: Interpolator + Clone + 'static>(
    swap: &CreditDefaultSwap,
    curve: &PiecewiseDefaultCurve<I>,
) -> CreditDefaultSwapResults {
    MidPointCdsEngine::new(
        Arc::new(curve.clone()),
        RECOVERY_RATE,
        discount_curve(),
        eval_today(),
    )
    .with_include_todays_cash_flows(true)
    .calculate(swap)
    .unwrap()
}

fn test_bootstrap_from_spread<I: Interpolator + Clone + 'static>(
    trait_kind: CreditBootstrapTrait,
    interpolator: I,
) {
    let today = eval_today();
    let settlement_days = 1;
    let quotes = [(1, 0.005), (2, 0.006), (3, 0.007), (5, 0.009)];
    let frequency = Frequency::Quarterly;
    let convention = BusinessDayConvention::Following;
    let rule = DateGenerationRule::TwentiethIMM;

    let helpers = quotes.map(|(n, spread)| {
        let terms = CdsHelperTerms::new(
            years(n),
            settlement_days,
            calendar(),
            frequency,
            convention,
            rule,
            thirty_360(),
            RECOVERY_RATE,
            discount_curve(),
        );
        Arc::new(SpreadCdsHelper::new(quote(spread), terms, today).unwrap())
            as DefaultProbabilityHelper
    });
    let curve = PiecewiseDefaultCurve::new(
        today,
        helpers.to_vec(),
        thirty_360(),
        interpolator,
        trait_kind,
    )
    .unwrap();

    for (n, spread) in quotes {
        let protection_start = today + settlement_days;
        let schedule = MakeSchedule::new()
            .from(calendar().adjust(protection_start, convention))
            .to(today + years(n))
            .with_frequency(frequency)
            .unwrap()
            .with_calendar(calendar())
            .with_convention(convention)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(rule)
            .build()
            .unwrap();
        let cds = CreditDefaultSwap::builder(
            ProtectionSide::Buyer,
            1.0,
            spread,
            schedule,
            convention,
            thirty_360(),
        )
        .with_protection_start(protection_start)
        .build()
        .unwrap();

        let computed = price(&cds, &curve).fair_spread().unwrap();
        assert!(
            (spread - computed).abs() <= 1.0e-6,
            "{n} years: fair spread {computed} instead of {spread}"
        );
    }
}

fn test_bootstrap_from_upfront<I: Interpolator + Clone + 'static>(
    trait_kind: CreditBootstrapTrait,
    interpolator: I,
) {
    let today = eval_today();
    let settlement_days = 1;
    let quotes = [(2, 0.01), (3, 0.02), (5, 0.04), (7, 0.06)];
    let fixed_rate = 0.05;
    let frequency = Frequency::Quarterly;
    let convention = BusinessDayConvention::ModifiedFollowing;
    let rule = DateGenerationRule::CDS;
    let upfront_settlement_days = 3;

    let helpers = quotes.map(|(n, upfront)| {
        let terms = CdsHelperTerms {
            last_period_day_counter: Some(actual_360_with_last_day()),
            ..CdsHelperTerms::new(
                years(n),
                settlement_days,
                calendar(),
                frequency,
                convention,
                rule,
                actual_360(),
                RECOVERY_RATE,
                discount_curve(),
            )
        };
        Arc::new(UpfrontCdsHelper::new(quote(upfront), fixed_rate, terms, today).unwrap())
            as DefaultProbabilityHelper
    });
    let curve = PiecewiseDefaultCurve::new(
        today,
        helpers.to_vec(),
        thirty_360(),
        interpolator,
        trait_kind,
    )
    .unwrap();

    for (n, upfront) in quotes {
        let protection_start = today + settlement_days;
        let schedule = MakeSchedule::new()
            .from(protection_start)
            .to(cds_maturity(today, years(n), rule).unwrap().unwrap())
            .with_frequency(frequency)
            .unwrap()
            .with_calendar(calendar())
            .with_convention(convention)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(rule)
            .build()
            .unwrap();
        let upfront_date = calendar()
            .advance(
                today,
                upfront_settlement_days,
                TimeUnit::Days,
                convention,
                false,
            )
            .unwrap();
        let cds = CreditDefaultSwap::builder(
            ProtectionSide::Buyer,
            1.0,
            fixed_rate,
            schedule,
            convention,
            actual_360(),
        )
        .with_upfront(upfront)
        .with_protection_start(protection_start)
        .with_upfront_date(upfront_date)
        .with_last_period_day_counter(actual_360_with_last_day())
        .build()
        .unwrap();

        let computed = price(&cds, &curve).fair_upfront().unwrap();
        assert!(
            (upfront - computed).abs() <= 1.0e-6,
            "{n} years: fair upfront {computed} instead of {upfront}"
        );
    }
}

#[test]
fn test_default_probability() {
    let hazard_rate = 0.0100;
    let hazard_rate_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(hazard_rate));
    let day_counter = DayCounter::new(Actual360::new());
    let calendar = Calendar::new(Target::new());
    let n = 20;

    let tolerance = 1.0e-10;
    let today = eval_today();
    let mut start_date;
    let mut end_date = today;

    let flat_hazard_rate =
        FlatHazardRate::with_quote(today, hazard_rate_quote, day_counter.clone());

    for _ in 0..n {
        start_date = end_date;
        end_date = calendar
            .advance(
                end_date,
                1,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();

        let p_start = flat_hazard_rate
            .default_probability(start_date, false)
            .unwrap();
        let p_end = flat_hazard_rate
            .default_probability(end_date, false)
            .unwrap();

        let p_between_computed = flat_hazard_rate
            .default_probability_range(start_date, end_date, false)
            .unwrap();
        let p_between = p_end - p_start;

        assert!(
            (p_between - p_between_computed).abs() <= tolerance,
            "Failed to reproduce probability(d1, d2): calculated={p_between_computed}, expected={p_between}"
        );

        let t2 = day_counter.year_fraction(today, end_date);
        let time_probability = flat_hazard_rate
            .default_probability_time(t2, false)
            .unwrap();
        let date_probability = flat_hazard_rate
            .default_probability(end_date, false)
            .unwrap();
        assert!(
            (time_probability - date_probability).abs() <= tolerance,
            "single-time ({time_probability}) and single-date ({date_probability}) probabilities do not match"
        );

        let t1 = day_counter.year_fraction(today, start_date);
        let time_range_prob = flat_hazard_rate
            .default_probability_time_range(t1, t2, false)
            .unwrap();
        let date_range_prob = flat_hazard_rate
            .default_probability_range(start_date, end_date, false)
            .unwrap();
        assert!(
            (time_range_prob - date_range_prob).abs() <= tolerance,
            "double-time ({time_range_prob}) and double-date ({date_range_prob}) probabilities do not match"
        );
    }
}

#[test]
fn test_flat_hazard_rate() {
    let hazard_rate = 0.0100;
    let hazard_rate_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(hazard_rate));
    let day_counter = DayCounter::new(Actual360::new());
    let calendar = Calendar::new(Target::new());
    let n = 20;

    let tolerance = 1.0e-10;
    let today = eval_today();
    let start_date = today;
    let mut end_date = start_date;

    let flat_hazard_rate =
        FlatHazardRate::with_quote(today, hazard_rate_quote, day_counter.clone());

    for _ in 0..n {
        end_date = calendar
            .advance(
                end_date,
                1,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let t = day_counter.year_fraction(start_date, end_date);
        let probability = 1.0 - (-hazard_rate * t).exp();
        let computed_probability = flat_hazard_rate.default_probability_time(t, false).unwrap();

        assert!(
            (probability - computed_probability).abs() <= tolerance,
            "Failed to reproduce flat hazard rate probability: computed={computed_probability}, expected={probability}"
        );
    }
}

#[test]
fn test_flat_hazard_consistency() {
    test_bootstrap_from_spread(CreditBootstrapTrait::HazardRate, BackwardFlat);
    test_bootstrap_from_upfront(CreditBootstrapTrait::HazardRate, BackwardFlat);
}

#[test]
fn test_flat_density_consistency() {
    test_bootstrap_from_spread(CreditBootstrapTrait::DefaultDensity, BackwardFlat);
    test_bootstrap_from_upfront(CreditBootstrapTrait::DefaultDensity, BackwardFlat);
}

#[test]
fn test_linear_density_consistency() {
    test_bootstrap_from_spread(CreditBootstrapTrait::DefaultDensity, Linear);
    test_bootstrap_from_upfront(CreditBootstrapTrait::DefaultDensity, Linear);
}

#[test]
fn test_log_linear_survival_consistency() {
    test_bootstrap_from_spread(CreditBootstrapTrait::SurvivalProbability, LogLinear);
    test_bootstrap_from_upfront(CreditBootstrapTrait::SurvivalProbability, LogLinear);
}

#[test]
fn test_single_instrument_bootstrap() {
    let today = eval_today();
    let terms = CdsHelperTerms::new(
        years(2),
        0,
        calendar(),
        Frequency::Quarterly,
        BusinessDayConvention::Following,
        DateGenerationRule::TwentiethIMM,
        thirty_360(),
        RECOVERY_RATE,
        discount_curve(),
    );
    let helper = Arc::new(SpreadCdsHelper::new(quote(0.005), terms, today).unwrap());
    let curve = PiecewiseDefaultCurve::new(
        today,
        vec![Arc::clone(&helper) as DefaultProbabilityHelper],
        thirty_360(),
        BackwardFlat,
        CreditBootstrapTrait::HazardRate,
    )
    .unwrap();
    let implied = helper.implied_quote(&curve).unwrap();
    assert!((implied - 0.005).abs() < 1.0e-12);
}

#[test]
fn test_upfront_bootstrap() {
    // C++ checks that the helper puts the global `includeTodaysCashFlows`
    // back to false; here it is an argument of the engine.
    test_bootstrap_from_upfront(CreditBootstrapTrait::HazardRate, BackwardFlat);
}

fn build_usd_ois_discount_curve(ts_day_counter: DayCounter) -> Arc<dyn YieldTermStructure> {
    let usd_curve_dates = vec![
        Date::new(1, Month::April, 2020).unwrap(),
        Date::new(2, Month::April, 2020).unwrap(),
        Date::new(14, Month::April, 2020).unwrap(),
        Date::new(21, Month::April, 2020).unwrap(),
        Date::new(28, Month::April, 2020).unwrap(),
        Date::new(6, Month::May, 2020).unwrap(),
        Date::new(5, Month::June, 2020).unwrap(),
        Date::new(7, Month::July, 2020).unwrap(),
        Date::new(5, Month::August, 2020).unwrap(),
        Date::new(8, Month::September, 2020).unwrap(),
        Date::new(7, Month::October, 2020).unwrap(),
        Date::new(5, Month::November, 2020).unwrap(),
        Date::new(7, Month::December, 2020).unwrap(),
        Date::new(6, Month::January, 2021).unwrap(),
        Date::new(5, Month::February, 2021).unwrap(),
        Date::new(5, Month::March, 2021).unwrap(),
        Date::new(7, Month::April, 2021).unwrap(),
        Date::new(4, Month::April, 2022).unwrap(),
        Date::new(3, Month::April, 2023).unwrap(),
        Date::new(3, Month::April, 2024).unwrap(),
        Date::new(3, Month::April, 2025).unwrap(),
        Date::new(5, Month::April, 2027).unwrap(),
        Date::new(3, Month::April, 2030).unwrap(),
        Date::new(3, Month::April, 2035).unwrap(),
        Date::new(3, Month::April, 2040).unwrap(),
        Date::new(4, Month::April, 2050).unwrap(),
    ];

    let usd_curve_dfs = vec![
        1.000000000,
        0.999955835,
        0.999931070,
        0.999914629,
        0.999902799,
        0.999887990,
        0.999825782,
        0.999764392,
        0.999709076,
        0.999647785,
        0.999594638,
        0.999536198,
        0.999483093,
        0.999419291,
        0.999379417,
        0.999324981,
        0.999262356,
        0.999575101,
        0.996135441,
        0.995228348,
        0.989366687,
        0.979271200,
        0.961150726,
        0.926265361,
        0.891640651,
        0.839314063,
    ];

    Arc::new(
        InterpolatedDiscountCurve::new(usd_curve_dates, usd_curve_dfs, ts_day_counter).unwrap(),
    )
}

#[test]
fn test_iterative_bootstrap_retries() {
    let asof = Date::new(1, Month::April, 2020).unwrap();
    let ts_day_counter = DayCounter::new(Actual365Fixed::new());
    let usd_yts = build_usd_ois_discount_curve(ts_day_counter.clone());

    let cds_spreads = [
        (Period::new(6, TimeUnit::Months), 2.957980250),
        (Period::new(1, TimeUnit::Years), 3.076933100),
        (Period::new(2, TimeUnit::Years), 2.944524520),
        (Period::new(3, TimeUnit::Years), 2.844498960),
        (Period::new(4, TimeUnit::Years), 2.769234420),
        (Period::new(5, TimeUnit::Years), 2.713474100),
    ];
    let instruments: Vec<DefaultProbabilityHelper> = cds_spreads
        .iter()
        .map(|&(tenor, spread)| {
            let terms = CdsHelperTerms {
                last_period_day_counter: Some(actual_360_with_last_day()),
                ..CdsHelperTerms::new(
                    tenor,
                    1,
                    Calendar::new(WeekendsOnly),
                    Frequency::Quarterly,
                    BusinessDayConvention::Following,
                    DateGenerationRule::CDS2015,
                    actual_360(),
                    0.035,
                    Arc::clone(&usd_yts),
                )
            };
            Arc::new(SpreadCdsHelper::new(quote(spread), terms, asof).unwrap())
                as DefaultProbabilityHelper
        })
        .collect();

    let test_date = Date::new(21, Month::December, 2020).unwrap();

    // 1. Default IterativeBootstrap fails at 1st alive instrument.
    let err1 = PiecewiseDefaultCurve::new(
        asof,
        instruments.clone(),
        ts_day_counter.clone(),
        LogLinear,
        CreditBootstrapTrait::SurvivalProbability,
    )
    .unwrap_err();
    assert!(
        err1.to_string()
            .contains("1st iteration: failed at 1st alive instrument"),
        "unexpected error message: {err1}"
    );

    // 2. IterativeBootstrap with 4 retries (max_attempts = 5, max_factor = 1.0, min_factor = 10.0)
    // fails at 3rd alive instrument.
    let ib = IterativeBootstrap::new()
        .with_max_attempts(5)
        .with_max_factor(1.0)
        .with_min_factor(10.0);
    let err2 = PiecewiseDefaultCurve::with_bootstrap(
        asof,
        instruments.clone(),
        ts_day_counter.clone(),
        LogLinear,
        CreditBootstrapTrait::SurvivalProbability,
        ib,
    )
    .unwrap_err();
    assert!(
        err2.to_string()
            .contains("1st iteration: failed at 3rd alive instrument"),
        "unexpected error message: {err2}"
    );

    // 3. IterativeBootstrap with retries and dont_throw = true succeeds with fallback curve.
    let ib_no_throw = IterativeBootstrap::new()
        .with_max_attempts(5)
        .with_max_factor(1.0)
        .with_min_factor(10.0)
        .with_dont_throw(true)
        .with_dont_throw_steps(2);
    let curve = PiecewiseDefaultCurve::with_bootstrap(
        asof,
        instruments,
        ts_day_counter,
        LogLinear,
        CreditBootstrapTrait::SurvivalProbability,
        ib_no_throw,
    )
    .unwrap();
    let surv = curve.survival_probability(test_date, false).unwrap();
    assert!(surv > 0.0 && surv <= 1.0);
}

#[test]
fn test_jumps() {
    let today = Date::new(15, Month::June, 2024).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let tolerance = 1.0e-10;

    let dates = vec![today, today + 10 * 365];
    let rates = vec![0.02, 0.02];

    let ratio = |jumps: Vec<Arc<dyn Quote>>, jump_dates: Vec<Date>, t: Real| -> (Real, Real) {
        let yield_curve = InterpolatedZeroCurve::with_jumps(
            dates.clone(),
            rates.clone(),
            dc.clone(),
            Calendar::new(Target::new()),
            jumps.clone(),
            jump_dates.clone(),
            &Linear,
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap();
        let credit_curve = InterpolatedHazardRateCurve::with_jumps(
            dates.clone(),
            rates.clone(),
            dc.clone(),
            Calendar::new(Target::new()),
            jumps,
            jump_dates,
            &Linear,
        )
        .unwrap();
        let bare = (-0.02 * t).exp();
        (
            yield_curve.discount_time(t, false).unwrap() / bare,
            credit_curve.survival_probability_time(t, false).unwrap() / bare,
        )
    };

    let q: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.99));

    // A jump whose date is already in the past must be ignored.
    let (y, c) = ratio(vec![Arc::clone(&q)], vec![today - 30], 1.0);
    assert!((y - 1.0).abs() <= tolerance);
    assert!((c - y).abs() <= tolerance);

    // A jump on the reference date must be ignored.
    let (y, c) = ratio(vec![Arc::clone(&q)], vec![today], 1.0);
    assert!((y - 1.0).abs() <= tolerance);
    assert!((c - y).abs() <= tolerance);

    // Unsorted jump dates: the jump before t applies, the one after does not.
    let a: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.90));
    let b: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.95));
    let (y, c) = ratio(vec![a, b], vec![today + 5 * 365, today + 365], 2.0);
    assert!((y - 0.95).abs() <= tolerance);
    assert!((c - y).abs() <= tolerance);

    // A jump inside the interval still applies.
    let (y, c) = ratio(vec![q], vec![today + 180], 1.0);
    assert!((y - 0.99).abs() <= tolerance);
    assert!((c - y).abs() <= tolerance);
}

/// The terms of the cases below, for `n` years.
fn standard_terms(n: i32, model: CdsPricingModel) -> CdsHelperTerms {
    let discount_curve =
        FlatForward::continuous(eval_today(), 0.03, DayCounter::new(Actual365Fixed::new()));
    CdsHelperTerms {
        last_period_day_counter: Some(actual_360_with_last_day()),
        model,
        ..CdsHelperTerms::new(
            years(n),
            1,
            Calendar::new(WeekendsOnly),
            Frequency::Quarterly,
            BusinessDayConvention::Following,
            DateGenerationRule::CDS2015,
            actual_360(),
            RECOVERY_RATE,
            Arc::new(discount_curve.unwrap()),
        )
    }
}

fn assert_close(actual: Real, expected: Real) {
    assert!(
        (actual - expected).abs() <= 1.0e-12 * expected.abs(),
        "{actual} instead of {expected}"
    );
}

/// Checks a helper's quote on a 2% hazard rate, its earliest date and its
/// latest date under the mid-point model (a day later under ISDA's).
fn check_helper(
    helper: &dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>,
    model: CdsPricingModel,
    quotes: [Real; 2],
    [earliest, latest]: [Date; 2],
) {
    let curve = FlatHazardRate::new(eval_today(), 0.02, DayCounter::new(Actual365Fixed::new()));
    let (expected, latest) = match model {
        CdsPricingModel::Midpoint => (quotes[0], latest),
        CdsPricingModel::Isda => (quotes[1], latest + 1),
    };
    assert_close(helper.implied_quote(&curve).unwrap(), expected);
    assert_eq!(helper.earliest_date(), earliest);
    assert_eq!(helper.latest_date(), latest);
    assert_eq!(helper.pillar_date(), latest);
}

#[test]
fn spread_helpers_match_cpp() {
    use CdsPricingModel::{Isda, Midpoint};
    let date = |d, m, y| Date::new(d, m, y).unwrap();
    let march_20 = date(20, Month::March, 2025);

    for model in [Midpoint, Isda] {
        let check = |terms, quotes, dates| {
            let helper = SpreadCdsHelper::new(quote(0.01), terms, eval_today()).unwrap();
            check_helper(&helper, model, quotes, dates);
        };
        check(
            standard_terms(5, model),
            [0.011_882_465_893_039_354, 0.011_888_427_715_936_477],
            [march_20, date(20, Month::June, 2030)],
        );
        check(
            CdsHelperTerms {
                start_date: Some(march_20),
                trade_date: Some(date(14, Month::May, 2025)),
                rebates_accrual: false,
                ..standard_terms(3, model)
            },
            [0.011_257_416_397_303_746, 0.011_266_901_481_710_487],
            [march_20, date(20, Month::June, 2028)],
        );
        let on_imm_dates = || CdsHelperTerms {
            calendar: calendar(),
            rule: DateGenerationRule::TwentiethIMM,
            last_period_day_counter: None,
            ..standard_terms(2, model)
        };
        let end = date(21, Month::June, 2027);
        check(
            on_imm_dates(),
            [0.011_879_261_566_440_254, 0.011_894_262_625_890_59],
            [date(16, Month::May, 2025), end],
        );
        check(
            CdsHelperTerms {
                start_date: Some(date(17, Month::May, 2025)), // a Saturday
                ..on_imm_dates()
            },
            [0.011_928_573_146_085_792, 0.011_943_631_617_114_833],
            [date(19, Month::May, 2025), end],
        );
    }

    let without_accrual = |model| {
        let terms = CdsHelperTerms {
            settles_accrual: false,
            pays_at_default_time: false,
            ..standard_terms(5, model)
        };
        let curve = FlatHazardRate::new(eval_today(), 0.02, DayCounter::new(Actual365Fixed::new()));
        SpreadCdsHelper::new(quote(0.01), terms, eval_today())
            .unwrap()
            .implied_quote(&curve)
    };
    assert_close(
        without_accrual(Midpoint).unwrap(),
        0.011_868_357_071_404_882,
    );
    assert!(without_accrual(Isda).is_err());
}

#[test]
fn upfront_helpers_match_cpp() {
    let dates = [
        Date::new(20, Month::March, 2025).unwrap(),
        Date::new(20, Month::June, 2030).unwrap(),
    ];
    for model in [CdsPricingModel::Midpoint, CdsPricingModel::Isda] {
        let terms = |settlement_days| CdsHelperTerms {
            settlement_days,
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            ..standard_terms(5, model)
        };
        let helper = UpfrontCdsHelper::new(quote(0.01), 0.05, terms(1), eval_today()).unwrap();
        let quotes = [-0.173_298_549_894_331_13, -0.173_287_231_005_042_79];
        check_helper(&helper, model, quotes, dates);

        // paid today
        let helper = UpfrontCdsHelper::with_upfront_settlement_days(
            quote(0.01),
            0.05,
            terms(0),
            eval_today(),
            0,
        )
        .unwrap();
        let quotes = [-0.173_330_660_119_437_43, -0.173_351_610_772_240_71];
        check_helper(&helper, model, quotes, dates);
    }
}

#[test]
fn curves_on_either_model_match_cpp() {
    let nodes = |trait_kind, model| -> Vec<Real> {
        let helpers = [(1, 0.005), (3, 0.008), (5, 0.011)].map(|(n, spread): (i32, Rate)| {
            let terms = standard_terms(n, model);
            Arc::new(SpreadCdsHelper::new(quote(spread), terms, eval_today()).unwrap())
                as DefaultProbabilityHelper
        });
        let day_counter = DayCounter::new(Actual365Fixed::new());
        let (today, helpers) = (eval_today(), helpers.to_vec());
        if trait_kind == CreditBootstrapTrait::HazardRate {
            PiecewiseDefaultCurve::new(today, helpers, day_counter, BackwardFlat, trait_kind)
                .unwrap()
                .data()
                .to_vec()
        } else {
            PiecewiseDefaultCurve::new(today, helpers, day_counter, LogLinear, trait_kind)
                .unwrap()
                .data()
                .to_vec()
        }
    };
    for (trait_kind, model, expected) in [
        (
            CreditBootstrapTrait::SurvivalProbability,
            CdsPricingModel::Midpoint,
            [
                1.0,
                0.990_752_203_392_971_3,
                0.958_742_162_843_852_9,
                0.907_603_656_628_489_9,
            ],
        ),
        (
            CreditBootstrapTrait::HazardRate,
            CdsPricingModel::Midpoint,
            [
                0.008_414_765_202_537_727,
                0.008_414_765_202_537_727,
                0.016_443_664_433_932_84,
                0.027_407_198_251_991_602,
            ],
        ),
        (
            CreditBootstrapTrait::SurvivalProbability,
            CdsPricingModel::Isda,
            [
                1.0,
                0.990_752_353_495_384_8,
                0.958_716_957_258_395,
                0.907_546_066_487_157_9,
            ],
        ),
        (
            CreditBootstrapTrait::HazardRate,
            CdsPricingModel::Isda,
            [
                0.008_393_799_697_455_184,
                0.008_393_799_697_455_184,
                0.016_456_903_626_932_418,
                0.027_425_780_434_893_198,
            ],
        ),
    ] {
        for (actual, expected) in nodes(trait_kind, model).into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1.0e-10,
                "{trait_kind:?}, {model:?}: {actual} instead of {expected}"
            );
        }
    }
}
