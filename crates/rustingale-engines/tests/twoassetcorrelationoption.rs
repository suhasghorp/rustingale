//! Port of QuantLib `test-suite/twoassetcorrelationoption.cpp`.
//!
//! C++ prices on today's date; here on 8 December 2026. Values "of QuantLib
//! 1.44" were computed with the reference C++ build.

use std::sync::Arc;

use rustingale_core::{
    OptionType::{self, Call, Put},
    PlainVanillaPayoff, Real, SimpleQuote,
};
use rustingale_engines::{AnalyticEuropeanEngine, AnalyticTwoAssetCorrelationEngine};
use rustingale_instruments::{PricingEngine, TwoAssetCorrelationOption, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn european(days: i32) -> Exercise {
    Exercise::european(today() + days)
}

/// Flat Black-Scholes-Merton market, all curves Actual/360.
fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today(), q, dc()).unwrap()),
            Arc::new(FlatForward::continuous(today(), r, dc()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

#[track_caller]
fn assert_near(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}, tolerance {tolerance}"
    );
}

fn vanilla(payoff: PlainVanillaPayoff, days: i32, p: &Arc<GeneralizedBlackScholesProcess>) -> Real {
    AnalyticEuropeanEngine::new(Arc::clone(p))
        .calculate(&VanillaOption::new(payoff, european(days)))
        .unwrap()
        .value
}

/// Strikes 50 and 70, in the market of `(s, q, v)` for each asset.
fn value(
    option_type: OptionType,
    days: i32,
    asset1: (Real, Real, Real),
    asset2: (Real, Real, Real),
    correlation: Real,
) -> Real {
    let option = TwoAssetCorrelationOption::new(option_type, 50.0, 70.0, european(days)).unwrap();
    AnalyticTwoAssetCorrelationEngine::new(
        process(asset1.0, asset1.1, 0.1, asset1.2),
        process(asset2.0, asset2.1, 0.1, asset2.2),
        correlation,
    )
    .calculate(&option)
    .unwrap()
    .value
}

/// Haug's value, and QuantLib 1.44's own with dividends.
#[test]
fn test_analytic_engine() {
    let haug = value(Call, 180, (52.0, 0.0, 0.2), (65.0, 0.0, 0.3), 0.75);
    assert_near(haug, 4.7073, 1e-4);
    let with_dividends =
        |option_type| value(option_type, 200, (52.0, 0.02, 0.2), (65.0, 0.03, 0.3), 0.75);
    assert_near(with_dividends(Call), 4.612_892_758_663_381, 1e-13);
    assert_near(with_dividends(Put), 4.454_829_131_663_736, 1e-13);
}

/// With the first asset sure to be in the money, only the second matters.
#[test]
fn test_deep_in_the_money_first_asset_gives_a_vanilla_option() {
    for (option_type, s1) in [(Call, 5000.0), (Put, 0.5)] {
        let calculated = value(option_type, 200, (s1, 0.02, 0.2), (65.0, 0.03, 0.3), 0.75);
        let p = process(65.0, 0.03, 0.1, 0.3);
        let expected = vanilla(PlainVanillaPayoff::new(option_type, 70.0), 200, &p);
        assert_near(calculated, expected, 1e-10);
    }
}

#[test]
fn test_expired_and_invalid_options() {
    assert_eq!(
        value(Call, -1, (52.0, 0.0, 0.2), (65.0, 0.0, 0.3), 0.75),
        0.0
    );
    assert!(TwoAssetCorrelationOption::new(Call, 0.0, 70.0, european(1)).is_err());
}
