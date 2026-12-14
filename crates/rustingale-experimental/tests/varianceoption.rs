//! Port of QuantLib `test-suite/varianceoption.cpp`.

use std::sync::Arc;

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote, StrikedPayoff,
};
use rustingale_experimental::varianceoption::{IntegralHestonVarianceOptionEngine, VarianceOption};
use rustingale_instruments::PricingEngine;
use rustingale_models::processes::HestonProcess;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Date, DayCounter, Month};

use OptionType::{Call, Put};

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

/// Initial variance, kappa, theta, sigma and risk-free rate.
type HestonData = [Real; 5];

fn engine_with_dividends(
    [v0, kappa, theta, sigma, r]: HestonData,
    q: Real,
) -> IntegralHestonVarianceOptionEngine {
    let flat = |rate| {
        Arc::new(FlatForward::continuous(today(), rate, DayCounter::new(Actual360::new())).unwrap())
    };
    IntegralHestonVarianceOptionEngine::new(Arc::new(HestonProcess::new(
        flat(r),
        flat(q),
        SimpleQuote::new(1.0).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        -0.5,
    )))
}

fn engine(data: HestonData) -> IntegralHestonVarianceOptionEngine {
    engine_with_dividends(data, 0.0)
}

fn option(payoff: impl Into<StrikedPayoff>, notional: Real, days: i32) -> VarianceOption {
    VarianceOption::new(payoff, notional, today(), today() + days).unwrap()
}

fn vanilla(option_type: OptionType, strike: Real, days: i32) -> VarianceOption {
    option(PlainVanillaPayoff::new(option_type, strike), 1.0, days)
}

#[track_caller]
fn check(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{calculated}, expected {expected} within {tolerance}"
    );
}

#[test]
fn test_integral_heston() {
    let call = engine([2.0, 2.0, 0.01, 0.1, 0.0])
        .calculate(&vanilla(Call, 0.05, 540))
        .unwrap();
    check(call.npv(), 0.910_461_9, 1.0e-7);

    let put = engine([1.5, 2.0, 0.01, 0.1, 0.0])
        .calculate(&vanilla(Put, 0.7, 360))
        .unwrap();
    check(put.npv(), 0.046_679_6, 1.0e-7);
}

/// Not in QuantLib's suite: values of QuantLib 1.44.
#[test]
fn values_match_quantlib() {
    let low = [1.5, 2.0, 0.01, 0.1, 0.0];
    let high = [1.5, 2.0, 0.2, 0.5, 0.03];
    for (data, payoff, expected) in [
        (
            low,
            StrikedPayoff::from(PlainVanillaPayoff::new(Call, 0.7)),
            0.007_667_378_096_675_93,
        ),
        (
            low,
            PlainVanillaPayoff::new(Put, 0.7).into(),
            0.466_795_635_783_045,
        ),
        (
            high,
            PlainVanillaPayoff::new(Call, 0.7).into(),
            0.913_649_211_529_487,
        ),
        (
            high,
            PlainVanillaPayoff::new(Put, 0.7).into(),
            0.310_529_106_741_734,
        ),
        (
            high,
            CashOrNothingPayoff::new(Call, 0.7, 1.0).into(),
            6.551_947_218_470_53,
        ),
        (
            [0.09, 1.5, 0.06, 0.4, 0.03],
            PlainVanillaPayoff::new(Put, 0.07).into(),
            0.121_393_994_751_001,
        ),
    ] {
        let value = engine(data).calculate(&option(payoff, 10.0, 360)).unwrap();
        check(value.npv(), expected, 1e-9);
    }
}

/// Not in QuantLib's suite: a finer grid brings a put to its parity with the
/// call. The last parameters make C++ reject the call.
#[test]
fn finer_grid_converges_to_parity() {
    for (data, strike) in [
        ([1.5, 2.0, 0.01, 0.1, 0.0], 0.7),
        ([1.5, 2.0, 0.2, 0.5, 0.03], 0.7),
        ([0.09, 1.5, 0.06, 0.4, 0.03], 0.07),
    ] {
        let [v0, kappa, theta, _, r] = data;
        let engine = engine(data);
        let mean = theta + (1.0 - (-kappa).exp()) / kappa * (v0 - theta);
        let call = engine.calculate(&vanilla(Call, strike, 360)).unwrap().npv();
        let expected = call - (-r).exp() * (mean - strike);
        let error = |n| {
            let engine = engine.clone().with_grid_points(n).unwrap();
            let put = engine.calculate(&vanilla(Put, strike, 360)).unwrap().npv();
            (put - expected).abs()
        };
        assert!(error(4096) < 1e-3, "{data:?}: {}", error(4096));
        assert!(error(1 << 20) < 1e-5, "{data:?}: {}", error(1 << 20));
    }
}

/// Not in QuantLib's suite: C++ refuses a dividend yield.
#[test]
fn dividends_do_not_matter() {
    let data = [1.5, 2.0, 0.2, 0.5, 0.03];
    for option in [vanilla(Call, 0.7, 360), vanilla(Put, 0.7, 360)] {
        let without = engine(data).calculate(&option).unwrap().npv();
        let with = engine_with_dividends(data, 0.04)
            .calculate(&option)
            .unwrap();
        check(with.npv(), without, 0.0);
    }
}

/// Not in QuantLib's suite: a call struck at 0 is the mean variance.
#[test]
fn zero_strike_call_is_the_mean() {
    let value = engine([0.09, 1.5, 0.06, 0.4, 0.0])
        .calculate(&vanilla(Call, 0.0, 720))
        .unwrap();
    let mean = 0.12 + (1.0 - (-3.0_f64).exp()) / 1.5 * 0.03;
    check(value.npv(), mean, 1e-12);
}

/// Not in QuantLib's suite.
#[test]
fn expiry_and_bad_inputs() {
    let good = engine([1.5, 2.0, 0.2, 0.5, 0.03]);
    let expired = good.calculate(&vanilla(Call, 0.7, 0)).unwrap();
    check(expired.npv(), 0.0, 0.0);

    let payoff = PlainVanillaPayoff::new(Call, 0.7);
    for notional in [0.0, -1.0, Real::NAN] {
        assert!(VarianceOption::new(payoff, notional, today(), today() + 360).is_err());
    }
    for n in [0, 8, 1000, 1 << 25] {
        assert!(good.clone().with_grid_points(n).is_err());
    }
    let call = vanilla(Call, 0.7, 360);
    for data in [
        // the Feller condition does not hold
        [1.5, 2.0, 0.01, 0.5, 0.03],
        [1.5, -2.0, -0.2, 0.5, 0.03],
        [1.5, 2.0, 0.2, 0.0, 0.03],
    ] {
        assert!(engine(data).calculate(&call).is_err(), "{data:?}");
    }
}
