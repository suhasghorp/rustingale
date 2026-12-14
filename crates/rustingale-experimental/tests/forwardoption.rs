//! Port of the cases QuantLib `test-suite/forwardoption.cpp` runs on
//! `AnalyticHestonForwardEuropeanEngine` of `ql/experimental/forward`; the
//! others are in `rustingale-engines`.
//!
//! Values labelled "QuantLib 1.44" were printed by a reference program built
//! on it.

use std::sync::{Arc, RwLock};

use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticHestonEngine, McAccuracy, McForwardEuropeanHestonEngine, McTimeSteps,
};
use rustingale_experimental::AnalyticHestonForwardEuropeanEngine;
use rustingale_instruments::{ForwardVanillaOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::HestonProcess;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Date, Exercise, Month, Period, TimeUnit};

use OptionType::{Call, Put};

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat_rate(r: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), r, Actual360::new().into()).unwrap())
}

/// A spot of 100, with `[v0, kappa, theta, sigma, rho]`.
fn heston(q: Real, r: Real, [v0, kappa, theta, sigma, rho]: [Real; 5]) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        flat_rate(r),
        flat_rate(q),
        SimpleQuote::new(100.0).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ))
}

/// The parameters of `testHestonAnalyticalVsMCPrices`.
const FAST: [Real; 5] = [0.09, 11.35, 0.022, 0.618, -0.5];
/// Those of the second part of `testHestonMCPrices`.
const SMILE: [Real; 5] = [0.245 * 0.245, 1.0, 0.08, 0.39, -0.93];

fn option(
    option_type: OptionType,
    moneyness: Real,
    reset: Date,
    expiry: Date,
) -> ForwardVanillaOption {
    ForwardVanillaOption::new(
        moneyness,
        reset,
        PlainVanillaPayoff::new(option_type, 0.0),
        Exercise::european(expiry),
    )
    .unwrap()
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}"
    );
}

/// `testHestonMCPrices`, the analytic check of its second part: with the
/// reset today the option is a vanilla one. C++'s tolerance is 5e-4 of the
/// spot, 5e-2.
#[test]
fn test_heston_mc_prices_analytic_forward() {
    let process = heston(0.04, 0.01, SMILE);
    let model = HestonModel::new(Arc::clone(&process)).unwrap();
    let vanilla_engine = AnalyticHestonEngine::with_laguerre(Arc::new(RwLock::new(model)), 192);
    let engine = AnalyticHestonForwardEuropeanEngine::new(process);
    let expiry = today() + Period::new(1, TimeUnit::Years);
    for option_type in [Call, Put] {
        for moneyness in [0.8, 0.9, 1.0, 1.1, 1.2] {
            let vanilla = VanillaOption::new(
                PlainVanillaPayoff::new(option_type, 100.0 * moneyness),
                Exercise::european(expiry),
            );
            let forward = option(option_type, moneyness, today(), expiry);
            assert_close(
                &format!("{option_type:?} {moneyness}"),
                engine.calculate(&forward).unwrap().value,
                vanilla_engine.calculate(&vanilla).unwrap().value,
                1e-9,
            );
        }
    }
}

/// `testHestonAnalyticalVsMCPrices`. C++'s loop skips the moneyness of 1 by a
/// slip in its index; it is checked here with the tolerances listed for it.
#[test]
fn test_heston_analytical_vs_mc_prices() {
    let process = heston(0.03, 0.005, FAST);
    let analytic = AnalyticHestonForwardEuropeanEngine::new(Arc::clone(&process));
    let monte_carlo = McForwardEuropeanHestonEngine::<PseudoRandom>::new(
        process,
        McTimeSteps::Total(50),
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42);
    let control = monte_carlo.clone().with_control_variate(true);
    let reset = today() + Period::new(6, TimeUnit::Months);
    let expiry = today() + Period::new(1, TimeUnit::Years);
    // relative to the spot
    for (option_type, tolerances) in [(Call, [0.002, 0.001, 0.001]), (Put, [0.001, 0.003, 0.003])] {
        for (moneyness, tolerance) in [0.8, 1.0, 1.2].into_iter().zip(tolerances) {
            let option = option(option_type, moneyness, reset, expiry);
            let expected = analytic.calculate(&option).unwrap().value;
            for engine in [&monte_carlo, &control] {
                let simulated = engine.calculate(&option).unwrap().value;
                let case = format!("{option_type:?} {moneyness}");
                assert_close(&case, simulated, expected, 100.0 * tolerance);
            }
        }
    }
}

/// QuantLib 1.44's values (not in QuantLib's suite), less the error of its
/// 128-point rule for the variance, on which the density adds up to 1.000187.
/// The errors were computed apart from both libraries, as the difference
/// between that rule and a fine one; a put has its call's, by parity.
#[test]
fn against_cpp() {
    let expiry = today() + Period::new(1, TimeUnit::Years);
    let reset = today() + 184;
    let engine = AnalyticHestonForwardEuropeanEngine::new(heston(0.03, 0.005, FAST));
    let cases = [
        (
            0.8,
            18.633_082_059_182_765,
            0.213_843_208_152_978_72,
            3.468_95e-3,
        ),
        (
            1.0,
            3.315_971_049_802_676,
            4.542_954_122_796_140_3,
            5.5286e-4,
        ),
        (
            1.2,
            0.055_552_661_416_355_87,
            20.928_757_658_433_06,
            4.50e-6,
        ),
    ];
    for (moneyness, call, put, error) in cases {
        for (option_type, quantlib) in [(Call, call), (Put, put)] {
            let option = option(option_type, moneyness, reset, expiry);
            let calculated = engine.calculate(&option).unwrap().value;
            let case = format!("{option_type:?} {moneyness}");
            assert_close(&case, calculated, quantlib - error, 1e-5);
        }
    }
}

/// The price is continuous as the reset nears today, where C++ gives NaN for
/// a day or two, and for `kappa = rho sigma`, where it fails (not in
/// QuantLib's suite).
#[test]
fn close_resets_and_slow_reversion() {
    let expiry = today() + 365;
    for parameters in [
        FAST,
        SMILE,
        [0.04, 0.5, 0.04, 1.0, 0.5],
        [0.04, 0.3, 0.04, 1.0, 0.5],
    ] {
        let engine = AnalyticHestonForwardEuropeanEngine::new(heston(0.03, 0.005, parameters));
        let values = [0, 1, 2, 3].map(|days| {
            engine
                .calculate(&option(Call, 1.0, today() + days, expiry))
                .unwrap()
                .value
        });
        // almost linear in the reset date
        let steps = [1, 2, 3].map(|i| values[i] - values[i - 1]);
        for pair in steps.windows(2) {
            assert!(pair[0] < 0.0, "{values:?}");
            assert_close("slope", pair[1] / pair[0], 1.0, 0.03);
        }
    }
    let values = [0.5 - 1e-7, 0.5, 0.5 + 1e-7].map(|kappa| {
        AnalyticHestonForwardEuropeanEngine::new(heston(0.03, 0.005, [0.04, kappa, 0.04, 1.0, 0.5]))
            .calculate(&option(Call, 1.0, today() + 182, expiry))
            .unwrap()
            .value
    });
    assert_close("below", values[0], values[1], 1e-5);
    assert_close("above", values[2], values[1], 1e-5);
}

/// With next to no volatility of the variance, here a `sigma` C++ refuses,
/// the option is Black-Scholes', on the variance from the reset to expiry
/// (not in QuantLib's suite).
#[test]
fn small_volatility_of_variance_is_black_scholes() {
    let engine =
        AnalyticHestonForwardEuropeanEngine::new(heston(0.0, 0.0, [0.04, 1.0, 0.04, 0.002, 0.0]));
    let value = engine
        .calculate(&option(Call, 1.0, today() + 180, today() + 360))
        .unwrap()
        .value;
    // at the money without rates: S (2 N(vol sqrt(t) / 2) - 1)
    let half = 0.5 * 0.2 * 0.5_f64.sqrt();
    let phi = rustingale_math::distributions::CumulativeNormalDistribution::standard().value(half);
    assert_close("Black-Scholes", value, 100.0 * (2.0 * phi - 1.0), 1e-4);
}

/// Expiry and the input the engine refuses (not in QuantLib's suite).
#[test]
fn expiry_and_errors() {
    let engine = AnalyticHestonForwardEuropeanEngine::new(heston(0.03, 0.005, FAST));
    let check = |result: rustingale_core::Result<OptionResults>, message: &str| {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    };
    let expired = option(Call, 1.0, today() - 10, today() - 1);
    assert_close(
        "expired",
        engine.calculate(&expired).unwrap().value,
        0.0,
        0.0,
    );
    let started = option(Call, 1.0, today() - 10, today() + 100);
    check(engine.calculate(&started), "cannot be in the past");
    let (reset, expiry) = (today() + 10, today() + 100);
    let american = ForwardVanillaOption::new(
        1.0,
        reset,
        PlainVanillaPayoff::new(Call, 0.0),
        Exercise::american(today(), expiry, false).unwrap(),
    )
    .unwrap();
    check(engine.calculate(&american), "not an European");
    let digital = ForwardVanillaOption::new(
        1.0,
        reset,
        CashOrNothingPayoff::new(Call, 0.0, 1.0),
        Exercise::european(expiry),
    )
    .unwrap();
    check(engine.calculate(&digital), "non plain");
}
