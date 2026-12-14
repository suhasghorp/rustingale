//! Port of QuantLib `test-suite/lookbackoptions.cpp`: the analytic engines
//! for continuous floating- and fixed-strike lookbacks, full and
//! partial-time, against Haug's tables, and the Monte Carlo engine against
//! them.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its
//! own immutable market. C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticContinuousFixedLookbackEngine, AnalyticContinuousFloatingLookbackEngine,
    AnalyticContinuousPartialFixedLookbackEngine, AnalyticContinuousPartialFloatingLookbackEngine,
    McAccuracy, McLookbackEngine, McTimeSteps,
};
use rustingale_instruments::{
    ContinuousFixedLookbackOption, ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption, ContinuousPartialFloatingLookbackOption, Instrument,
    OptionResults, PricingEngine,
};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use OptionType::{Call, Put};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// `today + round(360 t)` days (C++ `timeToDays`).
fn time_to_days(t: Real) -> Date {
    #[expect(clippy::cast_possible_truncation, reason = "a day count")]
    let days = (t * 360.0).round() as i32;
    today() + days
}

/// Flat Black-Scholes-Merton market on `today`, all curves Actual/360.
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

fn check(label: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{label}: calculated {calculated}, expected {expected}, error {error}"
    );
}

/// Haug (1998), pp. 61-62, and Broadie, Glasserman and Kou (1999), pp.
/// 70-74: `(type, minmax, s, q, r, t, v, value)`, to 1e-4.
#[test]
fn test_analytic_continuous_floating_lookback() {
    #[rustfmt::skip]
    let values = [
        (Call, 100.0, 120.0, 0.06, 0.10, 0.50, 0.30, 25.3533),
        (Call, 100.0, 100.0, 0.00, 0.05, 1.00, 0.30, 23.7884),
        (Call, 100.0, 100.0, 0.00, 0.05, 0.20, 0.30, 10.7190),
        (Call, 100.0, 110.0, 0.00, 0.05, 0.20, 0.30, 14.4597),
        (Put, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 15.3526),
        (Put, 110.0, 100.0, 0.00, 0.10, 0.50, 0.30, 16.8468),
        (Put, 120.0, 100.0, 0.00, 0.10, 0.50, 0.30, 21.0645),
    ];
    for (option_type, minmax, s, q, r, t, v, expected) in values {
        let option = ContinuousFloatingLookbackOption::new(
            minmax,
            option_type,
            Exercise::european(time_to_days(t)),
        )
        .unwrap();
        let engine = AnalyticContinuousFloatingLookbackEngine::new(process(s, q, r, v));
        let calculated = engine.calculate(&option).unwrap().value;
        check(
            &format!("{option_type} s {s} minmax {minmax} t {t}"),
            calculated,
            expected,
            1e-4,
        );
    }
}

/// Haug (1998), pp. 63-64: `(type, strike, minmax, s, q, r, t, v, value)`,
/// to 1e-4.
#[test]
fn test_analytic_continuous_fixed_lookback() {
    #[rustfmt::skip]
    let values = [
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 13.2687),
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 18.9263),
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 24.9857),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 8.5126),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 14.1702),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 20.2296),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 4.3908),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 9.8905),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 15.8512),
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 18.3241),
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 26.0731),
        (Call, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 34.7116),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 13.8000),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 21.5489),
        (Call, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 30.1874),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 9.5445),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 17.2965),
        (Call, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 25.9002),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 0.6899),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 4.4448),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 8.9213),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 3.3917),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 8.3177),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 13.1579),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.10, 8.1478),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.20, 13.0739),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 0.50, 0.30, 17.9140),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 1.0534),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 6.2813),
        (Put, 95.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 12.2376),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 3.8079),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 10.1294),
        (Put, 100.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 16.3889),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.10, 8.3321),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.20, 14.6536),
        (Put, 105.0, 100.0, 100.0, 0.00, 0.10, 1.00, 0.30, 20.9130),
    ];
    for (option_type, strike, minmax, s, q, r, t, v, expected) in values {
        let option = ContinuousFixedLookbackOption::new(
            minmax,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(time_to_days(t)),
        )
        .unwrap();
        let engine = AnalyticContinuousFixedLookbackEngine::new(process(s, q, r, v));
        let calculated = engine.calculate(&option).unwrap().value;
        check(
            &format!("{option_type} strike {strike} t {t} v {v}"),
            calculated,
            expected,
            1e-4,
        );
    }
}

/// Haug (2006), p. 146: `(type, minmax, s, q, r, t, v, lambda, t1, value)`,
/// to 1e-4.
#[test]
fn test_analytic_continuous_partial_floating_lookback() {
    #[rustfmt::skip]
    let values = [
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.25, 8.6524),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.5, 9.2128),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.75, 9.5567),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.25, 10.5751),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.5, 11.2601),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.75, 11.6804),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.25, 13.3402),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.5, 14.5121),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.75, 15.314),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.25, 16.3047),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.5, 17.737),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.75, 18.7171),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.25, 17.9831),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.5, 19.6618),
        (Call, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.75, 20.8493),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.25, 21.9793),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.5, 24.0311),
        (Call, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.75, 25.4825),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.25, 2.7189),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.5, 3.4639),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.75, 4.1912),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.25, 3.3231),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.5, 4.2336),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.1, 1.0, 0.75, 5.1226),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.25, 7.9153),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.5, 9.5825),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.75, 11.0362),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.25, 9.6743),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.5, 11.7119),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.2, 1.0, 0.75, 13.4887),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.25, 13.4719),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.5, 16.1495),
        (Put, 90.0, 90.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.75, 18.4071),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.25, 16.4657),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.5, 19.7383),
        (Put, 110.0, 110.0, 0.0, 0.06, 1.0, 0.3, 1.0, 0.75, 22.4976),
    ];
    for (option_type, minmax, s, q, r, t, v, lambda, t1, expected) in values {
        let option = ContinuousPartialFloatingLookbackOption::new(
            minmax,
            lambda,
            time_to_days(t1),
            option_type,
            Exercise::european(time_to_days(t)),
        )
        .unwrap();
        let engine = AnalyticContinuousPartialFloatingLookbackEngine::new(process(s, q, r, v));
        let calculated = engine.calculate(&option).unwrap().value;
        check(
            &format!("{option_type} s {s} v {v} t1 {t1}"),
            calculated,
            expected,
            1e-4,
        );
    }
}

/// Haug (2006), p. 148: `(type, strike, s, q, r, t, v, t1, value)`, to
/// 1e-4.
#[test]
fn test_analytic_continuous_partial_fixed_lookback() {
    #[rustfmt::skip]
    let values = [
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.25, 20.2845),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.5, 19.6239),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.75, 18.6244),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.25, 4.0432),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.5, 3.958),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.75, 3.7015),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.25, 27.5385),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.5, 25.8126),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.75, 23.4957),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.25, 11.4895),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.5, 10.8995),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.75, 9.8244),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.25, 35.4578),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.5, 32.7172),
        (Call, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.75, 29.1473),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.25, 19.725),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.5, 18.4025),
        (Call, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.75, 16.2976),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.25, 0.4973),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.5, 0.4632),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.75, 0.3863),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.25, 12.6978),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.5, 10.9492),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.1, 0.75, 9.1555),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.25, 4.5863),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.5, 4.1925),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.75, 3.5831),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.25, 19.0255),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.5, 16.9433),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.2, 0.75, 14.6505),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.25, 9.9348),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.5, 9.1111),
        (Put, 90.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.75, 7.9267),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.25, 25.2112),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.5, 22.8217),
        (Put, 110.0, 100.0, 0.0, 0.06, 1.0, 0.3, 0.75, 20.0566),
    ];
    for (option_type, strike, s, q, r, t, v, t1, expected) in values {
        let option = ContinuousPartialFixedLookbackOption::new(
            time_to_days(t1),
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(time_to_days(t)),
        )
        .unwrap();
        let engine = AnalyticContinuousPartialFixedLookbackEngine::new(process(s, q, r, v));
        let calculated = engine.calculate(&option).unwrap().value;
        check(
            &format!("{option_type} strike {strike} v {v} t1 {t1}"),
            calculated,
            expected,
            1e-4,
        );
    }
}

/// C++'s Monte Carlo test: spot 100, no dividends, r 6%, vol 10%, one year,
/// strike 90, lookback period to or from 0.25; 2000 steps, antithetic
/// variates, seed 1, to an absolute tolerance of 0.1, against the analytic
/// engines within 0.1.
#[test]
fn test_monte_carlo_lookback() {
    let tolerance = 0.1;
    let process = process(100.0, 0.0, 0.06, 0.1);
    let exercise = Exercise::european(time_to_days(1.0));
    let mc = McLookbackEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(2000),
        McAccuracy::Tolerance {
            tolerance,
            max_samples: None,
        },
    )
    .unwrap()
    .with_antithetic_variate(true)
    .with_seed(1);
    let compare = |label: &str, analytic: Real, monte_carlo: Real| {
        check(
            &format!("{label} analytic vs MC"),
            monte_carlo,
            analytic,
            tolerance,
        );
    };
    for option_type in [Call, Put] {
        let payoff = PlainVanillaPayoff::new(option_type, 90.0);
        let lookback_date = time_to_days(0.25);

        let partial_fixed =
            ContinuousPartialFixedLookbackOption::new(lookback_date, payoff, exercise.clone())
                .unwrap();
        compare(
            &format!("partial fixed {option_type}"),
            AnalyticContinuousPartialFixedLookbackEngine::new(Arc::clone(&process))
                .calculate(&partial_fixed)
                .unwrap()
                .value,
            mc.calculate(&partial_fixed).unwrap().value,
        );

        let min_max = 100.0;
        let fixed = ContinuousFixedLookbackOption::new(min_max, payoff, exercise.clone()).unwrap();
        compare(
            &format!("fixed {option_type}"),
            AnalyticContinuousFixedLookbackEngine::new(Arc::clone(&process))
                .calculate(&fixed)
                .unwrap()
                .value,
            mc.calculate(&fixed).unwrap().value,
        );

        let partial_floating = ContinuousPartialFloatingLookbackOption::new(
            min_max,
            1.0,
            lookback_date,
            option_type,
            exercise.clone(),
        )
        .unwrap();
        compare(
            &format!("partial floating {option_type}"),
            AnalyticContinuousPartialFloatingLookbackEngine::new(Arc::clone(&process))
                .calculate(&partial_floating)
                .unwrap()
                .value,
            mc.calculate(&partial_floating).unwrap().value,
        );

        let floating =
            ContinuousFloatingLookbackOption::new(min_max, option_type, exercise.clone()).unwrap();
        compare(
            &format!("floating {option_type}"),
            AnalyticContinuousFloatingLookbackEngine::new(Arc::clone(&process))
                .calculate(&floating)
                .unwrap()
                .value,
            mc.calculate(&floating).unwrap().value,
        );
    }
}

/// Against QuantLib 1.44 itself: a small C++ program on this file's market
/// (8 Dec 2026, Actual/360) priced each analytic engine on cases with
/// dividends, puts and calls on both sides of the prior extremum, a zero
/// strike, lambda away from one, partial lookback periods ending or
/// starting at expiry (the formulas' special branches), and partial options
/// over 540 days (Haug's all run one year, where `t1 / T` and `t1 T`
/// agree). To 1e-12.
#[test]
#[expect(clippy::too_many_lines, reason = "the C++ reference tables")]
fn analytic_against_cpp() {
    // (type, minmax, s, q, r, days, v, value)
    #[rustfmt::skip]
    let floating = [
        (Call, 100.0, 120.0, 0.06, 0.10, 180, 0.30, 25.353355271810202),
        (Put, 110.0, 100.0, 0.03, 0.08, 270, 0.25, 17.568063065543409),
        (Call, 95.0, 100.0, 0.08, 0.03, 400, 0.4, 25.334188734478708),
        (Put, 120.0, 100.0, 0.05, 0.02, 90, 0.2, 20.895911578455028),
    ];
    for (option_type, minmax, s, q, r, days, v, expected) in floating {
        let option = ContinuousFloatingLookbackOption::new(
            minmax,
            option_type,
            Exercise::european(today() + days),
        )
        .unwrap();
        let calculated = AnalyticContinuousFloatingLookbackEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        check(
            &format!("floating {option_type} {minmax}"),
            calculated,
            expected,
            1e-12,
        );
    }
    // (type, strike, minmax, s, q, r, days, v, value)
    #[rustfmt::skip]
    let fixed = [
        (Call, 95.0, 100.0, 100.0, 0.02, 0.10, 180, 0.2, 18.28837707021928),
        (Call, 105.0, 100.0, 100.0, 0.02, 0.10, 180, 0.2, 9.293984698775164),
        (Call, 100.0, 100.0, 100.0, 0.04, 0.01, 360, 0.3, 24.204705494072734),
        (Put, 95.0, 100.0, 100.0, 0.02, 0.10, 180, 0.2, 4.7525750638141675),
        (Put, 105.0, 100.0, 100.0, 0.02, 0.10, 180, 0.2, 13.435825914162518),
        (Put, 100.0, 100.0, 100.0, 0.04, 0.01, 360, 0.3, 22.741685764230503),
        (Call, 0.0, 100.0, 100.0, 0.02, 0.05, 180, 0.2, 109.87753338493201),
    ];
    for (option_type, strike, minmax, s, q, r, days, v, expected) in fixed {
        let option = ContinuousFixedLookbackOption::new(
            minmax,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(today() + days),
        )
        .unwrap();
        let calculated = AnalyticContinuousFixedLookbackEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        check(
            &format!("fixed {option_type} {strike}"),
            calculated,
            expected,
            1e-12,
        );
    }
    // (type, minmax, lambda, s, q, r, days, end days, v, value)
    #[rustfmt::skip]
    let partial_floating = [
        (Call, 90.0, 1.0, 95.0, 0.02, 0.06, 360, 90, 0.2, 13.55348707695363),
        (Call, 90.0, 1.1, 95.0, 0.02, 0.06, 360, 180, 0.2, 9.110739823144403),
        (Put, 110.0, 1.0, 105.0, 0.01, 0.05, 360, 270, 0.3, 22.860073748018841),
        (Put, 110.0, 0.9, 105.0, 0.01, 0.05, 360, 90, 0.3, 10.445703779278531),
        (Call, 90.0, 1.2, 95.0, 0.02, 0.06, 360, 360, 0.2, 5.3661162010179622),
        (Put, 110.0, 0.95, 105.0, 0.03, 0.01, 300, 300, 0.25, 15.835729372993967),
        (Call, 90.0, 1.1, 95.0, 0.02, 0.06, 540, 200, 0.2, 11.915561450964153),
        (Put, 110.0, 0.9, 105.0, 0.01, 0.05, 540, 400, 0.3, 17.602754251273179),
    ];
    for (option_type, minmax, lambda, s, q, r, days, end, v, expected) in partial_floating {
        let option = ContinuousPartialFloatingLookbackOption::new(
            minmax,
            lambda,
            today() + end,
            option_type,
            Exercise::european(today() + days),
        )
        .unwrap();
        let calculated = AnalyticContinuousPartialFloatingLookbackEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        check(
            &format!("partial floating {option_type} {lambda} {end}"),
            calculated,
            expected,
            1e-12,
        );
    }
    // (type, strike, s, q, r, days, start days, v, value)
    #[rustfmt::skip]
    let partial_fixed = [
        (Call, 90.0, 100.0, 0.02, 0.06, 360, 90, 0.2, 26.064652271956369),
        (Call, 110.0, 100.0, 0.03, 0.01, 360, 270, 0.3, 12.213484840260989),
        (Put, 90.0, 100.0, 0.02, 0.06, 360, 180, 0.2, 4.7257324232235041),
        (Put, 110.0, 100.0, 0.03, 0.01, 360, 90, 0.3, 30.2349281011507),
        (Call, 100.0, 100.0, 0.02, 0.06, 360, 360, 0.2, 9.7285244861706897),
        (Put, 100.0, 100.0, 0.02, 0.06, 360, 360, 0.2, 5.8851105139200204),
        (Call, 90.0, 100.0, 0.02, 0.06, 540, 200, 0.2, 29.138176345883238),
        (Put, 110.0, 100.0, 0.03, 0.01, 540, 400, 0.3, 29.567341864304467),
    ];
    for (option_type, strike, s, q, r, days, start, v, expected) in partial_fixed {
        let option = ContinuousPartialFixedLookbackOption::new(
            today() + start,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(today() + days),
        )
        .unwrap();
        let calculated = AnalyticContinuousPartialFixedLookbackEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        check(
            &format!("partial fixed {option_type} {strike} {start}"),
            calculated,
            expected,
            1e-12,
        );
    }
}

/// Against QuantLib 1.44's `MakeMCLookbackEngine<I, PseudoRandom>`: spot
/// 100, q 2%, r 5%, vol 25%, 360 days, strike 95, prior extremum 100,
/// lookback period to or from day 100, lambda 1; 50 steps, 1000 samples,
/// seed 42, plain and with antithetic variates and a Brownian bridge. The
/// random numbers are the same, so value and error estimate agree to
/// rounding.
#[test]
fn mc_against_cpp() {
    // (option, type, plain value, error, antithetic and bridge value, error)
    #[rustfmt::skip]
    let expected = [
        ("fixed", Call, 24.202103721048111, 0.56342866739257325, 24.450934596295102, 0.25638307193520365),
        ("partial fixed", Call, 22.318354572089191, 0.60916886850347995, 22.43136482969296, 0.24365659975175416),
        ("floating", Call, 17.736823612083239, 0.53263728123189691, 17.525773668147991, 0.24112058119084692),
        ("partial floating", Call, 14.582327744534442, 0.56671720443477414, 14.515057318211085, 0.27056861443583424),
        ("fixed", Put, 10.787892787298002, 0.31298575934179784, 10.706255937993335, 0.13067251254897874),
        ("partial fixed", Put, 10.160457079663104, 0.32194432792330036, 10.114905759149767, 0.13055629822765924),
        ("floating", Put, 16.48771797254399, 0.39148547275140172, 16.762445022801725, 0.1570907493334745),
        ("partial floating", Put, 11.698425858390308, 0.41049446870360567, 12.216478052909375, 0.15387949710686463),
    ];
    let process = process(100.0, 0.02, 0.05, 0.25);
    let exercise = Exercise::european(today() + 360);
    let lookback_date = today() + 100;
    let engine = |enhanced: bool| {
        McLookbackEngine::<PseudoRandom>::new(
            Arc::clone(&process),
            McTimeSteps::Total(50),
            McAccuracy::Samples(1000),
        )
        .unwrap()
        .with_seed(42)
        .with_antithetic_variate(enhanced)
        .with_brownian_bridge(enhanced)
    };
    for (label, option_type, plain, plain_error, enhanced, enhanced_error) in expected {
        let payoff = PlainVanillaPayoff::new(option_type, 95.0);
        let price = |engine: &McLookbackEngine<PseudoRandom>| -> OptionResults {
            match label {
                "fixed" => engine.calculate(
                    &ContinuousFixedLookbackOption::new(100.0, payoff, exercise.clone()).unwrap(),
                ),
                "partial fixed" => engine.calculate(
                    &ContinuousPartialFixedLookbackOption::new(
                        lookback_date,
                        payoff,
                        exercise.clone(),
                    )
                    .unwrap(),
                ),
                "floating" => engine.calculate(
                    &ContinuousFloatingLookbackOption::new(100.0, option_type, exercise.clone())
                        .unwrap(),
                ),
                _ => engine.calculate(
                    &ContinuousPartialFloatingLookbackOption::new(
                        100.0,
                        1.0,
                        lookback_date,
                        option_type,
                        exercise.clone(),
                    )
                    .unwrap(),
                ),
            }
            .unwrap()
        };
        for (enhanced_engine, value, error) in [
            (false, plain, plain_error),
            (true, enhanced, enhanced_error),
        ] {
            let results = price(&engine(enhanced_engine));
            let label = format!("{label} {option_type} enhanced {enhanced_engine}");
            check(&format!("{label} value"), results.value, value, 1e-9);
            check(
                &format!("{label} error"),
                results.error_estimate.unwrap(),
                error,
                1e-9,
            );
        }
    }
}

/// The constructors check what C++ checks when pricing.
#[test]
fn construction_errors() {
    let exercise = Exercise::european(today() + 360);
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let err = |result: rustingale_core::Result<()>| result.unwrap_err().to_string();
    assert!(
        err(ContinuousFloatingLookbackOption::new(-1.0, Call, exercise.clone()).map(drop))
            .contains("nonnegative prior extremum required")
    );
    assert!(
        err(ContinuousFixedLookbackOption::new(-1.0, payoff, exercise.clone()).map(drop))
            .contains("nonnegative prior extremum required")
    );
    assert!(ContinuousFixedLookbackOption::new(0.0, payoff, exercise.clone()).is_ok());
    let partial_floating = |minmax, lambda, end, option_type, exercise| {
        ContinuousPartialFloatingLookbackOption::new(minmax, lambda, end, option_type, exercise)
            .map(drop)
    };
    assert!(
        err(partial_floating(
            -1.0,
            1.0,
            today() + 90,
            Call,
            exercise.clone()
        ))
        .contains("nonnegative prior extremum required")
    );
    assert!(
        err(partial_floating(
            90.0,
            0.99,
            today() + 90,
            Call,
            exercise.clone()
        ))
        .contains("greater than or equal to 1 for calls")
    );
    assert!(
        err(partial_floating(
            90.0,
            1.01,
            today() + 90,
            Put,
            exercise.clone()
        ))
        .contains("smaller than or equal to 1 for puts")
    );
    assert!(partial_floating(90.0, 1.0, today() + 90, Call, exercise.clone()).is_ok());
    assert!(partial_floating(90.0, 1.0, today() + 90, Put, exercise.clone()).is_ok());
    assert!(partial_floating(90.0, 1.0, today() + 360, Put, exercise.clone()).is_ok());
    assert!(
        err(partial_floating(
            90.0,
            1.0,
            today() + 361,
            Call,
            exercise.clone()
        ))
        .contains("earlier than exercise date")
    );
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    assert!(
        err(partial_floating(
            90.0,
            1.0,
            today() + 90,
            Call,
            american.clone()
        ))
        .contains("only european")
    );
    let partial_fixed = |start, exercise| {
        ContinuousPartialFixedLookbackOption::new(start, payoff, exercise).map(drop)
    };
    assert!(partial_fixed(today() + 360, exercise.clone()).is_ok());
    assert!(
        err(partial_fixed(today() + 361, exercise.clone())).contains("earlier than exercise date")
    );
    assert!(err(partial_fixed(today() + 90, american)).contains("only european"));
}

/// Every engine gives the expired results for an option past its exercise
/// date, and the options report that they have expired.
#[test]
fn expired_options() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let exercise = Exercise::european(today() - 1);
    let payoff = PlainVanillaPayoff::new(Call, 95.0);
    let floating = ContinuousFloatingLookbackOption::new(100.0, Call, exercise.clone()).unwrap();
    let fixed = ContinuousFixedLookbackOption::new(100.0, payoff, exercise.clone()).unwrap();
    let partial_floating = ContinuousPartialFloatingLookbackOption::new(
        100.0,
        1.0,
        today() - 2,
        Call,
        exercise.clone(),
    )
    .unwrap();
    let partial_fixed =
        ContinuousPartialFixedLookbackOption::new(today() - 2, payoff, exercise).unwrap();
    for expired in [
        floating.is_expired(today()),
        fixed.is_expired(today()),
        partial_floating.is_expired(today()),
        partial_fixed.is_expired(today()),
    ] {
        assert!(expired.unwrap());
    }
    assert!(!floating.is_expired(today() - 1).unwrap());
    let mc = McLookbackEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(10),
        McAccuracy::Samples(10),
    )
    .unwrap();
    let results = [
        AnalyticContinuousFloatingLookbackEngine::new(Arc::clone(&process)).calculate(&floating),
        AnalyticContinuousFixedLookbackEngine::new(Arc::clone(&process)).calculate(&fixed),
        AnalyticContinuousPartialFloatingLookbackEngine::new(Arc::clone(&process))
            .calculate(&partial_floating),
        AnalyticContinuousPartialFixedLookbackEngine::new(Arc::clone(&process))
            .calculate(&partial_fixed),
        mc.calculate(&floating),
        mc.calculate(&fixed),
        mc.calculate(&partial_floating),
        mc.calculate(&partial_fixed),
    ];
    for results in results {
        let results = results.unwrap();
        assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    }
}

/// The engines' errors: a zero spot, strikes out of range, a tolerance
/// asked of low-discrepancy numbers, and partial lookback periods that miss
/// the simulation grid.
#[test]
#[expect(clippy::too_many_lines, reason = "one check per error")]
fn engine_errors() {
    let exercise = Exercise::european(today() + 360);
    let zero_spot = process(0.0, 0.02, 0.05, 0.25);
    let market = process(100.0, 0.02, 0.05, 0.25);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    let floating = ContinuousFloatingLookbackOption::new(100.0, Call, exercise.clone()).unwrap();
    let fixed = |option_type, strike| {
        ContinuousFixedLookbackOption::new(
            100.0,
            PlainVanillaPayoff::new(option_type, strike),
            exercise.clone(),
        )
        .unwrap()
    };
    let partial_fixed = |option_type, strike, start| {
        ContinuousPartialFixedLookbackOption::new(
            start,
            PlainVanillaPayoff::new(option_type, strike),
            exercise.clone(),
        )
        .unwrap()
    };
    let partial_floating = |end| {
        ContinuousPartialFloatingLookbackOption::new(100.0, 1.0, end, Call, exercise.clone())
            .unwrap()
    };
    assert!(
        err(
            AnalyticContinuousFloatingLookbackEngine::new(Arc::clone(&zero_spot))
                .calculate(&floating)
        )
        .contains("negative or null underlying")
    );
    assert!(
        err(
            AnalyticContinuousPartialFloatingLookbackEngine::new(Arc::clone(&zero_spot))
                .calculate(&partial_floating(today() + 90))
        )
        .contains("negative or null underlying")
    );
    let analytic_fixed = AnalyticContinuousFixedLookbackEngine::new(Arc::clone(&market));
    assert!(err(analytic_fixed.calculate(&fixed(Call, -1.0))).contains("positive or null"));
    assert!(err(analytic_fixed.calculate(&fixed(Put, 0.0))).contains("Strike must be positive"));
    assert!(
        err(
            AnalyticContinuousFixedLookbackEngine::new(Arc::clone(&zero_spot))
                .calculate(&fixed(Call, 95.0))
        )
        .contains("negative or null underlying")
    );
    let analytic_partial_fixed =
        AnalyticContinuousPartialFixedLookbackEngine::new(Arc::clone(&market));
    assert!(
        err(analytic_partial_fixed.calculate(&partial_fixed(Call, -1.0, today() + 90)))
            .contains("positive or null")
    );
    assert!(
        err(analytic_partial_fixed.calculate(&partial_fixed(Put, 0.0, today() + 90)))
            .contains("Strike must be positive")
    );
    assert!(
        AnalyticContinuousPartialFixedLookbackEngine::new(Arc::clone(&market))
            .calculate(&partial_fixed(Call, 0.0, today() + 90))
            .is_ok()
    );

    assert!(
        McLookbackEngine::<LowDiscrepancy>::new(
            Arc::clone(&market),
            McTimeSteps::Total(10),
            McAccuracy::Tolerance {
                tolerance: 0.1,
                max_samples: None,
            },
        )
        .unwrap_err()
        .to_string()
        .contains("does not allow an error estimate")
    );
    let mc = |process: &Arc<GeneralizedBlackScholesProcess>| {
        McLookbackEngine::<PseudoRandom>::new(
            Arc::clone(process),
            McTimeSteps::Total(10),
            McAccuracy::Samples(10),
        )
        .unwrap()
    };
    assert!(err(mc(&zero_spot).calculate(&floating)).contains("negative or null underlying"));
    assert!(err(mc(&market).calculate(&fixed(Call, -1.0))).contains("less than zero"));
    assert!(
        err(mc(&market).calculate(&partial_fixed(Call, -1.0, today() + 90)))
            .contains("less than zero")
    );
    // ten steps of 36 days: day 10 is closest to the first node, day 350
    // to the last
    assert!(
        err(mc(&market).calculate(&partial_floating(today() + 10)))
            .contains("must end at a node after today")
    );
    assert!(
        mc(&market)
            .calculate(&partial_floating(today() + 30))
            .is_ok()
    );
    assert!(
        err(mc(&market).calculate(&partial_fixed(Call, 95.0, today() + 350)))
            .contains("must start at a node before expiry")
    );
    assert!(
        mc(&market)
            .calculate(&partial_fixed(Call, 95.0, today() + 330))
            .is_ok()
    );
}

/// With low-discrepancy numbers the engine gives no error estimate.
#[test]
fn mc_low_discrepancy() {
    let option =
        ContinuousFloatingLookbackOption::new(100.0, Put, Exercise::european(today() + 360))
            .unwrap();
    let results = McLookbackEngine::<LowDiscrepancy>::new(
        process(100.0, 0.02, 0.05, 0.25),
        McTimeSteps::PerYear(50),
        McAccuracy::Samples(1023),
    )
    .unwrap()
    .calculate(&option)
    .unwrap();
    assert!(results.error_estimate.is_none());
    // the C++ pseudo-random value above, within its error estimate's range
    assert!((results.value - 16.49).abs() < 1.0, "{}", results.value);
}

/// An option expiring today: the Monte Carlo engine has no time to simulate
/// and fails, as C++ does; the analytic formulas divide by `σ√T`, where C++
/// returns NaN, and here fail with an error.
#[test]
fn expiring_today() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let exercise = Exercise::european(today());
    let floating = ContinuousFloatingLookbackOption::new(100.0, Call, exercise.clone()).unwrap();
    let fixed =
        ContinuousFixedLookbackOption::new(100.0, PlainVanillaPayoff::new(Call, 95.0), exercise)
            .unwrap();
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    let mc = McLookbackEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(10),
        McAccuracy::Samples(10),
    )
    .unwrap();
    assert!(err(mc.calculate(&floating)).contains("end time"));
    assert!(
        err(
            AnalyticContinuousFloatingLookbackEngine::new(Arc::clone(&process))
                .calculate(&floating)
        )
        .contains("expires today")
    );
    assert!(
        err(AnalyticContinuousFixedLookbackEngine::new(process).calculate(&fixed))
            .contains("expires today")
    );
}
