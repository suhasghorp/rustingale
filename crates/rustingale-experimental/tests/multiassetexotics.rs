//! Ports of QuantLib `test-suite/everestoption.cpp`,
//! `test-suite/himalayaoption.cpp` and `test-suite/pagodaoption.cpp`, which
//! share their market.

use std::sync::Arc;

use rustingale_core::{Compounding, OptionType, Rate, Real, SimpleQuote, Volatility};
use rustingale_engines::{McAccuracy, McTimeSteps, MultiAssetSimulation};
use rustingale_experimental::{
    EverestOption, HimalayaOption, McEverestEngine, McHimalayaEngine, McPagodaEngine, PagodaOption,
};
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::Matrix;
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Frequency, Month};

const SEED: u32 = 86421;
const RISK_FREE: Rate = 0.05;

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn process(spot: Real, dividend: Rate, vol: Volatility) -> Arc<GeneralizedBlackScholesProcess> {
    let dc = DayCounter::new(Actual360::new());
    let curve = |rate| {
        Arc::new(
            FlatForward::new(
                today(),
                rate,
                dc.clone(),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        )
    };
    Arc::new(GeneralizedBlackScholesProcess::new(
        Arc::new(SimpleQuote::new(spot)),
        curve(dividend),
        curve(RISK_FREE),
        Arc::new(BlackConstantVol::new(
            today(),
            Calendar::new(NullCalendar::new()),
            vol,
            dc.clone(),
        )),
    ))
}

/// The four assets of the C++ cases, at `spots`.
fn simulation(spots: [Real; 4], accuracy: McAccuracy) -> MultiAssetSimulation<PseudoRandom> {
    let dividends = [0.01, 0.05, 0.04, 0.03];
    let vols = [0.30, 0.35, 0.25, 0.20];
    let processes = (0..4)
        .map(|i| process(spots[i], dividends[i], vols[i]))
        .collect();
    let rows = [
        [1.00, 0.50, 0.30, 0.10],
        [0.50, 1.00, 0.20, 0.40],
        [0.30, 0.20, 1.00, 0.60],
        [0.10, 0.40, 0.60, 1.00],
    ];
    let mut correlation = Matrix::zeros(4, 4);
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            correlation[(i, j)] = value;
        }
    }
    MultiAssetSimulation::new(processes, &correlation, accuracy)
        .unwrap()
        .with_seed(SEED.into())
}

fn single_asset(spot: Real, samples: usize) -> MultiAssetSimulation<PseudoRandom> {
    MultiAssetSimulation::new(
        vec![process(spot, 0.01, 0.30)],
        &Matrix::identity(1),
        McAccuracy::Samples(samples),
    )
    .unwrap()
    .with_seed(SEED.into())
}

/// The cached value with 1023 samples, then a run to half its error.
fn check_cached(cached: Real, price: impl Fn(McAccuracy) -> OptionResults) {
    let results = price(McAccuracy::Samples(1023));
    let value = results.value;
    assert!((value - cached).abs() <= 1e-8, "{value} against {cached}");

    let tolerance = (results.error_estimate().unwrap() / 2.0).min(1e-2 * value);
    let accuracy = price(McAccuracy::Tolerance {
        tolerance,
        max_samples: None,
    })
    .error_estimate()
    .unwrap();
    assert!(accuracy <= tolerance, "{accuracy} above {tolerance}");
}

/// The Monte Carlo value is within three standard errors of `exact`.
fn check_exact(results: &OptionResults, exact: Real) {
    let error = results.error_estimate().unwrap();
    assert!(error > 0.0 && error < 0.02 * exact, "error {error}");
    assert!(
        (results.value - exact).abs() <= 3.0 * error,
        "{} +- {error} against {exact}",
        results.value
    );
}

fn black(option_type: OptionType, spot: Real, strike: Real) -> Real {
    let forward = spot * Real::exp(RISK_FREE - 0.01);
    black_formula(option_type, strike, forward, 0.30, (-RISK_FREE).exp(), 0.0).unwrap()
}

#[test]
fn test_everest_cached() {
    let option = EverestOption::new(1.0, 0.0, Exercise::european(today() + 360)).unwrap();
    check_cached(0.757_849_44, |accuracy| {
        McEverestEngine::new(simulation([1.0; 4], accuracy), McTimeSteps::PerYear(1))
            .calculate(&option)
            .unwrap()
            .results
    });
}

#[test]
fn test_himalaya_cached() {
    let fixings = (0..5).map(|i| today() + i * 90).collect();
    let option = HimalayaOption::new(fixings, 101.0).unwrap();
    check_cached(5.936_320_56, |accuracy| {
        McHimalayaEngine::new(simulation([100.0, 110.0, 90.0, 105.0], accuracy))
            .calculate(&option)
            .unwrap()
    });
}

#[test]
fn test_pagoda_cached() {
    let fixings = (1..=4).map(|i| today() + i * 90).collect();
    let option = PagodaOption::new(fixings, 0.20, 0.62).unwrap();
    check_cached(0.012_210_94, |accuracy| {
        McPagodaEngine::new(simulation([0.15, 0.20, 0.35, 0.30], accuracy))
            .calculate(&option)
            .unwrap()
    });
}

#[test]
fn test_everest_on_one_asset_is_its_forward_and_the_guarantee() {
    let option = EverestOption::new(1000.0, 0.03, Exercise::european(today() + 360)).unwrap();
    let results = McEverestEngine::new(single_asset(50.0, 20_000), McTimeSteps::Total(1))
        .calculate(&option)
        .unwrap();
    let growth = Real::exp(RISK_FREE - 0.01) + 0.03;
    let discount = Real::exp(-RISK_FREE);
    check_exact(&results.results, 1000.0 * growth * discount);
    let implied = results.results.value / (1000.0 * discount) - 1.0;
    assert!((results.expected_yield().unwrap() - implied).abs() < 1e-15);
}

#[test]
fn test_himalaya_on_one_asset_is_a_call() {
    let option = HimalayaOption::new(vec![today() + 360], 95.0).unwrap();
    let results = McHimalayaEngine::new(single_asset(100.0, 40_000))
        .calculate(&option)
        .unwrap();
    check_exact(&results, black(OptionType::Call, 100.0, 95.0));
}

#[test]
fn test_himalaya_ignores_fixings_after_the_last_asset() {
    // The second fixing only moves the payment.
    let price = |dates| {
        McHimalayaEngine::new(single_asset(100.0, 40_000))
            .calculate(&HimalayaOption::new(dates, 95.0).unwrap())
            .unwrap()
    };
    let results = price(vec![today() + 360, today() + 720]);
    check_exact(
        &results,
        black(OptionType::Call, 100.0, 95.0) * Real::exp(-RISK_FREE),
    );
}

#[test]
fn test_pagoda_on_one_asset_and_period_is_a_call_spread() {
    // 0.62 min(roof, S_T - S_0)^+
    let option = PagodaOption::new(vec![today() + 360], 20.0, 0.62).unwrap();
    let results = McPagodaEngine::new(single_asset(100.0, 40_000))
        .calculate(&option)
        .unwrap();
    let spread = black(OptionType::Call, 100.0, 100.0) - black(OptionType::Call, 100.0, 120.0);
    check_exact(&results, 0.62 * spread);
}

#[test]
fn test_invalid_and_expired_options() {
    let (past, future) = (today() - 10, today() + 90);
    assert!(EverestOption::new(0.0, 0.0, Exercise::european(future)).is_err());
    assert!(
        EverestOption::new(
            1.0,
            0.0,
            Exercise::american(today(), future, false).unwrap()
        )
        .is_err()
    );
    assert!(HimalayaOption::new(Vec::new(), 100.0).is_err());
    assert!(HimalayaOption::new(vec![future, future], 100.0).is_err());
    assert!(HimalayaOption::new(vec![future], -1.0).is_err());
    assert!(PagodaOption::new(vec![future, past], 0.2, 0.6).is_err());

    let himalaya = McHimalayaEngine::new(single_asset(100.0, 10));
    let pagoda = McPagodaEngine::new(single_asset(100.0, 10));
    let message = |dates: Vec<Date>| {
        himalaya
            .calculate(&HimalayaOption::new(dates, 100.0).unwrap())
            .unwrap_err()
            .to_string()
    };
    assert!(message(vec![past, future]).contains("seasoned"));
    assert!(message(vec![today()]).contains("no fixing after"));

    let expired = HimalayaOption::new(vec![past], 100.0).unwrap();
    assert!(expired.is_expired(today()).unwrap());
    assert_eq!(
        himalaya.calculate(&expired).unwrap(),
        OptionResults::expired()
    );
    let expired = PagodaOption::new(vec![past], 0.2, 0.6).unwrap();
    assert_eq!(
        pagoda.calculate(&expired).unwrap(),
        OptionResults::expired()
    );
    let expired = EverestOption::new(1.0, 0.0, Exercise::european(past)).unwrap();
    let results = McEverestEngine::new(single_asset(1.0, 10), McTimeSteps::Total(1))
        .calculate(&expired)
        .unwrap();
    assert_eq!(results.results, OptionResults::expired());
    assert!(results.expected_yield().is_err());
}
