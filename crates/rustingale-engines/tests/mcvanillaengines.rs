//! The least-squares American engine and the stochastic-volatility Monte
//! Carlo engines, against values printed by a reference program built on
//! QuantLib 1.44 (same seeds, so the same paths).

use std::sync::{Arc, RwLock};

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{CashOrNothingPayoff, PlainVanillaPayoff, Real, SimpleQuote, StrikedPayoff};
use rustingale_engines::mc_simulation::{McAccuracy, McTimeSteps};
use rustingale_engines::{
    AnalyticHestonEngine, McAmericanEngine, McEuropeanGjrGarchEngine, McEuropeanHestonEngine,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_methods::montecarlo::PolynomialType;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{
    BatesProcess, GeneralizedBlackScholesProcess, GjrGarchProcess, HestonProcess, HestonSLVProcess,
};
use rustingale_termstructures::volatility::{BlackConstantVol, LocalConstantVol};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn today() -> Date {
    Date::new(17, Month::May, 1998).unwrap()
}

fn maturity() -> Date {
    Date::new(17, Month::May, 1999).unwrap()
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat(rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, a365()).unwrap())
}

fn black_scholes() -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(36.0).into_arc(),
        flat(0.01),
        flat(0.06),
        Arc::new(BlackConstantVol::new(
            today(),
            Calendar::new(NullCalendar::new()),
            0.2,
            a365(),
        )),
    ))
}

fn american(payoff: impl Into<StrikedPayoff>) -> VanillaOption {
    VanillaOption::new(
        payoff,
        Exercise::american(today(), maturity(), false).unwrap(),
    )
}

fn put() -> PlainVanillaPayoff {
    PlainVanillaPayoff::new(Put, 40.0)
}

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, tolerance {tolerance:e}"
    );
}

/// Checks the value, the error estimate and the exercise probability.
fn check(results: &OptionResults, value: Real, error: Option<Real>, probability: Real, what: &str) {
    close(results.value, value, 1e-8, what);
    match (results.error_estimate, error) {
        (Some(calculated), Some(expected)) => close(calculated, expected, 1e-8, what),
        (None, None) => {}
        _ => panic!("{what}: error estimate {:?}", results.error_estimate),
    }
    let calculated = results.additional_results["exerciseProbability"];
    close(calculated, probability, 1e-12, what);
}

#[test]
fn american_engine_matches_cpp() {
    let process = black_scholes();
    let engine = |steps, accuracy| {
        McAmericanEngine::<PseudoRandom>::new(Arc::clone(&process), steps, accuracy)
            .unwrap()
            .with_seed(42)
    };
    let twenty = McTimeSteps::Total(20);
    let samples = McAccuracy::Samples(4000);
    let option = american(put());

    let plain = engine(twenty, samples);
    check(
        &plain.calculate(&option).unwrap(),
        4.515_088_532_941_816,
        Some(0.049_514_591_952_898_715),
        0.7365,
        "plain",
    );
    check(
        &engine(McTimeSteps::PerYear(20), samples)
            .with_antithetic_variate(true)
            .with_polynomial_order(3)
            .with_basis_system(PolynomialType::Laguerre)
            .calculate(&option)
            .unwrap(),
        4.502_642_017_960_645,
        Some(0.020_967_709_589_390_853),
        0.73075,
        "antithetic",
    );
    check(
        &plain
            .clone()
            .with_control_variate(true)
            .with_calibration_samples(1000)
            .with_calibration_antithetic_variate(true)
            .with_calibration_seed(7)
            .calculate(&option)
            .unwrap(),
        4.484_613_351_983_049,
        Some(0.055_112_025_955_010_586),
        0.74875,
        "control variate",
    );
    let tolerance = McAccuracy::Tolerance {
        tolerance: 0.02,
        max_samples: None,
    };
    check(
        &engine(twenty, tolerance).calculate(&option).unwrap(),
        4.499_996_885_497_77,
        Some(0.019_610_539_377_466_894),
        0.736_149_117_588_736_9,
        "tolerance",
    );
    let dates = vec![
        Date::new(17, Month::August, 1998).unwrap(),
        Date::new(17, Month::November, 1998).unwrap(),
        Date::new(17, Month::February, 1999).unwrap(),
        maturity(),
    ];
    let bermudan = VanillaOption::new(put(), Exercise::bermudan(dates, false).unwrap());
    check(
        &engine(McTimeSteps::Total(8), samples)
            .calculate(&bermudan)
            .unwrap(),
        4.564_428_228_090_976,
        Some(0.052_729_308_811_906_364),
        0.726,
        "Bermudan",
    );
    check(
        &McAmericanEngine::<LowDiscrepancy>::new(
            Arc::clone(&process),
            twenty,
            McAccuracy::Samples(4095),
        )
        .unwrap()
        .with_calibration_generator::<PseudoRandom>()
        .calculate(&option)
        .unwrap(),
        4.542_861_847_294_458,
        None,
        0.746_031_746_031_746,
        "low discrepancy",
    );
}

#[test]
fn american_engine_rejects_what_it_cannot_price() {
    let engine = McAmericanEngine::<PseudoRandom>::new(
        black_scholes(),
        McTimeSteps::Total(5),
        McAccuracy::Samples(100),
    )
    .unwrap()
    .with_seed(42);
    let european = VanillaOption::european(put(), maturity());
    assert!(engine.calculate(&european).is_err());
    let at_expiry = VanillaOption::new(
        put(),
        Exercise::american(today(), maturity(), true).unwrap(),
    );
    assert!(engine.calculate(&at_expiry).is_err());
    assert!(
        engine
            .calculate(&american(PlainVanillaPayoff::new(Call, 0.0)))
            .is_err()
    );
    assert!(
        engine
            .clone()
            .with_basis_system(PolynomialType::Legendre)
            .calculate(&american(put()))
            .is_err()
    );
    let expired = VanillaOption::new(
        put(),
        Exercise::american(today() + -10, today() + -1, false).unwrap(),
    );
    assert!(engine.calculate(&expired).unwrap().value.abs() < 1e-300);
    let tolerance = McAccuracy::Tolerance {
        tolerance: 0.1,
        max_samples: None,
    };
    assert!(
        McAmericanEngine::<LowDiscrepancy>::new(black_scholes(), McTimeSteps::Total(5), tolerance)
            .is_err()
    );
}

#[test]
fn control_variate_takes_the_options_own_payoff() {
    // C++ would take a vanilla payoff on the paths, and be off by the
    // difference of a digital and a vanilla option
    let dates = (1..=4).map(|i| today() + 90 * i).collect();
    let option = VanillaOption::new(
        CashOrNothingPayoff::new(Put, 36.0, 10.0),
        Exercise::bermudan(dates, false).unwrap(),
    );
    let engine = McAmericanEngine::<PseudoRandom>::new(
        black_scholes(),
        McTimeSteps::Total(4),
        McAccuracy::Samples(20_000),
    )
    .unwrap()
    .with_seed(42);
    let plain = engine.calculate(&option).unwrap();
    let controlled = engine
        .with_control_variate(true)
        .calculate(&option)
        .unwrap();
    let error = plain.error_estimate.unwrap() + controlled.error_estimate.unwrap();
    close(controlled.value, plain.value, 2.0 * error, "digital option");
    // by a simulation of the first date in the money, where exercise is best
    close(controlled.value, 6.691, 2.0 * error, "digital option");
}

#[test]
#[expect(clippy::too_many_lines, reason = "one engine after the other")]
fn stochastic_volatility_engines_match_cpp() {
    let quote = || SimpleQuote::new(36.0).into_arc();
    let (v0, kappa, theta, sigma, rho) = (0.04, 1.5, 0.05, 0.4, -0.6);
    let heston = Arc::new(HestonProcess::new(
        flat(0.06),
        flat(0.01),
        quote(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));
    let option = VanillaOption::european(put(), maturity());
    let ten = McTimeSteps::Total(10);
    let samples = McAccuracy::Samples(4000);

    let engine =
        McEuropeanHestonEngine::<PseudoRandom>::new(Arc::clone(&heston), ten, samples).unwrap();
    let results = engine
        .clone()
        .with_seed(42)
        .with_antithetic_variate(true)
        .calculate(&option)
        .unwrap();
    close(results.value, 3.888_147_625_004_276_4, 1e-9, "Heston");
    let error = results.error_estimate.unwrap();
    close(error, 0.040_674_309_763_557_855, 1e-9, "Heston error");
    let model = Arc::new(RwLock::new(HestonModel::new(Arc::clone(&heston)).unwrap()));
    let exact = AnalyticHestonEngine::new(model)
        .calculate(&option)
        .unwrap()
        .value;
    close(results.value, exact, 2.0 * error, "Heston, analytic");

    let results = McEuropeanHestonEngine::<PseudoRandom>::new(
        Arc::clone(&heston),
        ten,
        McAccuracy::Tolerance {
            tolerance: 0.05,
            max_samples: None,
        },
    )
    .unwrap()
    .with_seed(42)
    .calculate(&option)
    .unwrap();
    close(results.value, 3.921_215_618_248_333, 1e-9, "tolerance");

    let results = McEuropeanHestonEngine::<LowDiscrepancy>::new(
        Arc::clone(&heston),
        McTimeSteps::PerYear(10),
        McAccuracy::Samples(4095),
    )
    .unwrap()
    .calculate(&option)
    .unwrap();
    close(results.value, 3.855_200_010_391_884_6, 1e-9, "Sobol");
    assert!(results.error_estimate.is_none());

    let bates = Arc::new(BatesProcess::new(
        flat(0.06),
        flat(0.01),
        quote(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
        0.3,
        -0.05,
        0.1,
    ));
    let results = McEuropeanHestonEngine::<PseudoRandom, _>::new(bates, ten, samples)
        .unwrap()
        .with_seed(42)
        .calculate(&option)
        .unwrap();
    close(results.value, 3.994_320_199_573_26, 1e-9, "Bates");

    let garch = Arc::new(GjrGarchProcess::new(
        flat(0.06),
        flat(0.01),
        quote(),
        v0 / 252.0,
        2e-6,
        0.024,
        0.93,
        0.059,
        0.1,
    ));
    let results = McEuropeanGjrGarchEngine::<PseudoRandom>::new(
        garch,
        McTimeSteps::PerYear(252),
        McAccuracy::Samples(1000),
    )
    .unwrap()
    .with_seed(42)
    .calculate(&option)
    .unwrap();
    close(results.value, 3.933_834_544_266_79, 1e-9, "GJR-GARCH");

    // a leverage of 1 is the Heston model
    let leverage = Arc::new(LocalConstantVol::new(today(), 1.0, a365()));
    let slv = Arc::new(HestonSLVProcess::new(heston, leverage));
    let results = McEuropeanHestonEngine::<PseudoRandom, _>::new(slv, ten, samples)
        .unwrap()
        .with_seed(42)
        .calculate(&option)
        .unwrap();
    let error = results.error_estimate.unwrap();
    close(results.value, exact, 3.0 * error, "Heston SLV");

    assert!(engine.calculate(&american(put())).is_err());
    let digital = VanillaOption::european(CashOrNothingPayoff::new(Put, 36.0, 1.0), maturity());
    assert!(engine.calculate(&digital).is_err());
    let expired = VanillaOption::european(put(), today() + -1);
    assert!(engine.calculate(&expired).unwrap().value.abs() < 1e-300);
}
