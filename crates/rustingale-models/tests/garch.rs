//! Integration tests mirroring `test-suite/garch.cpp`.

use rustingale_core::{Real, Result, Volatility};
use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::optimization::{
    EndCriteria, EndCriteriaType, LevenbergMarquardt, OptimizationMethod, Problem,
};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_models::volatility::{Garch11, Garch11Mode, VolatilityCompositor};
use rustingale_time::{Date, Month, TimeSeries};

struct DummyOptimizationMethod;

impl OptimizationMethod for DummyOptimizationMethod {
    fn minimize(
        &mut self,
        p: &mut Problem<'_>,
        _end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let cur = p.current_value().clone();
        let val = p.value(&cur)?;
        p.set_function_value(val);
        Ok(EndCriteriaType::None)
    }
}

struct ExpectedResults {
    alpha: Real,
    beta: Real,
    omega: Real,
    log_likelihood: Real,
}

fn check_results(expected: &ExpectedResults, garch: &Garch11) {
    let tol = 1.0e-6;
    assert!(
        (expected.alpha - garch.alpha()).abs() <= tol,
        "alpha mismatch: calculated={}, expected={}",
        garch.alpha(),
        expected.alpha
    );
    assert!(
        (expected.beta - garch.beta()).abs() <= tol,
        "beta mismatch: calculated={}, expected={}",
        garch.beta(),
        expected.beta
    );
    assert!(
        (expected.omega - garch.omega()).abs() <= tol,
        "omega mismatch: calculated={}, expected={}",
        garch.omega(),
        expected.omega
    );
    assert!(
        (expected.log_likelihood - garch.log_likelihood()).abs() <= tol,
        "log_likelihood mismatch: calculated={}, expected={}",
        garch.log_likelihood(),
        expected.log_likelihood
    );
}

#[test]
fn test_calibration() -> Result<()> {
    let mut d = Date::from_ymd(1962, Month::July, 7)?;
    let mut ts = TimeSeries::<Volatility>::new();
    let garch = Garch11::new(0.2, 0.3, 0.4);
    let mut rng = MersenneTwisterUniformRng::new(48);
    let icn = InverseCumulativeNormal::default();

    let mut r = 0.0;
    let mut v = 0.0;
    for _ in 0..50_000 {
        v = garch.forecast(r, v);
        let u = rng.next_real();
        r = icn.value(u) * v.sqrt();
        ts.insert(d, r);
        d += 1;
    }

    let calibrated = ExpectedResults {
        alpha: 0.207592,
        beta: 0.281979,
        omega: 0.204647,
        log_likelihood: -0.0217413,
    };

    // Default calibration; works fine in most cases
    let cgarch1 = Garch11::from_time_series(&ts, Garch11Mode::BestOfTwo)?;
    check_results(&calibrated, &cgarch1);

    // Type 1 initial guess - no further optimization
    let mut cgarch2 = Garch11::from_time_series(&ts, Garch11Mode::MomentMatchingGuess)?;
    let mut dummy = DummyOptimizationMethod;
    cgarch2.calibrate_with_method(
        &ts,
        &mut dummy,
        &EndCriteria::with_all(3, 2, 0.0, 0.0, 0.0)?,
    )?;
    let expected1 = ExpectedResults {
        alpha: 0.265749,
        beta: 0.156956,
        omega: 0.230964,
        log_likelihood: -0.0227179,
    };
    check_results(&expected1, &cgarch2);

    // Optimization from this initial guess
    cgarch2.calibrate(&ts)?;
    check_results(&calibrated, &cgarch2);

    // Type 2 initial guess - no further optimization
    let mut cgarch3 = Garch11::from_time_series(&ts, Garch11Mode::GammaGuess)?;
    cgarch3.calibrate_with_method(
        &ts,
        &mut dummy,
        &EndCriteria::with_all(3, 2, 0.0, 0.0, 0.0)?,
    )?;
    let expected2 = ExpectedResults {
        alpha: 0.269896,
        beta: 0.211373,
        omega: 0.207534,
        log_likelihood: -0.022798,
    };
    check_results(&expected2, &cgarch3);

    // Optimization from this initial guess
    cgarch3.calibrate(&ts)?;
    check_results(&calibrated, &cgarch3);

    // Double optimization using type 1 and 2 initial guesses
    let mut cgarch4 = Garch11::from_time_series(&ts, Garch11Mode::DoubleOptimization)?;
    cgarch4.calibrate(&ts)?;
    check_results(&calibrated, &cgarch4);

    // Alternative, gradient based optimization - usually gives worse results than simplex
    let mut lm = LevenbergMarquardt::default();
    cgarch4.calibrate_with_method(
        &ts,
        &mut lm,
        &EndCriteria::with_all(100_000, 500, 1e-8, 1e-8, 1e-8)?,
    )?;
    let expected3 = ExpectedResults {
        alpha: 0.265196,
        beta: 0.277364,
        omega: 0.678812,
        log_likelihood: -0.216313,
    };
    check_results(&expected3, &cgarch4);

    // Also ensure calibrate_with_guess works cleanly
    let mut cgarch5 = Garch11::new(0.2, 0.3, 0.4);
    cgarch5.calibrate_with_guess(
        &ts,
        &mut dummy,
        &EndCriteria::with_all(3, 2, 0.0, 0.0, 0.0)?,
        &Array::from_slice(&[0.2, 0.2, 0.3]),
    )?;
    assert!(cgarch5.log_likelihood().is_finite());

    Ok(())
}

#[test]
fn test_calculation() -> Result<()> {
    let expected_calc = [
        0.452769, 0.513323, 0.530141, 0.5350841, 0.536558, 0.536999, 0.537132, 0.537171, 0.537183,
        0.537187,
    ];

    let mut d = Date::from_ymd(1962, Month::July, 7)?;
    let mut ts = TimeSeries::<Volatility>::new();
    let garch = Garch11::new(0.2, 0.3, 0.4);

    let r = 0.1;
    for _ in 0..10 {
        ts.insert(d, r);
        d += 1;
    }

    let tsout = garch.calculate(&ts)?;
    assert_eq!(tsout.len(), expected_calc.len());
    for (date, val) in &tsout {
        let serial = date.serial_number();
        assert!(
            (22835..=22844).contains(&serial),
            "unexpected GARCH serial {serial}"
        );
        let exp = expected_calc[(serial - 22835) as usize];
        assert!(
            (val - exp).abs() <= 1.0e-6,
            "at serial {serial}: calculated={val}, expected={exp}"
        );
    }
    Ok(())
}
