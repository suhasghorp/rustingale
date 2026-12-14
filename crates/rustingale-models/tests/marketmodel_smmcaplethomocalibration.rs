//! Port of `test-suite/marketmodel_smmcaplethomocalibration.cpp`: maximum-homogeneity
//! caplet calibration of a displaced-lognormal coterminal swap market model, its
//! periodic variant, and the sphere–cylinder optimiser behind it.
//!
//! The C++ file includes legacy `ql/legacy/libormarketmodels/` headers but never
//! uses them.

mod common;

use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, Volatility};
use rustingale_math::Matrix;
use rustingale_math::optimization::SphereCylinderOptimizer;
use rustingale_models::marketmodels::{
    CapletCalibrationSettings, CapletMaxHomogeneityCalibration, CotSwapFromFwdCorrelation,
    CotSwapToFwdAdapter, CtsmmCalibrationInputs, CtsmmCapletCalibration, CurveState,
    EvolutionDescription, ExponentialForwardCorrelation, FwdPeriodAdapter, FwdToCotSwapAdapter,
    LmmCurveState, MarketModel, PeriodicCalibrationSettings, PiecewiseConstantAbcdVariance,
    PiecewiseConstantCorrelation, PiecewiseConstantVariance, PseudoRootFacade,
    VolatilityInterpolationSpecifierAbcd, caplet_swaption_periodic_calibration,
};
const DISPLACEMENT: Spread = 0.0;
const LONG_TERM_CORRELATION: Real = 0.5;
const BETA: Real = 0.2;
const NUMBER_OF_FACTORS: Size = 3;
const ABCD: [Real; 4] = [0.0, 0.17, 1.0, 0.10];
const MKT_CAPLET_VOLS: [Volatility; 10] = [
    0.1640,
    0.1740,
    0.1840,
    0.1940,
    0.1840,
    0.1740,
    0.1640,
    0.1540,
    0.1440,
    0.1340376439125532,
];

/// Semiannual rate times over 66 months and forwards rising from 3% by 25bp.
fn setup() -> (Vec<Time>, Vec<Rate>) {
    let dates = common::semiannual_dates_months(66);
    let rate_times = common::simple_times(&dates[1..]);
    let n = rate_times.len() - 1;
    let forwards = (0..n).map(|i| 0.03 + 0.0025 * i as Real).collect();
    (rate_times, forwards)
}

const CAPLET0_SWAPTION1_PRIORITY: Real = 1.0;
const CAPLET_TOLERANCE: Real = 1e-4; // 1bp

/// Today's curve state and the coterminal swap correlation built from an
/// exponential forward correlation.
fn curve_and_correlation(
    rate_times: &[Time],
    forwards: &[Rate],
) -> Result<(LmmCurveState, Arc<dyn PiecewiseConstantCorrelation>)> {
    let fwd_corr = ExponentialForwardCorrelation::new(
        rate_times.to_vec(),
        LONG_TERM_CORRELATION,
        BETA,
        1.0,
        Vec::new(),
    )?;
    let mut cs = LmmCurveState::new(rate_times.to_vec())?;
    cs.set_on_forward_rates(forwards)?;
    let corr = Arc::new(CotSwapFromFwdCorrelation::new(
        &fwd_corr,
        &cs,
        DISPLACEMENT,
    )?);
    Ok((cs, corr))
}

fn abcd_variance(reset_index: Size, rate_times: &[Time]) -> Result<PiecewiseConstantAbcdVariance> {
    let [a, b, c, d] = ABCD;
    PiecewiseConstantAbcdVariance::new(a, b, c, d, reset_index, rate_times.to_vec())
}

/// Caplet vols implied by `swap_pseudo_roots` through `CotSwapToFwdAdapter`, plus
/// the adapted forward-rate model.
fn implied_caplet_vols(
    swap_pseudo_roots: &[Matrix],
    rate_times: &[Time],
    cs: &dyn CurveState,
) -> Result<(Vec<Volatility>, CotSwapToFwdAdapter)> {
    let n = rate_times.len() - 1;
    let smm = PseudoRootFacade::new(
        swap_pseudo_roots.to_vec(),
        rate_times.to_vec(),
        cs.coterminal_swap_rates().to_vec(),
        vec![DISPLACEMENT; n],
    )?;
    let flmm = CotSwapToFwdAdapter::new(&smm)?;
    let cov = flmm.total_covariance(n - 1);
    let vols = (0..n)
        .map(|i| (cov[(i, i)] / rate_times[i]).sqrt())
        .collect();
    Ok((vols, flmm))
}

fn check_caplet_fit(caplet_vols: &[Volatility]) {
    for (i, (&realized, expected)) in caplet_vols.iter().zip(MKT_CAPLET_VOLS).enumerate() {
        let error = (realized - expected).abs();
        assert!(
            error <= CAPLET_TOLERANCE,
            "failed to reproduce caplet vol {i}: expected {expected}, realized {realized}, error {error}"
        );
    }
}

#[test]
fn test_function() -> Result<()> {
    let (rate_times, todays_forwards) = setup();
    let number_of_rates = todays_forwards.len();
    let evolution = EvolutionDescription::new(rate_times.clone())?;
    let (cs, corr) = curve_and_correlation(&rate_times, &todays_forwards)?;
    let swap_variances = (0..number_of_rates)
        .map(|i| {
            abcd_variance(i, &rate_times).map(|v| Arc::new(v) as Arc<dyn PiecewiseConstantVariance>)
        })
        .collect::<Result<Vec<_>>>()?;

    let inputs = CtsmmCalibrationInputs::new(
        evolution,
        corr,
        swap_variances.clone(),
        MKT_CAPLET_VOLS.to_vec(),
        &cs,
        DISPLACEMENT,
    )?;
    let step = CapletMaxHomogeneityCalibration::new(CAPLET0_SWAPTION1_PRIORITY)?;
    let settings = CapletCalibrationSettings {
        number_of_factors: NUMBER_OF_FACTORS,
        max_iterations: 10,
        caplet_vol_tolerance: CAPLET_TOLERANCE,
        inner_max_iterations: 100,
        inner_tolerance: 1e-8,
    };
    let result = CtsmmCapletCalibration::new(inputs, step).calibrate(&settings)?;
    assert!(result.is_success(), "calibration failed");

    let swap_pseudo_roots = &result.swap_pseudo_roots;
    let (caplet_vols, flmm) = implied_caplet_vols(swap_pseudo_roots, &rate_times, &cs)?;

    // perfect swaption fit
    let swap_tolerance = 1e-14;
    let mut swap_terminal_covariance = Matrix::zeros(number_of_rates, number_of_rates);
    for i in 0..number_of_rates {
        let expected = swap_variances[i].total_volatility(i)?;
        let root = &swap_pseudo_roots[i];
        swap_terminal_covariance += &(root * &root.transpose());
        let realized = (swap_terminal_covariance[(i, i)] / rate_times[i]).sqrt();
        let error = (realized - expected).abs();
        assert!(
            error <= swap_tolerance,
            "failed to reproduce swaption vol {i}: expected {expected}, realized {realized}, error {error}"
        );
    }
    check_caplet_fit(&caplet_vols);

    // the C++ test ends by adapting the calibrated model to semiannual periods
    FwdPeriodAdapter::new(&flmm, 2, 0, Vec::new())?;
    Ok(())
}

#[test]
fn test_period_function() -> Result<()> {
    let (rate_times, todays_forwards) = setup();
    let number_of_rates = todays_forwards.len();
    let period = 2;
    let offset = number_of_rates % period;
    let number_big_rates = number_of_rates / period;
    let evolution = EvolutionDescription::new(rate_times.clone())?;
    let big_rate_times: Vec<Time> = (0..=number_big_rates)
        .map(|i| rate_times[i * period + offset])
        .collect();
    let (cs, corr) = curve_and_correlation(&rate_times, &todays_forwards)?;
    let swap_variances = (0..number_big_rates)
        .map(|i| abcd_variance(i, &big_rate_times))
        .collect::<Result<Vec<_>>>()?;
    let specifier = VolatilityInterpolationSpecifierAbcd::new(
        period,
        offset,
        swap_variances.clone(),
        rate_times.clone(),
    )?;

    let settings = PeriodicCalibrationSettings {
        number_of_factors: NUMBER_OF_FACTORS,
        max_1d_iterations: 100,
        tolerance_1d: 1e-8,
        max_unperiodic_iterations: 10,
        tolerance_unperiodic: 1e-5,
        max_period_iterations: 30,
        period_tolerance: 1e-5,
    };
    // C++ ignores the failure count
    let result = caplet_swaption_periodic_calibration(
        &evolution,
        &corr,
        &specifier,
        &MKT_CAPLET_VOLS,
        &cs,
        DISPLACEMENT,
        CAPLET0_SWAPTION1_PRIORITY,
        &settings,
    )?;

    let (caplet_vols, flmm) = implied_caplet_vols(&result.swap_pseudo_roots, &rate_times, &cs)?;
    check_caplet_fit(&caplet_vols);

    let adapted_flmm =
        FwdPeriodAdapter::new(&flmm, period, offset, vec![DISPLACEMENT; number_big_rates])?;
    let adapted_smm = FwdToCotSwapAdapter::new(&adapted_flmm)?;

    // swaption fit on the long rates
    let swap_tolerance = 2e-5;
    let swap_terminal_covariance = adapted_smm.total_covariance(adapted_smm.number_of_steps() - 1);
    for (i, variance) in swap_variances.iter().enumerate() {
        let expected = variance.total_volatility(i)?;
        let time = adapted_smm.evolution().rate_times()[i];
        let realized = (swap_terminal_covariance[(i, i)] / time).sqrt();
        let error = (realized - expected).abs();
        assert!(
            error <= swap_tolerance,
            "failed to reproduce swaption vol {i}: expected {expected}, realized {realized}, error {error}"
        );
    }
    Ok(())
}

fn assert_point(found: (Real, Real, Real), expected: (Real, Real, Real), tol: Real, what: &str) {
    let ok = (found.0 - expected.0).abs() <= tol
        && (found.1 - expected.1).abs() <= tol
        && (found.2 - expected.2).abs() <= tol;
    assert!(ok, "{what} failed: found {found:?}, expected {expected:?}");
}

#[test]
fn test_sphere_cylinder() -> Result<()> {
    {
        let z = 1.0 / 3.0_f64.sqrt();
        let optimizer = SphereCylinderOptimizer::new(1.0, 0.5, 1.5, z, z, z, 1.0)?;
        let tol = 1e-12;
        assert_point(
            optimizer.find_closest(100, 1e-8),
            (1.0, 0.0, 0.0),
            tol,
            "findClosest",
        );
        assert_point(
            optimizer.find_by_projection(),
            (1.0, 0.0, 0.0),
            tol,
            "findByProjection",
        );
    }
    {
        let optimizer =
            SphereCylinderOptimizer::new(5.0, 1.0, 1.0, 1.0, 2.0, 20.0_f64.sqrt(), 1.0)?;
        let tol = 1e-4;
        assert_point(
            optimizer.find_closest(100, 1e-8),
            (1.03306, 0.999453, 4.78893),
            tol,
            "findClosest",
        );
        assert_point(
            optimizer.find_by_projection(),
            (1.0, 1.0, 23.0_f64.sqrt()),
            tol,
            "findByProjection",
        );
    }
    Ok(())
}
