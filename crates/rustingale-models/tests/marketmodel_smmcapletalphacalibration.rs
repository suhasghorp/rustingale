//! Port of `test-suite/marketmodel_smmcapletalphacalibration.cpp`: alpha-form caplet
//! calibration of a displaced-lognormal coterminal swap market model.
//!
//! The C++ file includes legacy `ql/legacy/libormarketmodels/` headers but never
//! uses them.

mod common;

use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, Volatility};
use rustingale_math::Matrix;
use rustingale_models::marketmodels::{
    CapletAlphaFormCalibration, CapletCalibrationSettings, CotSwapFromFwdCorrelation,
    CotSwapToFwdAdapter, CtsmmCalibrationInputs, CtsmmCapletCalibration, CurveState,
    EvolutionDescription, ExponentialForwardCorrelation, LmmCurveState, MarketModel,
    PiecewiseConstantAbcdVariance, PiecewiseConstantCorrelation, PiecewiseConstantVariance,
    PseudoRootFacade,
};

const DISPLACEMENT: Spread = 0.0;
const LONG_TERM_CORRELATION: Real = 0.5;
const BETA: Real = 0.2;
const NUMBER_OF_FACTORS: Size = 3;
const ALPHA: Real = 0.0;
const ALPHA_MAX: Real = 1.0;
const ALPHA_MIN: Real = -1.0;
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

#[test]
fn test_function() -> Result<()> {
    check_alpha_calibration(false)
}

/// Not in C++: the same calibration and checks with `maximizeHomogeneity`, which
/// exercises `AlphaFinder::solve_with_max_homogeneity`.
#[test]
fn test_function_with_max_homogeneity() -> Result<()> {
    check_alpha_calibration(true)
}

fn check_alpha_calibration(maximize_homogeneity: bool) -> Result<()> {
    let (rate_times, todays_forwards) = setup();
    let number_of_rates = todays_forwards.len();
    assert_eq!(number_of_rates, MKT_CAPLET_VOLS.len());

    let evolution = EvolutionDescription::new(rate_times.clone())?;
    let fwd_corr = ExponentialForwardCorrelation::new(
        rate_times.clone(),
        LONG_TERM_CORRELATION,
        BETA,
        1.0,
        Vec::new(),
    )?;
    let mut cs = LmmCurveState::new(rate_times.clone())?;
    cs.set_on_forward_rates(&todays_forwards)?;
    let corr: Arc<dyn PiecewiseConstantCorrelation> = Arc::new(CotSwapFromFwdCorrelation::new(
        &fwd_corr,
        &cs,
        DISPLACEMENT,
    )?);

    let swap_variances = (0..number_of_rates)
        .map(|i| {
            let [a, b, c, d] = ABCD;
            PiecewiseConstantAbcdVariance::new(a, b, c, d, i, rate_times.clone())
                .map(|v| Arc::new(v) as Arc<dyn PiecewiseConstantVariance>)
        })
        .collect::<Result<Vec<_>>>()?;

    let inputs = CtsmmCalibrationInputs::new(
        evolution.clone(),
        corr,
        swap_variances.clone(),
        MKT_CAPLET_VOLS.to_vec(),
        &cs,
        DISPLACEMENT,
    )?;
    let step = CapletAlphaFormCalibration::with_default_form(
        &evolution,
        vec![ALPHA; number_of_rates],
        vec![ALPHA_MAX; number_of_rates],
        vec![ALPHA_MIN; number_of_rates],
        maximize_homogeneity,
    );
    let caplet_tolerance = 1e-4; // 1bp
    let settings = CapletCalibrationSettings {
        number_of_factors: NUMBER_OF_FACTORS,
        max_iterations: 10,
        caplet_vol_tolerance: caplet_tolerance,
        inner_max_iterations: 100,
        inner_tolerance: 1e-8,
    };
    let result = CtsmmCapletCalibration::new(inputs, step).calibrate(&settings)?;
    assert!(result.is_success(), "calibration failed");

    let swap_pseudo_roots = &result.swap_pseudo_roots;
    let smm = PseudoRootFacade::new(
        swap_pseudo_roots.clone(),
        rate_times.clone(),
        cs.coterminal_swap_rates().to_vec(),
        vec![DISPLACEMENT; number_of_rates],
    )?;
    let flmm = CotSwapToFwdAdapter::new(&smm)?;
    let caplet_tot_covariance = flmm.total_covariance(number_of_rates - 1);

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

    // caplet fit
    for i in 0..number_of_rates {
        let realized = (caplet_tot_covariance[(i, i)] / rate_times[i]).sqrt();
        let expected = MKT_CAPLET_VOLS[i];
        let error = (realized - expected).abs();
        assert!(
            error <= caplet_tolerance,
            "failed to reproduce caplet vol {i}: expected {expected}, realized {realized}, error {error}"
        );
    }
    Ok(())
}
