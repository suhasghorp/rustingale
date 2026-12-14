//! Port of `test-suite/brownianbridge.cpp` (QuantLib v1.44).

use rustingale_core::Real;
use rustingale_math::brownian_bridge::BrownianBridge;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{InverseCumulativeRsg, SobolRsg};
use rustingale_math::statistics::SequenceStatistics;
use rustingale_time::TimeGrid;

fn max_diff(a: &[Real], b: &[Real]) -> Real {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0, Real::max)
}

fn max_rel_diff(a: &[Real], b: &[Real]) -> Real {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x - y) / y).abs())
        .fold(0.0, Real::max)
}

#[test]
fn test_variates() {
    let times = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0];
    let n = times.len();

    let samples = 262_143;
    let seed = 42;
    let sobol = SobolRsg::with_seed(n, seed).unwrap();
    let mut generator = InverseCumulativeRsg::<SobolRsg, InverseCumulativeNormal>::new(sobol);

    let bridge = BrownianBridge::from_times(&times).unwrap();

    let mut stats1 = SequenceStatistics::new(n);
    let mut stats2 = SequenceStatistics::new(n);

    let mut temp = vec![0.0; n];
    for _ in 0..samples {
        let sample = &generator.next_sequence().value;

        bridge.transform(sample, &mut temp).unwrap();
        stats1.add(&temp).unwrap();

        temp[0] *= times[0].sqrt();
        for j in 1..n {
            temp[j] = temp[j - 1] + temp[j] * (times[j] - times[j - 1]).sqrt();
        }
        stats2.add(&temp).unwrap();
    }

    // normalized single variates
    let expected_mean = vec![0.0; n];
    let mut expected_covariance = Matrix::zeros(n, n);
    for i in 0..n {
        expected_covariance[(i, i)] = 1.0;
    }

    let mean_tolerance = 1.0e-16;
    let cov_tolerance = 2.5e-4;

    let mean = stats1.mean().unwrap();
    let covariance = stats1.covariance().unwrap();

    let max_mean_error = max_diff(&mean, &expected_mean);
    let max_cov_error = max_diff(
        covariance.as_dmatrix().as_slice(),
        expected_covariance.as_dmatrix().as_slice(),
    );

    assert!(
        max_mean_error <= mean_tolerance,
        "failed to reproduce expected mean values: max error = {max_mean_error}"
    );
    assert!(
        max_cov_error <= cov_tolerance,
        "failed to reproduce expected covariance: max error = {max_cov_error}"
    );

    // denormalized sums along the path
    let mut expected_covariance = Matrix::zeros(n, n);
    for (i, &ti) in times.iter().enumerate() {
        for j in i..n {
            expected_covariance[(i, j)] = ti;
            expected_covariance[(j, i)] = ti;
        }
    }

    let cov_tolerance = 6.0e-4;

    let mean = stats2.mean().unwrap();
    let covariance = stats2.covariance().unwrap();

    let max_mean_error = max_diff(&mean, &expected_mean);
    let max_cov_error = max_diff(
        covariance.as_dmatrix().as_slice(),
        expected_covariance.as_dmatrix().as_slice(),
    );

    assert!(
        max_mean_error <= mean_tolerance,
        "failed to reproduce expected mean values: max error = {max_mean_error}"
    );
    assert!(
        max_cov_error <= cov_tolerance,
        "failed to reproduce expected covariance: max error = {max_cov_error}"
    );
}

#[test]
fn test_path_generation() {
    let times = [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0, 7.0, 9.0, 10.0,
    ];
    let grid = TimeGrid::from_mandatory_times(times).unwrap();
    let n = times.len();
    assert_eq!(grid.len() - 1, n);

    let samples = 131_071;
    let seed = 42;

    let mut gsg1 = InverseCumulativeRsg::<SobolRsg, InverseCumulativeNormal>::new(
        SobolRsg::with_seed(n, seed).unwrap(),
    );
    let mut gsg2 = InverseCumulativeRsg::<SobolRsg, InverseCumulativeNormal>::new(
        SobolRsg::with_seed(n, seed).unwrap(),
    );
    let bb = BrownianBridge::from_grid_times(grid.times()).unwrap();

    // Constant-parameter Black-Scholes-Merton process: x0 = 100, r = 0.06, q = 0.03, sigma = 0.20
    let x0 = 100.0_f64;
    let r = 0.06_f64;
    let q = 0.03_f64;
    let sigma = 0.20_f64;

    let evolve_bsm_path = |increments: &[Real], out_path: &mut [Real]| {
        let mut s = x0;
        for (i, &dw) in increments.iter().enumerate() {
            let dt = grid.dt(i);
            let var = sigma * sigma * dt;
            let drift = (r - q) * dt - 0.5 * var;
            s *= (var.sqrt() * dw + drift).exp();
            out_path[i] = s;
        }
    };

    let mut stats1 = SequenceStatistics::new(n);
    let mut stats2 = SequenceStatistics::new(n);

    let mut path1 = vec![0.0; n];
    let mut path2 = vec![0.0; n];
    let mut bridged = vec![0.0; n];

    for _ in 0..samples {
        let seq1 = &gsg1.next_sequence().value;
        evolve_bsm_path(seq1, &mut path1);
        stats1.add(&path1).unwrap();

        let seq2 = &gsg2.next_sequence().value;
        bb.transform(seq2, &mut bridged).unwrap();
        evolve_bsm_path(&bridged, &mut path2);
        stats2.add(&path2).unwrap();
    }

    let expected_mean = stats1.mean().unwrap();
    let expected_covariance = stats1.covariance().unwrap();

    let mean = stats2.mean().unwrap();
    let covariance = stats2.covariance().unwrap();

    let mean_tolerance = 3.0e-5;
    let cov_tolerance = 3.0e-3;

    let max_mean_error = max_rel_diff(&mean, &expected_mean);
    let max_cov_error = max_rel_diff(
        covariance.as_dmatrix().as_slice(),
        expected_covariance.as_dmatrix().as_slice(),
    );

    assert!(
        max_mean_error <= mean_tolerance,
        "failed to reproduce expected mean values: max rel error = {max_mean_error}"
    );
    assert!(
        max_cov_error <= cov_tolerance,
        "failed to reproduce expected covariance: max rel error = {max_cov_error}"
    );
}
