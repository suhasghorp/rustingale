//! Integration tests for `G2Process` and `G2ForwardProcess`.
//!
//! Ported from `reference/QuantLib/test-suite/g2process.cpp`.
//!
//! Note: `test_g2_process_phi_matches_g2_model` checks `G2Process::phi(t)` against the
//! closed-form `G2::FittingParameter` formula directly because Phase 6 short-rate
//! models (`G2`) are not yet present in `rustingale-models`.

use rustingale_core::{Rate, Real, Size, Time};
use rustingale_math::Array;
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::processes::{G2ForwardProcess, G2Process};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, TimeGrid};
use std::sync::Arc;

fn ref_date() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn reference_phi(
    h: &dyn YieldTermStructure,
    t: Time,
    a: Real,
    sigma: Real,
    b: Real,
    eta: Real,
    rho: Real,
) -> Real {
    let forward = h
        .forward_rate_time(
            t,
            t,
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::NoFrequency,
            true,
        )
        .unwrap()
        .rate();
    let temp1 = sigma * (1.0 - (-a * t).exp()) / a;
    let temp2 = eta * (1.0 - (-b * t).exp()) / b;
    0.5 * temp1 * temp1 + 0.5 * temp2 * temp2 + rho * temp1 * temp2 + forward
}

fn make_flat_curve(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::continuous(ref_date(), rate, DayCounter::new(Actual365Fixed::new())).unwrap(),
    )
}

#[test]
fn test_g2_process_drift_includes_term_structure() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.5;

    let param_only = G2Process::new(a, sigma, b, eta, rho, None).unwrap();
    let with_curve = G2Process::new(a, sigma, b, eta, rho, Some(make_flat_curve(0.04))).unwrap();

    let t = 1.5;
    let z = Array::from_vec(vec![0.002, -0.003]);

    let d1 = param_only.drift(t, &z).unwrap();
    let d2 = with_curve.drift(t, &z).unwrap();

    let tol = 1e-12;
    assert!(
        (d1[1] - d2[1]).abs() <= tol,
        "y-drift should not depend on term structure: {} vs {}",
        d1[1],
        d2[1]
    );

    let h = 1.0e-4;
    let phi_t = with_curve.phi(t).unwrap();
    let phi_th = with_curve.phi(t + h).unwrap();
    let expected_delta = a * phi_t + (phi_th - phi_t) / h;
    let actual_delta = d2[0] - d1[0];
    assert!(
        (actual_delta - expected_delta).abs() <= 1e-10,
        "x-drift shift mismatch: expected {expected_delta}, got {actual_delta}"
    );

    let diff1 = param_only.diffusion(t, &z).unwrap();
    let diff2 = with_curve.diffusion(t, &z).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (diff1[(i, j)] - diff2[(i, j)]).abs() <= 1e-14,
                "G2Process diffusion changed at ({i},{j}): {} vs {}",
                diff1[(i, j)],
                diff2[(i, j)]
            );
        }
    }
}

#[test]
fn test_g2_process_phi_and_short_rate() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.5;
    let curve = make_flat_curve(0.03);

    let process = G2Process::new(a, sigma, b, eta, rho, Some(Arc::clone(&curve))).unwrap();

    let tol = 1e-12;
    for t in [0.25, 1.0, 5.0, 10.0] {
        let expected_phi = reference_phi(&*curve, t, a, sigma, b, eta, rho);
        let actual_phi = process.phi(t).unwrap();
        assert!(
            (actual_phi - expected_phi).abs() <= tol,
            "G2Process::phi mismatch at t={t}: expected {expected_phi}, got {actual_phi}"
        );
    }

    for z1 in [-0.01, 0.0, 0.005] {
        for z2 in [-0.002, 0.0, 0.004] {
            let expected = z1 + z2;
            let actual = process.short_rate(1.0, z1, z2);
            assert!(
                (actual - expected).abs() <= tol,
                "short_rate mismatch: expected {expected}, got {actual}"
            );
        }
    }

    let iv = process.initial_values();
    let expected_r0 = reference_phi(&*curve, 0.0, a, sigma, b, eta, rho);
    assert!(
        ((iv[0] + iv[1]) - expected_r0).abs() <= 1e-12,
        "initialValues do not sum to phi(0): {} vs {expected_r0}",
        iv[0] + iv[1]
    );
    assert!(
        (process.x0() - expected_r0).abs() <= 1e-12,
        "x0() mismatch: {} vs {expected_r0}",
        process.x0()
    );
    assert!(process.y0().abs() <= 1e-14);
}

#[test]
fn test_g2_process_phi_matches_g2_model() {
    // Closed-form G2::FittingParameter check (Phase 6 G2 model not yet in rustingale-models).
    let a = 0.12;
    let sigma = 0.011;
    let b = 0.17;
    let eta = 0.009;
    let rho = -0.3;
    let curve = make_flat_curve(0.025);

    let process = G2Process::new(a, sigma, b, eta, rho, Some(Arc::clone(&curve))).unwrap();
    let tol = 1e-12;
    for t in [0.1, 0.5, 2.0, 7.5, 20.0] {
        let from_model = reference_phi(&*curve, t, a, sigma, b, eta, rho);
        let from_process = process.phi(t).unwrap();
        assert!(
            (from_process - from_model).abs() <= tol,
            "phi mismatch at t={t}: process={from_process}, model={from_model}"
        );
    }
}

#[test]
fn test_g2_process_expectation_consistent_with_curve() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.4;
    let curve = make_flat_curve(0.035);

    let process = G2Process::new(a, sigma, b, eta, rho, Some(curve)).unwrap();
    let iv = process.initial_values();

    let tol = 1e-12;
    for t in [0.1, 0.5, 2.0, 5.0, 10.0] {
        let exp_t = process.expectation(0.0, &iv, t).unwrap();
        let expected_r = process.phi(t).unwrap();
        let actual_r = exp_t[0] + exp_t[1];
        assert!(
            (actual_r - expected_r).abs() <= tol,
            "E[r(t)] mismatch at t={t}: expected {expected_r}, got {actual_r}"
        );
    }
}

#[test]
fn test_g2_process_phi_requires_term_structure() {
    let process = G2Process::new(0.1, 0.01, 0.2, 0.013, -0.5, None).unwrap();
    assert!(process.term_structure().is_none());
    assert!(process.phi(1.0).is_err());

    assert!((process.short_rate(1.0, 0.01, 0.02) - 0.03).abs() <= 1e-14);

    let iv = process.initial_values();
    assert!(iv[0].abs() <= 1e-14 && iv[1].abs() <= 1e-14);
}

#[test]
fn test_g2_process_responds_to_term_structure_snapshot_update() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.5;

    let process_before =
        G2Process::new(a, sigma, b, eta, rho, Some(make_flat_curve(0.02))).unwrap();
    let process_after = G2Process::new(a, sigma, b, eta, rho, Some(make_flat_curve(0.05))).unwrap();

    let t = 2.0;
    let phi_before = process_before.phi(t).unwrap();
    let phi_after = process_after.phi(t).unwrap();
    let expected_delta = 0.03;
    assert!(
        ((phi_after - phi_before) - expected_delta).abs() <= 1e-10,
        "delta={} (expected {expected_delta})",
        phi_after - phi_before
    );
}

#[test]
fn test_g2_process_path_generator_matches_curve() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.3;
    let curve = make_flat_curve(0.03);

    let process = Arc::new(G2Process::new(a, sigma, b, eta, rho, Some(curve)).unwrap());

    let horizon = 5.0;
    let steps: Size = 50;
    let grid = TimeGrid::new(horizon, steps).unwrap();

    let rsg = PseudoRandom::make_sequence_generator(process.factors() * steps, 42).unwrap();
    let mut generator = MultiPathGenerator::new(
        Arc::clone(&process) as Arc<dyn StochasticProcess>,
        &grid,
        rsg,
        false,
    )
    .unwrap();

    let n_paths = 20_000_usize;
    let mut sum_r = vec![0.0; steps + 1];
    for _ in 0..n_paths {
        let mp = &generator.next_path().unwrap().value;
        for (i, sum_i) in sum_r.iter_mut().enumerate() {
            *sum_i += mp[0][i] + mp[1][i];
        }
    }

    for (i, &sum_i) in sum_r.iter().enumerate() {
        let mean_r = sum_i / (n_paths as Real);
        let expected = process.phi(grid[i]).unwrap();
        assert!(
            (mean_r - expected).abs() <= 5e-4,
            "MC mean of r at t={} is {mean_r}, expected {expected} (diff {})",
            grid[i],
            mean_r - expected
        );
    }
}

#[test]
fn test_g2_forward_process_phi_and_short_rate() {
    let a = 0.1;
    let sigma = 0.01;
    let b = 0.2;
    let eta = 0.013;
    let rho = -0.5;
    let curve = make_flat_curve(0.035);

    let fwd = G2ForwardProcess::new(a, sigma, b, eta, rho, Some(Arc::clone(&curve))).unwrap();

    let tol = 1e-12;
    for t in [0.25, 1.0, 5.0] {
        let expected = reference_phi(&*curve, t, a, sigma, b, eta, rho);
        let actual = fwd.phi(t).unwrap();
        assert!(
            (actual - expected).abs() <= tol,
            "G2ForwardProcess::phi mismatch at t={t}: expected {expected}, got {actual}"
        );
        let sr = fwd.short_rate(t, 0.002, -0.001);
        assert!((sr - 0.001).abs() <= tol);
    }

    let param_only = G2ForwardProcess::new(a, sigma, b, eta, rho, None).unwrap();
    assert!(param_only.term_structure().is_none());
    assert!(param_only.phi(1.0).is_err());
    assert!((param_only.short_rate(1.0, 0.01, 0.01) - 0.02).abs() <= 1e-14);
}
