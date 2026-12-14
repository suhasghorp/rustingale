//! The mathematical cases of QuantLib `test-suite/roughhestonmodel.cpp`:
//! fractional differential equations and integrals, and the approximation of
//! the fractional kernel. The others are in
//! `rustingale-engines/tests/roughhestonmodel.rs`.

use num_complex::Complex64;
use rustingale_core::{QL_EPSILON, Real};
use rustingale_math::ode::{
    FractionalAdams, FractionalKernelApproximation, RiemannLiouvilleWeights,
    riemann_liouville_integral,
};

fn gamma(x: Real) -> Real {
    rustingale_math::GammaFunction.value(x)
}

#[test]
fn test_fractional_adams_scheme() {
    // D^a y = Gamma(5)/Gamma(5-a) t^(4-a) + t^4 - y, y(0) = 0 has the
    // solution t^4
    let alpha = 0.6;
    let g = gamma(5.0) / gamma(5.0 - alpha);
    let max_error = |steps: usize| {
        let y = FractionalAdams::<Real>::new(alpha)
            .unwrap()
            .solve(
                |t: Real, x| g * t.powf(4.0 - alpha) + t.powi(4) - x,
                0.0,
                1.0,
                steps,
            )
            .unwrap();
        assert_eq!(y.len(), steps + 1);
        y.iter()
            .enumerate()
            .map(|(i, y)| (y - (i as Real / steps as Real).powi(4)).abs())
            .fold(0.0, Real::max)
    };
    let (coarse, fine) = (max_error(100), max_error(200));
    assert!(fine <= 3.0e-4, "{fine}");
    // convergence of order 1 + alpha
    assert!(coarse / fine >= 2.2, "{coarse} and {fine}");

    // D^a y = -y, y(0) = 1: the Mittag-Leffler function E_a(-t^a)
    let expected: Real = (0..100)
        .map(|k| (-1.0_f64).powi(k) / gamma(alpha * Real::from(k) + 1.0))
        .sum();
    let y = FractionalAdams::<Real>::new(alpha)
        .unwrap()
        .solve(|_, x| -x, 1.0, 1.0, 400)
        .unwrap();
    assert!((y[400] - expected).abs() <= 1.0e-4);

    // the same with an imaginary rate
    let rate = Complex64::new(0.0, 1.5);
    let expected: Complex64 = (0..100)
        .map(|k| rate.powi(k) / gamma(alpha * Real::from(k) + 1.0))
        .sum();
    let y = FractionalAdams::<Complex64>::new(alpha)
        .unwrap()
        .solve(|_, x| rate * x, Complex64::new(1.0, 0.0), 1.0, 400)
        .unwrap();
    assert!((y[400] - expected).norm() <= 1.0e-4);

    for alpha in [0.0, 1.1] {
        assert!(FractionalAdams::<Real>::new(alpha).is_err());
    }
}

#[test]
fn test_riemann_liouville_integral() {
    // I^a t^p = Gamma(p+1)/Gamma(p+1+a) t^(p+a)
    let steps = 500;
    let dt = 2.0 / 500.0;
    for p in [1.0, 2.0, 3.0] {
        let y: Vec<Real> = (0..=steps).map(|i| (Real::from(i) * dt).powf(p)).collect();
        let complex: Vec<_> = y.iter().map(|&y| Complex64::new(y, y)).collect();
        for a in [0.0, 0.25, 0.6, 1.0] {
            let expected = gamma(p + 1.0) / gamma(p + 1.0 + a) * 2.0_f64.powf(p + a);
            let tolerance = if p < 1.5 { 1.0e-12 } else { 5.0e-5 };
            let calculated = riemann_liouville_integral(&y, a, dt).unwrap();
            assert!(
                (calculated - expected).abs() <= tolerance,
                "power {p}, order {a}: {calculated} against {expected}"
            );
            let calculated = riemann_liouville_integral(&complex, a, dt).unwrap();
            assert!((calculated - Complex64::new(expected, expected)).norm() <= tolerance);
        }
    }
}

#[test]
fn test_riemann_liouville_weight_reuse() {
    for steps in [1_usize, 2, 256] {
        let y: Vec<Complex64> = (0..=steps)
            .map(|i| {
                let x = i as Real / steps as Real;
                Complex64::new((-0.7 * x).exp() * (1.0 + x * x), (37.0 * x).sin())
            })
            .collect();
        let real: Vec<Real> = y.iter().map(|y| y.re).collect();
        for alpha in [0.0, 0.25, 1.0] {
            let reused = RiemannLiouvilleWeights::new(alpha, steps).unwrap();
            for dt in [1.0e-3, 0.5] {
                assert_eq!(
                    reused.integrate(&real, dt).unwrap(),
                    riemann_liouville_integral(&real, alpha, dt).unwrap()
                );
                assert_eq!(
                    reused.integrate(&y, dt).unwrap(),
                    riemann_liouville_integral(&y, alpha, dt).unwrap()
                );
            }
        }
    }

    // order 1 is the trapezoidal rule
    let dt = 0.01;
    let y: Vec<Real> = (0..=64).map(|i| 1.0 + Real::from(i).sin()).collect();
    let trapezoid = dt * (y.iter().sum::<Real>() - Real::midpoint(y[0], y[64]));
    let weights = RiemannLiouvilleWeights::new(1.0, 64).unwrap();
    assert!((weights.integrate(&y, dt).unwrap() / trapezoid - 1.0).abs() < 1.0e-12);

    assert!(RiemannLiouvilleWeights::new(0.6, 0).is_err());
    assert!(RiemannLiouvilleWeights::new(-1.0e-8, 64).is_err());
    let mismatched = RiemannLiouvilleWeights::new(0.6, 63).unwrap();
    assert!(mismatched.integrate(&y, dt).is_err());
    assert!(weights.integrate(&y, 0.0).is_err());
}

/// Relative L1 error of the kernel on `(0, 1]`, the nodes gathered at the
/// singularity.
fn kernel_error(kernel: &FractionalKernelApproximation, alpha: Real) -> Real {
    let q = 4000;
    let error: Real = (0..q)
        .map(|j| {
            let u = (Real::from(j) + 0.5) / Real::from(q);
            let t = u.powi(6);
            let weight = 6.0 * u.powi(5) / Real::from(q);
            weight * (kernel.value(t) - t.powf(alpha - 1.0) / gamma(alpha)).abs()
        })
        .sum();
    error * gamma(1.0 + alpha)
}

#[test]
fn test_fractional_kernel_approximation() {
    for hurst in [0.05, 0.1, 0.3] {
        let alpha = hurst + 0.5;
        let mut previous = Real::MAX;
        for n in [10, 20, 40, 80] {
            let kernel = FractionalKernelApproximation::new(alpha, n, 1.0).unwrap();
            assert_eq!(kernel.len(), n);
            assert!(kernel.weights().iter().all(|&c| c >= 0.0));
            let rates: Vec<Real> = kernel.rates().iter().copied().collect();
            assert!(rates[0] >= 0.0 && rates.is_sorted_by(|a, b| a < b));

            let error = kernel_error(&kernel, alpha);
            assert!(
                error <= previous / 1.7,
                "H {hurst}, {n} factors: {error} after {previous}"
            );
            previous = error;
        }
    }

    // at alpha = 1 the only node left is (1, 0)
    let classical = FractionalKernelApproximation::new(1.0, 20, 1.0).unwrap();
    let tolerance = 10.0 * QL_EPSILON;
    assert!((classical.weights()[0] - 1.0).abs() <= tolerance);
    assert_eq!(classical.rates()[0], 0.0);
    assert!(
        classical
            .weights()
            .iter()
            .skip(1)
            .all(|c| c.abs() <= tolerance)
    );
    for t in [0.1, 0.5, 1.0] {
        assert!((classical.value(t) - 1.0).abs() <= tolerance);
    }
}
