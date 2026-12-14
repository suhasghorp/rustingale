//! Port of `reference/QuantLib/test-suite/ode.cpp`.

use num_complex::Complex64;
use rustingale_core::{QL_EPSILON, Real};
use rustingale_math::matrix_utilities::expm;
use rustingale_math::ode::AdaptiveRungeKutta;
use rustingale_math::{Array, Matrix, dot_product, transpose};

fn frobenius_norm(m: &Matrix) -> Real {
    let prod = m * transpose(m);
    dot_product(&prod.diagonal(), &Array::from_elem(m.rows(), 1.0)).sqrt()
}

#[test]
fn test_adaptive_runge_kutta() {
    let rk_real = AdaptiveRungeKutta::<Real>::new(1e-12, 1e-4, 0.0);
    let rk_complex = AdaptiveRungeKutta::<Complex64>::new(1e-12, 1e-4, 0.0);
    let (tol1, tol2, tol3, tol4) = (5e-10, 2e-12, 2e-12, 2e-12);

    // f' = f, f(0) = 1
    let ode1 = |_x: Real, y: Real| y;
    let y10: Real = 1.0;

    // f' = i*f, f(0) = i
    let ode2 = |_x: Real, y: Complex64| Complex64::new(0.0, 1.0) * y;
    let y20 = Complex64::new(0.0, 1.0);

    // f'' = -f, f(0) = 0, f'(0) = 1
    let ode3 = |_x: Real, y: &[Real]| vec![y[1], -y[0]];
    let y30 = vec![0.0, 1.0];

    // f'' = -f, f(0) = 1, f'(0) = i
    let ode4 = |_x: Real, y: &[Complex64]| vec![y[1], -y[0]];
    let y40 = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)];

    let mut x: Real = 0.0;
    let mut y1 = y10;
    let mut y2 = y20;
    let mut y3 = y30.clone();
    let mut y4 = y40.clone();

    while x < 5.0 {
        let exact1 = x.exp();
        let exact2 = Complex64::new(0.0, x).exp() * Complex64::new(0.0, 1.0);
        let exact3 = x.sin();
        let exact4 = Complex64::new(0.0, x).exp();

        assert!(
            (exact1 - y1).abs() <= tol1,
            "Error in ode #1 at x={x}: exact={exact1}, numerical={y1}, diff={}",
            (exact1 - y1).abs()
        );
        assert!(
            (exact2 - y2).norm() <= tol2,
            "Error in ode #2 at x={x}: exact={exact2}, numerical={y2}, diff={}",
            (exact2 - y2).norm()
        );
        assert!(
            (exact3 - y3[0]).abs() <= tol3,
            "Error in ode #3 at x={x}: exact={exact3}, numerical={}, diff={}",
            y3[0],
            (exact3 - y3[0]).abs()
        );
        assert!(
            (exact4 - y4[0]).norm() <= tol4,
            "Error in ode #4 at x={x}: exact={exact4}, numerical={}, diff={}",
            y4[0],
            (exact4 - y4[0]).norm()
        );

        x += 0.01;
        y1 = rk_real.integrate_1d(ode1, y10, 0.0, x).unwrap();
        y2 = rk_complex.integrate_1d(ode2, y20, 0.0, x).unwrap();
        y3 = rk_real.integrate(ode3, &y30, 0.0, x).unwrap();
        y4 = rk_complex.integrate(ode4, &y40, 0.0, x).unwrap();
    }
}

#[test]
fn test_matrix_exponential() {
    #[rustfmt::skip]
    let m = Matrix::from_row_slice(3, 3, &[
         5.0, -6.0, -6.0,
        -1.0,  4.0,  2.0,
         3.0, -6.0, -4.0,
    ]);

    let tol = 1e-12;
    let mut t = 0.01;
    while t < 11.0 {
        let calculated = expm(&m, t, Some(tol)).unwrap();

        let et = t.exp();
        let e2t = (2.0 * t).exp();
        #[rustfmt::skip]
        let expected = Matrix::from_row_slice(3, 3, &[
            -3.0 * et + 4.0 * e2t,  6.0 * et - 6.0 * e2t,  6.0 * et - 6.0 * e2t,
                   et -       e2t, -2.0 * et + 3.0 * e2t, -2.0 * et + 2.0 * e2t,
            -3.0 * et + 3.0 * e2t,  6.0 * et - 6.0 * e2t,  6.0 * et - 5.0 * e2t,
        ]);

        let diff = &calculated - &expected;
        let rel_diff_norm = frobenius_norm(&diff) / frobenius_norm(&expected);
        assert!(
            rel_diff_norm.abs() <= 100.0 * tol,
            "Failed to reproduce expected matrix exponential at t={t}: rel_diff_norm={rel_diff_norm}, tol={}",
            100.0 * tol
        );

        let neg_m = &m * -1.0;
        let negative_time = expm(&neg_m, -t, Some(tol)).unwrap();
        let diff_neg = &negative_time - &expected;
        let rel_diff_norm_neg = frobenius_norm(&diff_neg) / frobenius_norm(&expected);
        assert!(
            rel_diff_norm_neg.abs() <= 100.0 * tol,
            "Failed to reproduce negative-time matrix exponential at t={t}: rel_diff_norm={rel_diff_norm_neg}, tol={}",
            100.0 * tol
        );

        t += t;
    }
}

#[test]
fn test_matrix_exponential_of_zero() {
    let m = Matrix::zeros(3, 3);
    let tol = 100.0 * QL_EPSILON;
    let t = 1.0;
    let calculated = expm(&m, t, None).unwrap();

    for i in 0..calculated.rows() {
        for j in 0..calculated.columns() {
            let kronecker_delta = if i == j { 1.0 } else { 0.0 };
            assert!(
                (calculated[(i, j)] - kronecker_delta).abs() <= tol,
                "Failed to reproduce identity for exp(0) at ({i}, {j}): got {}, expected {kronecker_delta}",
                calculated[(i, j)]
            );
        }
    }
}
