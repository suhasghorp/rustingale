//! Port of `test-suite/linearleastsquaresregression.cpp` (QuantLib v1.44).

use rustingale_core::{Real, Size};
use rustingale_math::Array;
use rustingale_math::linear_least_squares::LinearRegression;
use rustingale_math::randomnumbers::PseudoRandom;
use std::collections::VecDeque;

type Basis1D = Box<dyn Fn(&Real) -> Real>;
type BasisMulti = Box<dyn Fn(&Array) -> Real>;

#[test]
fn test_regression() {
    let tolerance = 0.05;
    let nr: Size = 100_000;
    let mut rng = PseudoRandom::make_rng(1234);

    let v: Vec<Basis1D> = vec![
        Box::new(|_: &Real| 1.0),
        Box::new(|&x: &Real| x),
        Box::new(|&x: &Real| x * x),
        Box::new(|&x: &Real| x.sin()),
    ];

    let w: Vec<Basis1D> = vec![
        Box::new(|_: &Real| 1.0),
        Box::new(|&x: &Real| x),
        Box::new(|&x: &Real| x * x),
        Box::new(|&x: &Real| x.sin()),
        Box::new(|&x: &Real| x * x),
    ];

    for _k in 0..3 {
        let a = [
            rng.next().value,
            rng.next().value,
            rng.next().value,
            rng.next().value,
        ];

        let mut x = vec![0.0; nr];
        let mut y = vec![0.0; nr];
        for i in 0..nr {
            x[i] = rng.next().value;
            // regression in y = a_1 + a_2*x + a_3*x^2 + a_4*sin(x) + eps
            y[i] = a[0] * v[0](&x[i])
                + a[1] * v[1](&x[i])
                + a[2] * v[2](&x[i])
                + a[3] * v[3](&x[i])
                + rng.next().value;
        }

        let m = LinearRegression::new(&x, &y, &v).unwrap();

        for (i, &expected) in a.iter().enumerate() {
            assert!(
                m.standard_errors()[i] <= tolerance,
                "Failed to reproduce linear regression coef: error={}, tolerance={tolerance}",
                m.standard_errors()[i]
            );
            assert!(
                (m.coefficients()[i] - expected).abs() <= 3.0 * m.standard_errors()[i],
                "Failed to reproduce linear regression coef: calculated={}, error={}, expected={expected}",
                m.coefficients()[i],
                m.standard_errors()[i]
            );
        }

        let m = LinearRegression::new(&x, &y, &w).unwrap();

        let ma = [
            m.coefficients()[0],
            m.coefficients()[1],
            m.coefficients()[2] + m.coefficients()[4],
            m.coefficients()[3],
        ];
        let err = [
            m.standard_errors()[0],
            m.standard_errors()[1],
            (m.standard_errors()[2] * m.standard_errors()[2]
                + m.standard_errors()[4] * m.standard_errors()[4])
                .sqrt(),
            m.standard_errors()[3],
        ];
        for i in 0..v.len() {
            assert!(
                (ma[i] - a[i]).abs() <= 3.0 * err[i],
                "Failed to reproduce linear regression coef: calculated={}, error={}, expected={}",
                ma[i],
                err[i],
                a[i]
            );
        }
    }
}

#[test]
fn test_multi_dim_regression() {
    let nr: Size = 100_000;
    let dims: Size = 4;
    let tolerance = 0.01;
    let mut rng = PseudoRandom::make_rng(1234);

    let mut v: Vec<BasisMulti> = Vec::with_capacity(dims + 1);
    v.push(Box::new(|_: &Array| 1.0));
    for i in 0..dims {
        v.push(Box::new(move |a: &Array| a[i]));
    }

    let mut coeff = Array::new(v.len());
    for i in 0..v.len() {
        coeff[i] = rng.next().value;
    }

    let mut y = vec![0.0; nr];
    let mut x = vec![Array::new(dims); nr];
    for i in 0..nr {
        for j in 0..dims {
            x[i][j] = rng.next().value;
        }
        for (j, f) in v.iter().enumerate() {
            y[i] += coeff[j] * f(&x[i]);
        }
        y[i] += rng.next().value;
    }

    let m = LinearRegression::new(&x, &y, &v).unwrap();

    for i in 0..v.len() {
        assert!(
            m.standard_errors()[i] <= tolerance,
            "Failed to reproduce linear regression coef: error={}, tolerance={tolerance}",
            m.standard_errors()[i]
        );
        assert!(
            (m.coefficients()[i] - coeff[i]).abs() <= 3.0 * tolerance,
            "Failed to reproduce linear regression coef: calculated={}, error={}, expected={}",
            m.coefficients()[i],
            m.standard_errors()[i],
            coeff[i]
        );
    }

    // much simpler
    let m1 = LinearRegression::with_intercept(&x, &y, 1.0).unwrap();

    for i in 0..m1.dim() {
        assert!(
            m1.standard_errors()[i] <= tolerance,
            "Failed to reproduce linear regression coef: error={}, tolerance={tolerance}",
            m1.standard_errors()[i]
        );
        assert!(
            (m1.coefficients()[i] - coeff[i]).abs() <= 3.0 * tolerance,
            "Failed to reproduce linear regression coef: calculated={}, error={}, expected={}",
            m1.coefficients()[i],
            m1.standard_errors()[i],
            coeff[i]
        );
    }
}

#[test]
fn test_1d_linear_regression() {
    // Example taken from the QuantLib-User list, see posting
    // Multiple linear regression/weighted regression, Boris Skorodumov
    let x = [2.4, 1.8, 2.5, 3.0, 2.1, 1.2, 2.0, 2.7, 3.6];
    let y = [7.8, 5.5, 8.0, 9.0, 6.5, 4.0, 6.3, 8.4, 10.2];

    let m = LinearRegression::simple(&x, &y).unwrap();

    let tol = 0.0002;
    let coeff_expected = [0.9448, 2.6853];
    let errors_expected = [0.3654, 0.1487];

    for i in 0..2 {
        assert!(
            (m.standard_errors()[i] - errors_expected[i]).abs() <= tol,
            "Failed to reproduce linear regression standard errors: calculated={}, expected={}, tolerance={tol}",
            m.standard_errors()[i],
            errors_expected[i]
        );
        assert!(
            (m.coefficients()[i] - coeff_expected[i]).abs() <= tol,
            "Failed to reproduce linear regression coef: calculated={}, expected={}, tolerance={tol}",
            m.coefficients()[i],
            coeff_expected[i]
        );
    }

    // an alternative container type (VecDeque as Rust analogue of circular_buffer)
    let mut cx: VecDeque<Real> = x.iter().copied().collect();
    let mut cy: VecDeque<Real> = y.iter().copied().collect();
    let m1 = LinearRegression::simple(cx.make_contiguous(), cy.make_contiguous()).unwrap();

    for i in 0..2 {
        assert!(
            (m1.standard_errors()[i] - errors_expected[i]).abs() <= tol,
            "Failed to reproduce linear regression standard errors: calculated={}, expected={}, tolerance={tol}",
            m1.standard_errors()[i],
            errors_expected[i]
        );
        assert!(
            (m1.coefficients()[i] - coeff_expected[i]).abs() <= tol,
            "Failed to reproduce linear regression coef: calculated={}, expected={}, tolerance={tol}",
            m1.coefficients()[i],
            coeff_expected[i]
        );
    }
}
