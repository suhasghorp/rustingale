//! 100% port of `reference/QuantLib/test-suite/numericaldifferentiation.cpp`.

use rustingale_core::{Natural, QL_EPSILON, Real, Size};
use rustingale_math::functions::Factorial;
use rustingale_math::numerical_differentiation::{NumericalDifferentiation, Scheme};
use rustingale_math::{Array, Matrix, inverse};

fn is_the_same(a: Real, b: Real) -> bool {
    let eps = 500.0 * QL_EPSILON;
    if b.abs() < QL_EPSILON {
        a.abs() < eps
    } else {
        ((a - b) / b).abs() < eps
    }
}

fn check_two_arrays_are_the_same(calculated: &Array, expected: &Array) {
    let correct = calculated.len() == expected.len()
        && calculated
            .iter()
            .zip(expected.iter())
            .all(|(&a, &b)| is_the_same(a, b));
    assert!(
        correct,
        "Failed to reproduce expected array\n  calculated: {calculated}\n  expected:   {expected}\n  difference: {}",
        expected - calculated
    );
}

fn single_value_test(comment: &str, calculated: Real, expected: Real, tol: Real) {
    assert!(
        (calculated - expected).abs() <= tol,
        "Failed to reproduce {comment} order derivative\n  calculated: {calculated}\n  expected:   {expected}\n  tolerance:  {tol}\n  difference: {}",
        expected - calculated
    );
}

fn dummy(_x: Real) -> Real {
    0.0
}

#[test]
fn test_tabulated_central_scheme() {
    let central = Scheme::Central;

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 1.0, 3, central)
            .unwrap()
            .weights(),
        &Array::from_slice(&[-0.5, 0.0, 0.5]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 0.5, 3, central)
            .unwrap()
            .weights(),
        &Array::from_slice(&[-1.0, 0.0, 1.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 0.25, 7, central)
            .unwrap()
            .weights(),
        &Array::from_slice(&[
            -4.0 / 60.0,
            12.0 / 20.0,
            -12.0 / 4.0,
            0.0,
            12.0 / 4.0,
            -12.0 / 20.0,
            4.0 / 60.0,
        ]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 4, 0.5_f64.powf(0.25), 9, central)
            .unwrap()
            .weights(),
        &Array::from_slice(&[
            14.0 / 240.0,
            -4.0 / 5.0,
            338.0 / 60.0,
            -244.0 / 15.0,
            182.0 / 8.0,
            -244.0 / 15.0,
            338.0 / 60.0,
            -4.0 / 5.0,
            14.0 / 240.0,
        ]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 0.5, 7, central)
            .unwrap()
            .offsets(),
        &Array::from_slice(&[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]),
    );
}

#[test]
fn test_tabulated_backward_scheme() {
    let backward = Scheme::Backward;

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 1.0, 2, backward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[1.0, -1.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 2, 2.0, 4, backward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[2.0 / 4.0, -5.0 / 4.0, 4.0 / 4.0, -1.0 / 4.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 4, 1.0, 6, backward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[3.0, -14.0, 26.0, -24.0, 11.0, -2.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 2, 0.5, 4, backward)
            .unwrap()
            .offsets(),
        &Array::from_slice(&[0.0, -0.5, -1.0, -1.5]),
    );
}

#[test]
fn test_tabulated_forward_scheme() {
    let forward = Scheme::Forward;

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 1.0, 2, forward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[-1.0, 1.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 0.5, 3, forward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[-6.0 / 2.0, 4.0, -2.0 / 2.0]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 1, 0.5, 7, forward)
            .unwrap()
            .weights(),
        &Array::from_slice(&[
            -98.0 / 20.0,
            12.0,
            -30.0 / 2.0,
            40.0 / 3.0,
            -30.0 / 4.0,
            12.0 / 5.0,
            -2.0 / 6.0,
        ]),
    );

    check_two_arrays_are_the_same(
        NumericalDifferentiation::new(dummy, 2, 0.5, 4, forward)
            .unwrap()
            .offsets(),
        &Array::from_slice(&[0.0, 0.5, 1.0, 1.5]),
    );
}

#[test]
fn test_irregular_scheme_first_order() {
    let h1 = 5e-7;
    let h2 = 3e-6;

    let alpha = -h2 / (h1 * (h1 + h2));
    let gamma = h1 / (h2 * (h1 + h2));
    let beta = -alpha - gamma;

    let offsets = Array::from_slice(&[-h1, 0.0, h2]);

    check_two_arrays_are_the_same(
        NumericalDifferentiation::from_offsets(dummy, 1, offsets)
            .unwrap()
            .weights(),
        &Array::from_slice(&[alpha, beta, gamma]),
    );
}

#[test]
fn test_irregular_scheme_second_order() {
    let h1 = 2e-7;
    let h2 = 8e-8;

    let alpha = 2.0 / (h1 * (h1 + h2));
    let gamma = 2.0 / (h2 * (h1 + h2));
    let beta = -alpha - gamma;

    let offsets = Array::from_slice(&[-h1, 0.0, h2]);

    check_two_arrays_are_the_same(
        NumericalDifferentiation::from_offsets(dummy, 2, offsets)
            .unwrap()
            .weights(),
        &Array::from_slice(&[alpha, beta, gamma]),
    );
}

#[test]
fn test_derivatives_of_sine_function() {
    let f = Real::sin;

    let df_central =
        NumericalDifferentiation::new(f, 1, QL_EPSILON.sqrt(), 3, Scheme::Central).unwrap();
    let df_backward =
        NumericalDifferentiation::new(f, 1, QL_EPSILON.sqrt(), 3, Scheme::Backward).unwrap();
    let df_forward =
        NumericalDifferentiation::new(f, 1, QL_EPSILON.sqrt(), 3, Scheme::Forward).unwrap();

    let mut x: Real = 0.0;
    while x < 5.0 {
        let expected = x.cos();
        single_value_test("central first", df_central.value(x), expected, 1e-8);
        single_value_test("backward first", df_backward.value(x), expected, 1e-6);
        single_value_test("forward first", df_forward.value(x), expected, 1e-6);
        x += 0.1;
    }

    let df4_central = NumericalDifferentiation::new(f, 4, 1e-2, 7, Scheme::Central).unwrap();
    let df4_backward = NumericalDifferentiation::new(f, 4, 1e-2, 7, Scheme::Backward).unwrap();
    let df4_forward = NumericalDifferentiation::new(f, 4, 1e-2, 7, Scheme::Forward).unwrap();

    let mut x: Real = 0.0;
    while x < 5.0 {
        let expected = x.sin();
        single_value_test("central 4th", df4_central.value(x), expected, 1e-4);
        single_value_test("backward 4th", df4_backward.value(x), expected, 1e-4);
        single_value_test("forward 4th", df4_forward.value(x), expected, 1e-4);
        x += 0.1;
    }

    let offsets = Array::from_slice(&[-0.01, -0.02, 0.03, 0.014, 0.041]);
    let df3_irregular = NumericalDifferentiation::from_offsets(f, 3, offsets.clone()).unwrap();
    check_two_arrays_are_the_same(df3_irregular.offsets(), &offsets);

    let mut x: Real = 0.0;
    while x < 5.0 {
        let expected = -x.cos();
        single_value_test("irregular 3th", df3_irregular.value(x), expected, 5e-5);
        x += 0.1;
    }
}

fn vandermonde_coefficients(order: Size, x: Real, grid_points: &Array) -> Array {
    let q = grid_points - x;
    let n = grid_points.len();

    let mut m = Matrix::from_elem(n, n, 1.0);
    for i in 1..n {
        let fact = Factorial::get(i as Natural);
        for j in 0..n {
            m[(i, j)] = q[j].powi(i as i32) / fact;
        }
    }

    let mut b = Array::new(n);
    b[order] = 1.0;
    &inverse(&m).unwrap() * &b
}

#[test]
fn test_coefficient_based_on_vandermonde() {
    for order in 0..5_usize {
        for n_grid_points in (order + 1)..(order + 3) {
            let mut grid_points = Array::new(n_grid_points);
            for i in 0..n_grid_points {
                let p = i as Real;
                grid_points[i] = p.sin() + p.cos(); // strange points
            }

            let x = 0.390_284_2;
            let weights_vandermonde = vandermonde_coefficients(order, x, &grid_points);
            let nd =
                NumericalDifferentiation::from_offsets(dummy, order, &grid_points - x).unwrap();

            check_two_arrays_are_the_same(&grid_points, &(nd.offsets() + x));
            check_two_arrays_are_the_same(&weights_vandermonde, nd.weights());
        }
    }
}
