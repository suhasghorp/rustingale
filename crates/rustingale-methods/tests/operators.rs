//! Port of `reference/QuantLib/test-suite/operators.cpp`.

use rustingale_core::{Real, Size};
use rustingale_math::Array;
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_methods::{TridiagonalOperator, d_plus_d_minus, d_zero};

#[test]
fn tridiagonal_operator_solve_and_sor() {
    let n: Size = 8;
    let mut t = TridiagonalOperator::with_size(n).unwrap();
    t.set_first_row(1.0, 2.0).unwrap();
    t.set_mid_rows(0.0, 2.0, 0.0).unwrap();
    t.set_last_row(2.0, 1.0).unwrap();

    let original = Array::from_elem(n, 1.0);
    let intermediate = t.apply_to(&original).unwrap();

    let mut final_vec = intermediate.clone();
    t.solve_for_into(&intermediate, &mut final_vec).unwrap();
    for i in 0..n {
        assert!((final_vec[i] - original[i]).abs() < 1e-14);
    }

    let mut out = Array::new(n);
    let temp = intermediate.clone();
    t.solve_for_into(&temp, &mut out).unwrap();
    for i in 0..n {
        assert_eq!(temp[i], intermediate[i]);
        assert!((out[i] - original[i]).abs() < 1e-14);
    }

    let out2 = t.solve_for(&temp).unwrap();
    for i in 0..n {
        assert!((out2[i] - original[i]).abs() < 1e-14);
    }

    let tolerance: Real = 1e-9;
    let sor_out = t.sor(&temp, tolerance).unwrap();
    let error: Real = (0..n).map(|i| (sor_out[i] - original[i]).powi(2)).sum();
    assert!(error <= tolerance, "SOR error {error} > {tolerance}");
}

#[test]
fn differential_operators_consistency() {
    let normal = NormalDistribution::new(0.0, 1.0).unwrap();
    let cum = CumulativeNormalDistribution::new(0.0, 1.0).unwrap();

    let x_min = -4.0;
    let x_max = 4.0;
    let n: Size = 10_001;
    let h = (x_max - x_min) / (n - 1) as Real;

    let x = Array::from_increment(n, x_min, h);
    let y = Array::from_fn(n, |i| normal.value(x[i]));
    let yi = Array::from_fn(n, |i| cum.value(x[i]));
    let yd = Array::from_fn(n, |i| normal.derivative(x[i]));

    let d1 = d_zero(n, h).unwrap();
    let d2 = d_plus_d_minus(n, h).unwrap();

    let norm_l2 = |diff: &Array| -> Real {
        let s: Real = diff.iter().map(|&v| v * v).sum();
        (h * s).sqrt()
    };

    let d1_y = d1.apply_to(&yi).unwrap();
    let diff1 = &y - &d1_y;
    let e1 = norm_l2(&diff1);
    assert!(e1 <= 1.0e-6, "1st derivative norm {e1} > 1e-6");

    let d2_y = d2.apply_to(&yi).unwrap();
    let diff2 = &yd - &d2_y;
    let e2 = norm_l2(&diff2);
    assert!(e2 <= 1.0e-4, "2nd derivative norm {e2} > 1e-4");
}
