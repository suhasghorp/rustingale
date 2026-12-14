//! Port of `reference/QuantLib/test-suite/tqreigendecomposition.cpp`.

use rustingale_core::Real;
use rustingale_math::Array;
use rustingale_math::matrix_utilities::{
    EigenVectorCalculation, ShiftStrategy, TqrEigenDecomposition,
};

#[test]
fn test_eigen_value_decomposition() {
    let diag = Array::from_slice(&[11.0, 7.0, 6.0, 2.0, 0.0]);
    let sub = Array::from_elem(4, 1.0);
    let ev: [Real; 5] = [
        11.2467832217139119,
        7.4854967362908535,
        5.5251516080277518,
        2.1811760273123308,
        -0.4386075933448487,
    ];

    let tqre = TqrEigenDecomposition::new(
        &diag,
        &sub,
        EigenVectorCalculation::WithoutEigenVector,
        ShiftStrategy::CloseEigenValue,
    )
    .unwrap();

    let tolerance = 1.0e-10;
    for (i, &expected) in ev.iter().enumerate() {
        let calculated = tqre.eigenvalues()[i];
        assert!(
            (expected - calculated).abs() <= tolerance,
            "wrong eigenvalue at index {i}: calculated = {calculated}, expected = {expected}"
        );
    }
}

#[test]
fn test_zero_off_diag_eigen_values() {
    let diag = Array::from_slice(&[12.0, 9.0, 6.0, 3.0, 0.0]);
    let mut sub = Array::from_elem(4, 1.0);
    sub[0] = 0.0;
    sub[2] = 0.0;

    let tqre1 = TqrEigenDecomposition::with_defaults(&diag, &sub).unwrap();

    sub[0] = 1e-14;
    sub[2] = 1e-14;
    let tqre2 = TqrEigenDecomposition::with_defaults(&diag, &sub).unwrap();

    let tolerance = 1.0e-10;
    for i in 0..diag.len() {
        let expected = tqre2.eigenvalues()[i];
        let calculated = tqre1.eigenvalues()[i];
        assert!(
            (expected - calculated).abs() <= tolerance,
            "wrong eigenvalue at index {i}: calculated = {calculated}, expected = {expected}"
        );
    }
}

#[test]
fn test_eigen_vector_decomposition() {
    let diag = Array::from_elem(2, 1.0);
    let sub = Array::from_elem(1, 1.0);

    let tqre = TqrEigenDecomposition::with_defaults(&diag, &sub).unwrap();
    let ev = tqre.eigenvectors();
    let tolerance = 1.0e-10;

    let check = (0.25 + ev[(0, 0)] * ev[(0, 1)] * ev[(1, 0)] * ev[(1, 1)]).abs();
    assert!(
        check <= tolerance,
        "wrong eigenvector: |0.25 + prod| = {check} > {tolerance}"
    );
}
