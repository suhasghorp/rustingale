//! 100% port of `reference/QuantLib/test-suite/autocovariances.cpp`.

use rustingale_math::autocovariance::{autocorrelations_in_place, autocovariances, convolutions};
use rustingale_math::{Array, dot_product};

#[test]
fn test_convolutions() {
    let x = Array::from_increment(10, 1.0, 1.0);
    let conv = convolutions(x.as_slice(), 5).unwrap();
    let expected = Array::from_slice(&[385.0, 330.0, 276.0, 224.0, 175.0, 130.0]);
    let delta = &conv - &expected;
    assert!(
        dot_product(&delta, &delta) <= 1.0e-6,
        "Convolution:\n  calculated: {conv}\n  expected:   {expected}"
    );
}

#[test]
fn test_auto_covariances() {
    let x = Array::from_increment(10, 1.0, 1.0);
    let (mean, acovf) = autocovariances(x.as_slice(), 5).unwrap();
    let expected = Array::from_slice(&[8.25, 6.416_667, 4.25, 1.75, -1.083_33, -4.25]);
    assert!(
        (mean - 5.5).abs() <= 1.0e-6,
        "Mean: calculated={mean}, expected=5.5"
    );
    let delta = &acovf - &expected;
    assert!(
        dot_product(&delta, &delta) <= 1.0e-6,
        "Autocovariances:\n  calculated: {acovf}\n  expected:   {expected}"
    );
}

#[test]
fn test_auto_correlations() {
    let mut x = Array::from_increment(10, 1.0, 1.0);
    let (mean, acorf) = autocorrelations_in_place(x.as_mut_slice(), 5).unwrap();
    let expected = Array::from_slice(&[
        9.166_667,
        0.777_777_78,
        0.515_151_52,
        0.212_121_21,
        -0.131_313_13,
        -0.515_151_52,
    ]);
    assert!(
        (mean - 5.5).abs() <= 1.0e-6,
        "Mean: calculated={mean}, expected=5.5"
    );
    let delta = &acorf - &expected;
    assert!(
        dot_product(&delta, &delta) <= 1.0e-6,
        "Autocorrelations:\n  calculated: {acorf}\n  expected:   {expected}"
    );
    let expected_centered = Array::from_increment(10, -4.5, 1.0);
    let delta_centered = &x - &expected_centered;
    assert!(
        dot_product(&delta_centered, &delta_centered) <= 1.0e-6,
        "Centering:\n  calculated: {x}\n  expected:   {expected_centered}"
    );
}
