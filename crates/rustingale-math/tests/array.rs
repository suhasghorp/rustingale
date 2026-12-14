//! Port of `test-suite/array.cpp` (QuantLib v1.44).

use rustingale_core::{QL_EPSILON, Real};
use rustingale_math::Array;

fn assert_close_array(actual: &Array, expected: &Array) {
    assert_eq!(actual.len(), expected.len());
    let tol = 100.0 * QL_EPSILON;
    for i in 0..actual.len() {
        let diff = (actual[i] - expected[i]).abs();
        let scale = actual[i].abs().max(expected[i].abs()).max(1.0);
        assert!(
            diff <= tol * scale,
            "mismatch at index {i}: actual={}, expected={}",
            actual[i],
            expected[i]
        );
    }
}

#[test]
fn test_construction() {
    let a1 = Array::default();
    assert!(a1.is_empty());

    let size = 5;
    let a2 = Array::new(size);
    assert_eq!(a2.len(), size);

    let value = 42.0;
    let a3 = Array::from_elem(size, value);
    assert_eq!(a3.len(), size);
    for i in 0..size {
        assert_eq!(a3[i], value);
    }

    let increment = 3.0;
    let a4 = Array::from_increment(size, value, increment);
    assert_eq!(a4.len(), size);
    for i in 0..size {
        assert_eq!(a4[i], value + (i as Real) * increment);
    }

    let a5 = a1.clone();
    assert_eq!(a5.len(), a1.len());

    let a6 = a3.clone();
    assert_eq!(a6, a3);

    let mut a10 = Array::from_fn(5, |i| i as Real);
    for x in &mut a10 {
        *x = (*x) * (*x);
    }
    for i in 0..a10.len() {
        let expected = (i as Real) * (i as Real);
        assert!((a10[i] - expected).abs() < 1e-5);
    }

    let a11 = Array::from([1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(a11.len(), size);
    for i in 0..size {
        assert_eq!(a11[i], (i + 1) as Real);
    }
}

#[test]
fn test_array_functions() {
    let a = Array::from_fn(5, |i| (i as Real).sin() + 1.1);
    let exponent = -2.3;
    let p = a.powf(exponent);
    let e = a.exp();
    let l = a.ln();
    let s = a.sqrt();
    let ab = a.abs();

    let tol = 10.0 * QL_EPSILON;
    for i in 0..a.len() {
        assert!((p[i] - a[i].powf(exponent)).abs() <= tol);
        assert!((e[i] - a[i].exp()).abs() <= tol);
        assert!((l[i] - a[i].ln()).abs() <= tol);
        assert!((s[i] - a[i].sqrt()).abs() <= tol);
        assert!((ab[i] - a[i].abs()).abs() <= tol);
    }
}

#[test]
fn test_array_resize() {
    let mut a = Array::from_increment(10, 1.0, 1.0);
    for i in 0..10 {
        assert!((a[i] - (1 + i) as Real).abs() <= 10.0 * QL_EPSILON);
    }

    a.resize(5);
    assert_eq!(a.len(), 5);
    for i in 0..5 {
        assert!((a[i] - (1 + i) as Real).abs() <= 10.0 * QL_EPSILON);
    }

    a.resize(15);
    assert_eq!(a.len(), 15);
    for i in 0..5 {
        assert!((a[i] - (1 + i) as Real).abs() <= 10.0 * QL_EPSILON);
    }

    let ptr = a.as_slice().as_ptr();
    a.resize(a.len());
    assert_eq!(ptr, a.as_slice().as_ptr());

    a.resize(10);
    assert_eq!(a.len(), 10);
    assert_eq!(ptr, a.as_slice().as_ptr());
}

#[test]
fn test_array_operators() {
    let get_array = || Array::from([1.1, 2.2, 3.3]);
    let a = get_array();

    assert_close_array(&(-&a), &Array::from([-1.1, -2.2, -3.3]));
    assert_close_array(&(-get_array()), &Array::from([-1.1, -2.2, -3.3]));

    let array_sum = Array::from([2.2, 4.4, 6.6]);
    assert_close_array(&(&a + &a), &array_sum);
    assert_close_array(&(&a + get_array()), &array_sum);
    assert_close_array(&(get_array() + &a), &array_sum);
    assert_close_array(&(get_array() + get_array()), &array_sum);

    let scalar_sum = Array::from([2.2, 3.3, 4.4]);
    assert_close_array(&(&a + 1.1), &scalar_sum);
    assert_close_array(&(get_array() + 1.1), &scalar_sum);
    assert_close_array(&(1.1 + &a), &scalar_sum);
    assert_close_array(&(1.1 + get_array()), &scalar_sum);

    let array_diff = Array::from([0.0, 0.0, 0.0]);
    assert_close_array(&(&a - &a), &array_diff);
    assert_close_array(&(&a - get_array()), &array_diff);
    assert_close_array(&(get_array() - &a), &array_diff);
    assert_close_array(&(get_array() - get_array()), &array_diff);

    let scalar_diff_1 = Array::from([0.0, 1.1, 2.2]);
    let scalar_diff_2 = Array::from([0.0, -1.1, -2.2]);
    assert_close_array(&(&a - 1.1), &scalar_diff_1);
    assert_close_array(&(get_array() - 1.1), &scalar_diff_1);
    assert_close_array(&(1.1 - &a), &scalar_diff_2);
    assert_close_array(&(1.1 - get_array()), &scalar_diff_2);

    let array_prod = Array::from([1.1 * 1.1, 2.2 * 2.2, 3.3 * 3.3]);
    assert_close_array(&(&a * &a), &array_prod);
    assert_close_array(&(&a * get_array()), &array_prod);
    assert_close_array(&(get_array() * &a), &array_prod);
    assert_close_array(&(get_array() * get_array()), &array_prod);

    let scalar_prod = Array::from([1.1 * 1.1, 2.2 * 1.1, 3.3 * 1.1]);
    assert_close_array(&(&a * 1.1), &scalar_prod);
    assert_close_array(&(get_array() * 1.1), &scalar_prod);
    assert_close_array(&(1.1 * &a), &scalar_prod);
    assert_close_array(&(1.1 * get_array()), &scalar_prod);

    let array_quot = Array::from([1.0, 1.0, 1.0]);
    assert_close_array(&(&a / &a), &array_quot);
    assert_close_array(&(&a / get_array()), &array_quot);
    assert_close_array(&(get_array() / &a), &array_quot);
    assert_close_array(&(get_array() / get_array()), &array_quot);

    let scalar_quot_1 = Array::from([1.0, 2.2 / 1.1, 3.3 / 1.1]);
    let scalar_quot_2 = Array::from([1.0, 1.1 / 2.2, 1.1 / 3.3]);
    assert_close_array(&(&a / 1.1), &scalar_quot_1);
    assert_close_array(&(get_array() / 1.1), &scalar_quot_1);
    assert_close_array(&(1.1 / &a), &scalar_quot_2);
    assert_close_array(&(1.1 / get_array()), &scalar_quot_2);
}
