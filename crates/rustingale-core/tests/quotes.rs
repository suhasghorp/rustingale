//! Port of core tests from `test-suite/quotes.cpp` (QuantLib v1.44).
//!
//! Note:
//! - `testObservable` and `testObservableHandle` are intentionally omitted under
//!   our explicit-context immutable snapshot architecture (no Observer graph).
//! - `testForwardValueQuoteAndImpliedStdevQuote` depends on `Euribor`, `FlatForward`,
//!   and `blackFormulaImpliedStdDev`; it is in `rustingale-indexes/tests/quotes.rs`.

use rustingale_core::{
    CompositeQuote, DerivedQuote, MultiCompositeQuote, QlError, Quote, Real, SimpleQuote,
};
use std::sync::Arc;

fn add10(x: Real) -> Real {
    x + 10.0
}
fn mul10(x: Real) -> Real {
    x * 10.0
}
fn sub10(x: Real) -> Real {
    x - 10.0
}

fn add(x: Real, y: Real) -> Real {
    x + y
}
fn mul(x: Real, y: Real) -> Real {
    x * y
}
fn sub(x: Real, y: Real) -> Real {
    x - y
}

fn add_all(xs: &[Real]) -> Real {
    xs.iter().copied().sum()
}
fn mul_all(xs: &[Real]) -> Real {
    xs.iter().copied().product()
}
fn norm2(xs: &[Real]) -> Real {
    xs.iter().map(|x| x * x).sum::<Real>().sqrt()
}

#[test]
fn test_simple_quote_validity_and_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SimpleQuote>();
    assert_send_sync::<Arc<dyn Quote>>();

    let empty = SimpleQuote::empty();
    assert!(!empty.is_valid());
    assert!(matches!(empty.value(), Err(QlError::InvalidQuote(_))));

    let q = empty.with_value(2.75);
    assert!(q.is_valid());
    assert_eq!(q.value().unwrap(), 2.75);
}

#[test]
fn test_derived() {
    let funcs: [fn(Real) -> Real; 3] = [add10, mul10, sub10];
    let values: [Real; 3] = [12.0, 23.0, 34.0];

    for func in funcs {
        let invalid = DerivedQuote::new(SimpleQuote::empty(), func);
        assert!(!invalid.is_valid());
        assert!(matches!(invalid.value(), Err(QlError::InvalidQuote(_))));

        for value in values {
            let me = SimpleQuote::new(value);
            let derived = DerivedQuote::new(me, func);
            let x = derived.value().unwrap();
            let y = func(value);
            assert!(
                (x - y).abs() <= 1.0e-10,
                "derived quote yields {x}, function result is {y}"
            );
        }
    }
}

#[test]
fn test_composite() {
    let funcs: [fn(Real, Real) -> Real; 3] = [add, mul, sub];
    let values: [Real; 3] = [12.0, 23.0, 34.0];

    for func in funcs {
        let invalid = CompositeQuote::new(SimpleQuote::empty(), SimpleQuote::new(1.0), func);
        assert!(!invalid.is_valid());
        assert!(matches!(invalid.value(), Err(QlError::InvalidQuote(_))));

        for value in values {
            let me1 = SimpleQuote::new(value);
            let me2 = SimpleQuote::new(value + 1.0);
            let composite = CompositeQuote::new(me1, me2, func);
            let x = composite.value().unwrap();
            let y = func(value, value + 1.0);
            assert!(
                (x - y).abs() <= 1.0e-10,
                "composite quote yields {x}, function result is {y}"
            );
            assert_eq!(composite.value1().unwrap(), value);
            assert_eq!(composite.value2().unwrap(), value + 1.0);
        }
    }
}

#[test]
fn test_multi_composite() {
    let funcs: [fn(&[Real]) -> Real; 3] = [add_all, mul_all, norm2];

    for func in funcs {
        let mut current_values: Vec<Real> = Vec::new();
        for i in 0..3 {
            current_values.push((i + 1) as Real);
            for j in 0..=i {
                current_values[j] = (j * 10 + 1) as Real;
                let handles: Vec<Arc<dyn Quote>> = current_values
                    .iter()
                    .map(|&v| SimpleQuote::new(v).into_arc())
                    .collect();
                let composite = MultiCompositeQuote::new(handles, func);
                let x = composite.value().unwrap();
                let y = func(&current_values);
                assert!(
                    (x - y).abs() <= 1.0e-10,
                    "multi-composite quote yields {x}, function result is {y}"
                );
                for (k, &expected) in current_values.iter().enumerate() {
                    assert_eq!(composite.input_value(k).unwrap(), expected);
                }
            }
        }
    }
}
