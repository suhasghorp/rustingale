//! Port of core tests from `test-suite/prices.cpp` (QuantLib v1.44).
//!
//! Note: `testIntervalPriceMakeSeries` and `testIntervalPriceExtractComponent`
//! depend on `Date` and `TimeSeries<T>`, and are completed in Phase 1 (`rustingale-time`).

use rustingale_core::{IntervalPrice, IntervalPriceType, QlError, Real, mid_equivalent, mid_safe};

fn assert_near(expected: Real, actual: Real, tol: Real) {
    assert!(
        (expected - actual).abs() <= tol,
        "expected {expected}, got {actual} (diff {}, tol {tol})",
        (expected - actual).abs()
    );
}

#[test]
fn test_mid_equivalent() {
    let tol = 1e-14;

    assert_near(
        1.5,
        mid_equivalent(Some(1.0), Some(2.0), Some(3.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        1.5,
        mid_equivalent(Some(1.0), Some(2.0), Some(0.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        1.5,
        mid_equivalent(Some(1.0), Some(2.0), Some(3.0), Some(0.0)).unwrap(),
        tol,
    );
    assert_near(
        1.5,
        mid_equivalent(Some(1.0), Some(2.0), Some(0.0), Some(0.0)).unwrap(),
        tol,
    );

    assert_near(
        1.0,
        mid_equivalent(Some(1.0), Some(0.0), Some(3.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        1.0,
        mid_equivalent(Some(1.0), Some(0.0), Some(0.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        1.0,
        mid_equivalent(Some(1.0), Some(0.0), Some(3.0), Some(0.0)).unwrap(),
        tol,
    );
    assert_near(
        1.0,
        mid_equivalent(Some(1.0), Some(0.0), Some(0.0), Some(0.0)).unwrap(),
        tol,
    );

    assert_near(
        2.0,
        mid_equivalent(Some(0.0), Some(2.0), Some(3.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        2.0,
        mid_equivalent(Some(0.0), Some(2.0), Some(0.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        2.0,
        mid_equivalent(Some(0.0), Some(2.0), Some(3.0), Some(0.0)).unwrap(),
        tol,
    );
    assert_near(
        2.0,
        mid_equivalent(Some(0.0), Some(2.0), Some(0.0), Some(0.0)).unwrap(),
        tol,
    );

    assert_near(
        3.0,
        mid_equivalent(Some(0.0), Some(0.0), Some(3.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        4.0,
        mid_equivalent(Some(0.0), Some(0.0), Some(0.0), Some(4.0)).unwrap(),
        tol,
    );
    assert_near(
        3.0,
        mid_equivalent(Some(0.0), Some(0.0), Some(3.0), Some(0.0)).unwrap(),
        tol,
    );

    assert!(matches!(
        mid_equivalent(Some(0.0), Some(0.0), Some(0.0), Some(0.0)),
        Err(QlError::InvalidPrice(_))
    ));
    assert!(matches!(
        mid_equivalent(None, None, None, None),
        Err(QlError::InvalidPrice(_))
    ));
}

#[test]
fn test_mid_safe() {
    let tol = 1e-14;

    assert_near(1.5, mid_safe(Some(1.0), Some(2.0)).unwrap(), tol);

    assert!(matches!(
        mid_safe(Some(0.0), Some(0.0)),
        Err(QlError::InvalidPrice(_))
    ));
    assert!(matches!(
        mid_safe(Some(1.0), Some(0.0)),
        Err(QlError::InvalidPrice(_))
    ));
    assert!(matches!(
        mid_safe(Some(0.0), Some(2.0)),
        Err(QlError::InvalidPrice(_))
    ));
    assert!(matches!(
        mid_safe(None, Some(2.0)),
        Err(QlError::InvalidPrice(_))
    ));
    assert!(matches!(
        mid_safe(Some(1.0), None),
        Err(QlError::InvalidPrice(_))
    ));
}

#[test]
fn test_interval_price_inspectors() {
    let p = IntervalPrice::new(1.0, 2.0, 3.0, 4.0);

    assert_eq!(Some(1.0), p.open());
    assert_eq!(Some(1.0), p.value(IntervalPriceType::Open));

    assert_eq!(Some(2.0), p.close());
    assert_eq!(Some(2.0), p.value(IntervalPriceType::Close));

    assert_eq!(Some(3.0), p.high());
    assert_eq!(Some(3.0), p.value(IntervalPriceType::High));

    assert_eq!(Some(4.0), p.low());
    assert_eq!(Some(4.0), p.value(IntervalPriceType::Low));
}

fn assert_interval_price_eq(lhs: IntervalPrice, rhs: IntervalPrice) {
    for t in [
        IntervalPriceType::Open,
        IntervalPriceType::Close,
        IntervalPriceType::High,
        IntervalPriceType::Low,
    ] {
        assert_eq!(lhs.value(t), rhs.value(t));
    }
}

#[test]
fn test_interval_price_modifiers() {
    let mut p = IntervalPrice::new(1.0, 2.0, 3.0, 4.0);

    p.set_value(11.0, IntervalPriceType::Open);
    assert_interval_price_eq(p, IntervalPrice::new(11.0, 2.0, 3.0, 4.0));

    p.set_value(12.0, IntervalPriceType::Close);
    assert_interval_price_eq(p, IntervalPrice::new(11.0, 12.0, 3.0, 4.0));

    p.set_value(13.0, IntervalPriceType::High);
    assert_interval_price_eq(p, IntervalPrice::new(11.0, 12.0, 13.0, 4.0));

    p.set_value(14.0, IntervalPriceType::Low);
    assert_interval_price_eq(p, IntervalPrice::new(11.0, 12.0, 13.0, 14.0));

    p.set_values(21.0, 22.0, 23.0, 24.0);
    assert_interval_price_eq(p, IntervalPrice::new(21.0, 22.0, 23.0, 24.0));
}
