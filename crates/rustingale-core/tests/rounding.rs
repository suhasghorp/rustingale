//! Port of `test-suite/rounding.cpp` (QuantLib v1.44).

use rustingale_core::{Decimal, Integer, Real, Rounding, close_n};

struct TestCase {
    x: Decimal,
    precision: Integer,
    closest: Decimal,
    up: Decimal,
    down: Decimal,
    floor: Decimal,
    ceiling: Decimal,
}

const TEST_DATA: [TestCase; 21] = [
    TestCase {
        x: 0.86313513,
        precision: 5,
        closest: 0.86314,
        up: 0.86314,
        down: 0.86313,
        floor: 0.86314,
        ceiling: 0.86313,
    },
    TestCase {
        x: 0.86313,
        precision: 5,
        closest: 0.86313,
        up: 0.86313,
        down: 0.86313,
        floor: 0.86313,
        ceiling: 0.86313,
    },
    TestCase {
        x: -7.64555346,
        precision: 1,
        closest: -7.6,
        up: -7.7,
        down: -7.6,
        floor: -7.6,
        ceiling: -7.6,
    },
    TestCase {
        x: 0.13961605,
        precision: 2,
        closest: 0.14,
        up: 0.14,
        down: 0.13,
        floor: 0.14,
        ceiling: 0.13,
    },
    TestCase {
        x: 0.14344179,
        precision: 4,
        closest: 0.1434,
        up: 0.1435,
        down: 0.1434,
        floor: 0.1434,
        ceiling: 0.1434,
    },
    TestCase {
        x: -4.74315016,
        precision: 2,
        closest: -4.74,
        up: -4.75,
        down: -4.74,
        floor: -4.74,
        ceiling: -4.74,
    },
    TestCase {
        x: -7.82772074,
        precision: 5,
        closest: -7.82772,
        up: -7.82773,
        down: -7.82772,
        floor: -7.82772,
        ceiling: -7.82772,
    },
    TestCase {
        x: 2.74137947,
        precision: 3,
        closest: 2.741,
        up: 2.742,
        down: 2.741,
        floor: 2.741,
        ceiling: 2.741,
    },
    TestCase {
        x: 2.13056714,
        precision: 1,
        closest: 2.1,
        up: 2.2,
        down: 2.1,
        floor: 2.1,
        ceiling: 2.1,
    },
    TestCase {
        x: -1.06228670,
        precision: 1,
        closest: -1.1,
        up: -1.1,
        down: -1.0,
        floor: -1.0,
        ceiling: -1.1,
    },
    TestCase {
        x: 8.29234094,
        precision: 4,
        closest: 8.2923,
        up: 8.2924,
        down: 8.2923,
        floor: 8.2923,
        ceiling: 8.2923,
    },
    TestCase {
        x: 7.90185598,
        precision: 2,
        closest: 7.90,
        up: 7.91,
        down: 7.90,
        floor: 7.90,
        ceiling: 7.90,
    },
    TestCase {
        x: -0.26738058,
        precision: 1,
        closest: -0.3,
        up: -0.3,
        down: -0.2,
        floor: -0.2,
        ceiling: -0.3,
    },
    TestCase {
        x: 1.78128713,
        precision: 1,
        closest: 1.8,
        up: 1.8,
        down: 1.7,
        floor: 1.8,
        ceiling: 1.7,
    },
    TestCase {
        x: 4.23537260,
        precision: 1,
        closest: 4.2,
        up: 4.3,
        down: 4.2,
        floor: 4.2,
        ceiling: 4.2,
    },
    TestCase {
        x: 3.64369953,
        precision: 4,
        closest: 3.6437,
        up: 3.6437,
        down: 3.6436,
        floor: 3.6437,
        ceiling: 3.6436,
    },
    TestCase {
        x: 6.34542470,
        precision: 2,
        closest: 6.35,
        up: 6.35,
        down: 6.34,
        floor: 6.35,
        ceiling: 6.34,
    },
    TestCase {
        x: -0.84754962,
        precision: 4,
        closest: -0.8475,
        up: -0.8476,
        down: -0.8475,
        floor: -0.8475,
        ceiling: -0.8475,
    },
    TestCase {
        x: 4.60998652,
        precision: 1,
        closest: 4.6,
        up: 4.7,
        down: 4.6,
        floor: 4.6,
        ceiling: 4.6,
    },
    TestCase {
        x: 6.28794223,
        precision: 3,
        closest: 6.288,
        up: 6.288,
        down: 6.287,
        floor: 6.288,
        ceiling: 6.287,
    },
    TestCase {
        x: 7.89428221,
        precision: 2,
        closest: 7.89,
        up: 7.90,
        down: 7.89,
        floor: 7.89,
        ceiling: 7.89,
    },
];

fn assert_close_1(x: Real, calculated: Real, expected: Real, digits: Integer) {
    assert!(
        close_n(calculated, expected, 1),
        "Original number: {x:.8}\nExpected:        {expected:.prec$}\nCalculated:      {calculated:.prec$}",
        prec = digits as usize
    );
}

#[test]
fn test_closest() {
    for case in &TEST_DATA {
        let closest = Rounding::closest(case.precision);
        let calculated = closest.round(case.x);
        assert_close_1(case.x, calculated, case.closest, case.precision);
    }
}

#[test]
fn test_up() {
    for case in &TEST_DATA {
        let up = Rounding::up(case.precision);
        let calculated = up.round(case.x);
        assert_close_1(case.x, calculated, case.up, case.precision);
    }
}

#[test]
fn test_down() {
    for case in &TEST_DATA {
        let down = Rounding::down(case.precision);
        let calculated = down.round(case.x);
        assert_close_1(case.x, calculated, case.down, case.precision);
    }
}

#[test]
fn test_floor() {
    for case in &TEST_DATA {
        let floor = Rounding::floor(case.precision);
        let calculated = floor.round(case.x);
        assert_close_1(case.x, calculated, case.floor, case.precision);
    }
}

#[test]
fn test_ceiling() {
    for case in &TEST_DATA {
        let ceiling = Rounding::ceiling(case.precision);
        let calculated = ceiling.round(case.x);
        assert_close_1(case.x, calculated, case.ceiling, case.precision);
    }
}

#[test]
fn test_edge_cases() {
    let none = Rounding::none();
    assert_eq!(none.round(1.23456), 1.23456);

    let closest = Rounding::closest(2);
    assert_eq!(closest.round(Real::INFINITY), Real::INFINITY);
    assert_eq!(closest.round(Real::NEG_INFINITY), Real::NEG_INFINITY);
    assert!(closest.round(Real::NAN).is_nan());

    // Negative and >16 precisions use powi fallback and guard overflow
    assert_eq!(Rounding::closest(-1).round(123.0), 120.0);
    assert_eq!(Rounding::closest(18).round(1.5), 1.5);
    assert_eq!(Rounding::closest(400).round(1.5), 1.5);

    // Custom threshold digit
    let custom = Rounding::closest_with_digit(1, 3);
    assert!((custom.round(1.23) - 1.3).abs() < 1e-12);
    assert!((custom.round(1.22) - 1.2).abs() < 1e-12);
}
