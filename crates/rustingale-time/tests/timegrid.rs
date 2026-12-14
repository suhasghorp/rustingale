//! Port of `test-suite/timegrid.cpp` (QuantLib v1.44).

use rustingale_core::Time;
use rustingale_time::TimeGrid;

#[test]
fn test_constructor_additional_steps() {
    let tg = TimeGrid::from_mandatory_times_with_steps([1.0, 2.0, 4.0], 8).unwrap();
    let expected: [Time; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    assert_eq!(tg.times(), &expected);
}

#[test]
fn test_constructor_mandatory_steps() {
    let tg = TimeGrid::from_mandatory_times([0.0, 1.0, 2.0, 4.0]).unwrap();
    let expected: [Time; 4] = [0.0, 1.0, 2.0, 4.0];
    assert_eq!(tg.times(), &expected);
}

#[test]
fn test_constructor_additional_steps_automatically() {
    let tg = TimeGrid::from_mandatory_times_with_steps([0.0, 1.0, 2.0, 4.0], 0).unwrap();
    let expected: [Time; 5] = [0.0, 1.0, 2.0, 3.0, 4.0];
    assert_eq!(tg.times(), &expected);
}

#[test]
fn test_constructor_even_steps() {
    let tg = TimeGrid::new(10.0, 5).unwrap();
    let expected: [Time; 6] = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0];
    assert_eq!(tg.times(), &expected);
}

#[test]
fn test_constructor_empty_iterator() {
    let times: Vec<Time> = Vec::new();
    assert!(TimeGrid::from_mandatory_times(times).is_err());
}

#[test]
fn test_constructor_negative_values_in_iterator() {
    let times = [-3.0, 1.0, 4.0, 5.0];
    assert!(TimeGrid::from_mandatory_times(times).is_err());
}

#[test]
fn test_index() {
    let tg = TimeGrid::from_mandatory_times([1.0, 2.0, 5.0]).unwrap();
    assert!(tg.index(-2.0).is_err());
    assert_eq!(tg.len(), 4);

    assert!(tg.index(-0.1).is_err());
    assert_eq!(tg.index(0.0).unwrap(), 0);
    assert!(tg.index(0.5).is_err());
    assert_eq!(tg.index(1.0).unwrap(), 1);
    assert!(tg.index(1.1).is_err());
    assert_eq!(tg.index(2.0).unwrap(), 2);
    assert!(tg.index(2.9).is_err());
    assert_eq!(tg.index(5.0).unwrap(), 3);
    assert!(tg.index(5.1).is_err());
}

#[test]
fn test_closest_index() {
    let tg = TimeGrid::from_mandatory_times([1.0, 2.0, 5.0]).unwrap();
    assert_eq!(tg.closest_index(4.0), 3);
}

#[test]
fn test_closest_time() {
    let tg = TimeGrid::from_mandatory_times([1.0, 2.0, 5.0]).unwrap();
    assert_eq!(tg.closest_time(4.0), 5.0);
}

#[test]
fn test_mandatory_times() {
    let test_times = [1.0, 2.0, 4.0];
    let tg = TimeGrid::from_mandatory_times_with_steps(test_times, 8).unwrap();
    assert_eq!(tg.mandatory_times(), &test_times);
}
