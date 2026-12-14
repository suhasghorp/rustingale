//! Port of `test-suite/timeseries.cpp` (QuantLib v1.44).

use rustingale_core::Real;
use rustingale_time::calendars::{UnitedStates, UnitedStatesMarket};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, Month, TimeSeries, TimeUnit, make_interval_price_series,
};
use std::collections::HashMap;

#[test]
fn test_construction() {
    let mut ts: TimeSeries<Real> = TimeSeries::new();
    ts.insert(Date::new(25, Month::March, 2005).unwrap(), 1.2);
    ts.insert(Date::new(29, Month::March, 2005).unwrap(), 2.3);
    ts.insert(Date::new(15, Month::March, 2005).unwrap(), 0.3);

    let (first_d, first_v) = ts.iter().next().unwrap();
    assert_eq!(*first_d, Date::new(15, Month::March, 2005).unwrap());
    assert_eq!(*first_v, 0.3);

    ts.insert(Date::new(15, Month::March, 2005).unwrap(), 4.0);
    assert_eq!(*ts.iter().next().unwrap().1, 4.0);

    *ts.get_or_insert_default(Date::new(15, Month::March, 2005).unwrap()) = 3.5;
    assert_eq!(*ts.iter().next().unwrap().1, 3.5);
}

#[test]
fn test_interval_price() {
    let dates = [
        Date::new(25, Month::March, 2005).unwrap(),
        Date::new(29, Month::March, 2005).unwrap(),
    ];
    let open = [1.3, 2.3];
    let close = [2.3, 3.4];
    let high = [3.4, 3.5];
    let low = [3.4, 3.2];

    let tsiq = make_interval_price_series(&dates, &open, &close, &high, &low).unwrap();
    assert_eq!(tsiq.len(), 2);
}

#[test]
fn test_iterating_default_container() {
    let dates = [
        Date::new(25, Month::March, 2005).unwrap(),
        Date::new(29, Month::March, 2005).unwrap(),
        Date::new(15, Month::March, 2005).unwrap(),
    ];
    let prices: [Real; 3] = [25.0, 23.0, 20.0];

    let ts = TimeSeries::from_dates_and_values(dates, prices);

    let ts_dates: Vec<Date> = ts.iter().map(|(&d, _)| d).collect();
    assert_eq!(ts_dates, vec![dates[2], dates[0], dates[1]]);

    let ts_values: Vec<Real> = ts.iter().map(|(_, &v)| v).collect();
    assert_eq!(ts_values, vec![prices[2], prices[0], prices[1]]);
}

#[test]
fn test_custom_unordered_map() {
    let mut map: HashMap<Date, i32> = HashMap::new();
    let d0 = Date::new(25, Month::March, 2005).unwrap();
    let d1 = Date::new(25, Month::April, 2005).unwrap();
    let calendar: Calendar = UnitedStates::new(UnitedStatesMarket::NYSE).into();

    let mut d = d0;
    let mut i = 0;
    while d < d1 {
        map.insert(d, i);
        i += 1;
        d = calendar
            .advance(
                d,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }

    let mut d = d0;
    let mut i = 0;
    while d < d1 {
        assert_eq!(map[&d], i);
        i += 1;
        d = calendar
            .advance(
                d,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }
}

#[test]
fn test_inspectors() {
    let dates = [
        Date::new(25, Month::March, 2005).unwrap(),
        Date::new(29, Month::March, 2005).unwrap(),
        Date::new(15, Month::March, 2005).unwrap(),
    ];
    let prices: [Real; 3] = [25.0, 23.0, 20.0];
    let ts = TimeSeries::from_dates_and_values(dates, prices);

    assert_eq!(
        ts.first_date().unwrap(),
        Date::new(15, Month::March, 2005).unwrap()
    );
    assert_eq!(
        ts.last_date().unwrap(),
        Date::new(29, Month::March, 2005).unwrap()
    );
    assert_eq!(ts.len(), 3);
    assert!(!ts.is_empty());
}

#[test]
fn test_utilities() {
    let dates = [
        Date::new(25, Month::March, 2005).unwrap(),
        Date::new(29, Month::March, 2005).unwrap(),
        Date::new(15, Month::March, 2005).unwrap(),
    ];
    let prices: [Real; 3] = [25.0, 23.0, 20.0];

    let mut ts = TimeSeries::from_dates_and_values(dates, prices);
    assert_eq!(
        *ts.get_or_insert_default(Date::new(15, Month::March, 2005).unwrap()),
        20.0
    );
    assert_eq!(ts.len(), 3);
    assert_eq!(
        *ts.get_or_insert_default(Date::new(25, Month::March, 2005).unwrap()),
        25.0
    );
    assert_eq!(ts.len(), 3);
    assert_eq!(
        *ts.get_or_insert_default(Date::new(29, Month::March, 2005).unwrap()),
        23.0
    );
    assert_eq!(ts.len(), 3);
    let _ = ts.get_or_insert_default(Date::new(1, Month::March, 2005).unwrap());
    assert_eq!(ts.len(), 4);

    let ts = TimeSeries::from_dates_and_values(dates, prices);
    assert_eq!(ts.dates(), vec![dates[2], dates[0], dates[1]]);
    assert_eq!(ts.values(), vec![prices[2], prices[0], prices[1]]);
}
