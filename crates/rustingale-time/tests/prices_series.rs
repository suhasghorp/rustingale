//! Port of the `TimeSeries<IntervalPrice>` tests from `test-suite/prices.cpp` (QuantLib v1.44).

use rustingale_core::{IntervalPrice, IntervalPriceType};
use rustingale_time::{
    Date, Month, TimeSeries, extract_interval_price_component, make_interval_price_series,
};

fn create_series() -> TimeSeries<IntervalPrice> {
    let d = vec![
        Date::new(1, Month::January, 2001).unwrap(),
        Date::new(3, Month::March, 2003).unwrap(),
        Date::new(2, Month::February, 2002).unwrap(),
    ];
    let open = [11.0, 13.0, 12.0];
    let close = [21.0, 23.0, 22.0];
    let high = [31.0, 33.0, 32.0];
    let low = [41.0, 43.0, 42.0];
    make_interval_price_series(&d, &open, &close, &high, &low).unwrap()
}

#[test]
fn test_interval_price_make_series() {
    let price_series = create_series();
    assert_eq!(price_series.len(), 3);
    assert_eq!(
        *price_series
            .get(Date::new(1, Month::January, 2001).unwrap())
            .unwrap(),
        IntervalPrice::new(11.0, 21.0, 31.0, 41.0)
    );
    assert_eq!(
        *price_series
            .get(Date::new(2, Month::February, 2002).unwrap())
            .unwrap(),
        IntervalPrice::new(12.0, 22.0, 32.0, 42.0)
    );
    assert_eq!(
        *price_series
            .get(Date::new(3, Month::March, 2003).unwrap())
            .unwrap(),
        IntervalPrice::new(13.0, 23.0, 33.0, 43.0)
    );
}

#[test]
fn test_interval_price_extract_component() {
    let series = create_series();
    let open_series = extract_interval_price_component(&series, IntervalPriceType::Open);
    let close_series = extract_interval_price_component(&series, IntervalPriceType::Close);
    let high_series = extract_interval_price_component(&series, IntervalPriceType::High);
    let low_series = extract_interval_price_component(&series, IntervalPriceType::Low);

    for s in [&open_series, &close_series, &high_series, &low_series] {
        assert_eq!(s.len(), 3);
    }

    let expected_dates = [
        Date::new(1, Month::January, 2001).unwrap(),
        Date::new(2, Month::February, 2002).unwrap(),
        Date::new(3, Month::March, 2003).unwrap(),
    ];
    let expected_prices = [
        IntervalPrice::new(11.0, 21.0, 31.0, 41.0),
        IntervalPrice::new(12.0, 22.0, 32.0, 42.0),
        IntervalPrice::new(13.0, 23.0, 33.0, 43.0),
    ];

    for (idx, ((((&od, &ov), (&cd, &cv)), (&hd, &hv)), (&ld, &lv))) in open_series
        .iter()
        .zip(close_series.iter())
        .zip(high_series.iter())
        .zip(low_series.iter())
        .enumerate()
    {
        assert_eq!(od, expected_dates[idx]);
        assert_eq!(cd, expected_dates[idx]);
        assert_eq!(hd, expected_dates[idx]);
        assert_eq!(ld, expected_dates[idx]);
        let reconstructed = IntervalPrice::from_options(ov, cv, hv, lv);
        assert_eq!(reconstructed, expected_prices[idx]);
    }
}
