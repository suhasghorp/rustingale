//! Port of QuantLib `test-suite/sofrfutures.cpp`.
//!
//! C++ stores SOFR fixings in the global `IndexManager`; here they live in a
//! `FixingHistory` shared by the helpers' index and the pricing index.

use std::sync::Arc;

use rustingale_core::{Quote, Real, SimpleQuote};
use rustingale_engines::OvernightIndexFutureRateHelper;
use rustingale_indexes::ibor::Sofr;
use rustingale_indexes::{FixingHistory, Index, InterestRateIndex, OvernightIndex};
use rustingale_instruments::OvernightIndexFuture;
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::{
    FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Date, DayCounter, Frequency, Month};

type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

/// A SOFR index on `fixings`, forecasting on `curve`.
fn sofr(
    fixings: &FixingHistory,
    curve: Option<Arc<dyn YieldTermStructure>>,
) -> Arc<OvernightIndex> {
    Arc::new(
        Sofr::with_forwarding(curve)
            .with_fixing_history(fixings.clone())
            .into_overnight(),
    )
}

/// C++ `SofrQuotes`: frequency, month, year, price.
type SofrQuote = (Frequency, Month, i32, Real);

/// The SOFR curve bootstrapped on `quotes` from `today`.
fn bootstrap(
    today: Date,
    quotes: &[SofrQuote],
    fixings: &FixingHistory,
) -> Arc<dyn YieldTermStructure> {
    let index = sofr(fixings, None);
    let helpers: Vec<Helper> = quotes
        .iter()
        .map(|&(frequency, month, year, price)| -> Helper {
            Arc::new(
                OvernightIndexFutureRateHelper::sofr(
                    quote(price),
                    month,
                    year,
                    frequency,
                    Arc::clone(&index),
                    None,
                    PillarChoice::LastRelevantDate,
                    None,
                    today,
                )
                .unwrap(),
            )
        })
        .collect();
    Arc::new(
        PiecewiseYieldCurve::new(
            today,
            helpers,
            DayCounter::new(Actual365Fixed::new()),
            Linear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    )
}

fn add_fixings(fixings: &FixingHistory, values: &[(Date, Real)]) {
    let index = sofr(fixings, None);
    for &(d, v) in values {
        index.add_fixing(d, v, false).unwrap();
    }
}

#[test]
fn test_bootstrap() {
    use Frequency::{Monthly, Quarterly};
    use Month::{
        December as Dec, February as Feb, January as Jan, June as Jun, March as Mar,
        November as Nov, October as Oct, September as Sep,
    };
    let today = date(26, Month::October, 2018);
    let quotes: [SofrQuote; 13] = [
        (Monthly, Oct, 2018, 97.8175),
        (Monthly, Nov, 2018, 97.770),
        (Monthly, Dec, 2018, 97.685),
        (Monthly, Jan, 2019, 97.595),
        (Monthly, Feb, 2019, 97.590),
        (Monthly, Mar, 2019, 97.525),
        (Quarterly, Mar, 2019, 97.440),
        (Quarterly, Jun, 2019, 97.295),
        (Quarterly, Sep, 2019, 97.220),
        (Quarterly, Dec, 2019, 97.170),
        (Quarterly, Mar, 2020, 97.160),
        (Quarterly, Jun, 2020, 97.165),
        (Quarterly, Sep, 2020, 97.175),
    ];
    let fixings = FixingHistory::new();
    add_fixings(
        &fixings,
        &[
            (date(1, Oct, 2018), 0.0222),
            (date(2, Oct, 2018), 0.022),
            (date(3, Oct, 2018), 0.022),
            (date(4, Oct, 2018), 0.0218),
            (date(5, Oct, 2018), 0.0216),
            (date(9, Oct, 2018), 0.0215),
            (date(10, Oct, 2018), 0.0215),
            (date(11, Oct, 2018), 0.0217),
            (date(12, Oct, 2018), 0.0218),
            (date(15, Oct, 2018), 0.0221),
            (date(16, Oct, 2018), 0.0218),
            (date(17, Oct, 2018), 0.0218),
            (date(18, Oct, 2018), 0.0219),
            (date(19, Oct, 2018), 0.0219),
            (date(22, Oct, 2018), 0.0218),
            (date(23, Oct, 2018), 0.0217),
            (date(24, Oct, 2018), 0.0218),
            (date(25, Oct, 2018), 0.0219),
        ],
    );
    let curve = bootstrap(today, &quotes, &fixings);
    // test the curve with one of the futures
    let index = sofr(&fixings, Some(curve));
    for adjustment in [0.0, 0.1] {
        let future =
            OvernightIndexFuture::new(Arc::clone(&index), date(20, Mar, 2019), date(19, Jun, 2019))
                .with_convexity_adjustment(quote(adjustment));
        let expected = 100.0 * (1.0 - (0.0256 + adjustment));
        let npv = future.npv(today).unwrap();
        assert!(
            (npv - expected).abs() <= 1.0e-9,
            "adjustment {adjustment}: price {npv}, expected {expected}"
        );
    }
}

#[test]
fn test_bootstrap_with_juneteenth() {
    use Frequency::Quarterly;
    use Month::{December as Dec, June as Jun, March as Mar, September as Sep};
    // the third Wednesday of June 2024 is Juneteenth
    let today = date(27, Jun, 2024);
    let quotes: [SofrQuote; 5] = [
        (Quarterly, Jun, 2024, 97.220),
        (Quarterly, Sep, 2024, 97.170),
        (Quarterly, Dec, 2024, 97.160),
        (Quarterly, Mar, 2025, 97.165),
        (Quarterly, Jun, 2025, 97.175),
    ];
    let fixings = FixingHistory::new();
    let fixing_dates = [18, 20, 21, 24, 25, 26, 27].map(|d| (date(d, Jun, 2024), 0.02));
    add_fixings(&fixings, &fixing_dates);
    let curve = bootstrap(today, &quotes, &fixings);
    let future = OvernightIndexFuture::new(
        sofr(&fixings, Some(curve)),
        date(19, Jun, 2024),
        date(18, Sep, 2024),
    );
    let npv = future.npv(today).unwrap();
    assert!((npv - 97.220).abs() <= 1.0e-9, "price {npv}");
}

#[test]
fn test_compounded_rate_with_holiday_maturity() {
    let today = date(18, Month::June, 2024);
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.0, DayCounter::new(Actual360::new())).unwrap());
    let fixings = FixingHistory::new();
    let sofr = sofr(&fixings, Some(curve));
    let (previous_fixing, todays_fixing) = (0.03, 0.09);
    sofr.add_fixing(date(17, Month::June, 2024), previous_fixing, false)
        .unwrap();
    sofr.add_fixing(today, todays_fixing, false).unwrap();
    let value_date = date(17, Month::June, 2024);
    let maturity_date = date(19, Month::June, 2024); // Juneteenth
    let future = OvernightIndexFuture::new(Arc::clone(&sofr), value_date, maturity_date);
    let dc = sofr.day_counter();
    let compound_factor = (1.0 + previous_fixing * dc.year_fraction(value_date, today))
        * (1.0 + todays_fixing * dc.year_fraction(today, maturity_date));
    let expected_rate = (compound_factor - 1.0) / dc.year_fraction(value_date, maturity_date);
    let expected_price = 100.0 * (1.0 - expected_rate);
    let npv = future.npv(today).unwrap();
    assert!(
        (npv - expected_price).abs() <= 1.0e-12,
        "{npv} vs {expected_price}"
    );
}

#[test]
fn test_pillar_dates() {
    let today = date(15, Month::March, 2024);
    let price = quote(99.0);
    let index = sofr(&FixingHistory::new(), None);
    let value_date = date(20, Month::March, 2024);
    let maturity_date = date(20, Month::June, 2024);
    let helper = |pillar, custom| {
        OvernightIndexFutureRateHelper::new(
            Arc::clone(&price),
            OvernightIndexFuture::new(Arc::clone(&index), value_date, maturity_date),
            pillar,
            custom,
            today,
        )
    };
    // default pillar (last relevant date)
    let h1 = helper(PillarChoice::LastRelevantDate, None).unwrap();
    assert_eq!(h1.pillar_date(), maturity_date);
    let h2 = helper(PillarChoice::MaturityDate, None).unwrap();
    assert_eq!(h2.pillar_date(), maturity_date);
    let custom = date(20, Month::April, 2024);
    let h3 = helper(PillarChoice::CustomDate, Some(custom)).unwrap();
    assert_eq!(h3.pillar_date(), custom);
    // after maturity
    let err = helper(PillarChoice::CustomDate, Some(date(20, Month::July, 2024)))
        .unwrap_err()
        .to_string();
    assert!(err.contains("after end of reference period"), "{err}");
    // SOFR helper with a custom pillar
    let sofr_custom = date(15, Month::July, 2024);
    let sh = OvernightIndexFutureRateHelper::sofr(
        Arc::clone(&price),
        Month::June,
        2024,
        Frequency::Quarterly,
        Arc::clone(&index),
        None,
        PillarChoice::CustomDate,
        Some(sofr_custom),
        today,
    )
    .unwrap();
    assert_eq!(sh.pillar_date(), sofr_custom);
}

#[test]
fn test_helper_future() {
    let today = date(26, Month::October, 2018);
    let helper = OvernightIndexFutureRateHelper::sofr(
        quote(97.8175),
        Month::October,
        2018,
        Frequency::Monthly,
        sofr(&FixingHistory::new(), None),
        None,
        PillarChoice::LastRelevantDate,
        None,
        today,
    )
    .unwrap();
    let future = helper.future();
    assert_eq!(future.value_date(), date(1, Month::October, 2018));
    assert_eq!(future.maturity_date(), date(1, Month::November, 2018));
    assert_eq!(future.value_date(), helper.earliest_date());
    assert_eq!(future.overnight_index().name(), Sofr::new().name());
}

// ---------------------------------------------------------------------------
// Rust-only checks of the rate conventions.

/// SOFR fixings of `rate` on every SOFR business day in `[from, to]`.
fn fill_fixings(index: &OvernightIndex, from: Date, to: Date, rate: Real) {
    let calendar = index.fixing_calendar();
    let mut d = from;
    while d <= to {
        if calendar.is_business_day(d) {
            index.add_fixing(d, rate, true).unwrap();
        }
        d += 1;
    }
}

fn zero_curve(today: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, DayCounter::new(Actual360::new())).unwrap())
}

#[test]
fn test_averaged_rate_over_a_weekend_bounded_month() {
    use Month::{February as Feb, January as Jan, March as Mar};
    // February 2026 starts on a Sunday (fixed by Friday 30 January) and
    // ends on a Saturday (Friday 27 February's fixing accrues to Sunday
    // 1 March, the maturity)
    let fixings = FixingHistory::new();
    let today = date(18, Feb, 2026);
    let index = sofr(&fixings, Some(zero_curve(today, 0.0)));
    fill_fixings(&index, date(30, Jan, 2026), date(27, Feb, 2026), 0.03);
    index.add_fixing(date(30, Jan, 2026), 0.05, true).unwrap();
    index.add_fixing(date(27, Feb, 2026), 0.07, true).unwrap();
    let future =
        OvernightIndexFuture::sofr(Arc::clone(&index), Feb, 2026, Frequency::Monthly).unwrap();
    assert_eq!(future.maturity_date(), date(1, Mar, 2026));
    // all fixings known: 1 day at 5%, 2 at 7%, 25 at 3% (Actual/360 cancels)
    let rate = future.rate(date(10, Mar, 2026)).unwrap();
    let expected = (0.05 + 2.0 * 0.07 + 25.0 * 0.03) / 28.0;
    assert!((rate - expected).abs() < 1.0e-15, "{rate} vs {expected}");
    // from the 18th: today's fixing is used, then the zero curve's forwards
    let rate = future.rate(today).unwrap();
    let expected = (0.05 + 17.0 * 0.03) / 28.0;
    assert!((rate - expected).abs() < 1.0e-15, "{rate} vs {expected}");
}

#[test]
fn test_compounded_rate_ignores_todays_fixing_on_the_value_date() {
    // as in C++, fixings are read only once today is past the value date
    let today = date(17, Month::June, 2024);
    let fixings = FixingHistory::new();
    let index = sofr(&fixings, Some(zero_curve(today, 0.0)));
    index.add_fixing(today, 0.09, false).unwrap();
    let future = OvernightIndexFuture::new(index, today, date(17, Month::September, 2024));
    assert!(future.rate(today).unwrap().abs() < 1.0e-15);
}

#[test]
fn test_compounded_rate_needs_fixings_up_to_a_weekend_today() {
    // Saturday 22 June: Friday's fixing is needed, not forecast
    let fixings = FixingHistory::new();
    let today = date(22, Month::June, 2024);
    let index = sofr(&fixings, Some(zero_curve(today, 0.0)));
    fill_fixings(
        &index,
        date(17, Month::June, 2024),
        date(20, Month::June, 2024),
        0.03,
    );
    let future = OvernightIndexFuture::new(
        Arc::clone(&index),
        date(17, Month::June, 2024),
        date(17, Month::September, 2024),
    );
    let err = future.rate(today).unwrap_err().to_string();
    assert!(err.contains("missing rate on"), "{err}");
}

#[test]
fn test_compounded_rate_with_holiday_before_maturity() {
    // today's fixing accrues over Juneteenth to the maturity, so nothing
    // is left to the (non-flat-zero) curve
    let today = date(18, Month::June, 2024);
    let fixings = FixingHistory::new();
    let index = sofr(&fixings, Some(zero_curve(today, 0.05)));
    index
        .add_fixing(date(17, Month::June, 2024), 0.03, false)
        .unwrap();
    index.add_fixing(today, 0.09, false).unwrap();
    let (value_date, maturity_date) = (date(17, Month::June, 2024), date(20, Month::June, 2024));
    let future = OvernightIndexFuture::new(Arc::clone(&index), value_date, maturity_date);
    let dc = index.day_counter();
    let expected = ((1.0 + 0.03 * dc.year_fraction(value_date, today))
        * (1.0 + 0.09 * dc.year_fraction(today, maturity_date))
        - 1.0)
        / dc.year_fraction(value_date, maturity_date);
    let rate = future.rate(today).unwrap();
    assert!((rate - expected).abs() < 1.0e-15, "{rate} vs {expected}");
}

#[test]
fn test_future_conventions() {
    use rustingale_indexes::RateAveragingType;
    use rustingale_instruments::Instrument;
    let index = sofr(&FixingHistory::new(), None);
    let monthly =
        OvernightIndexFuture::sofr(Arc::clone(&index), Month::May, 2024, Frequency::Monthly)
            .unwrap();
    assert_eq!(monthly.averaging_method(), RateAveragingType::Simple);
    let quarterly =
        OvernightIndexFuture::sofr(Arc::clone(&index), Month::June, 2024, Frequency::Quarterly)
            .unwrap();
    assert_eq!(quarterly.averaging_method(), RateAveragingType::Compound);
    let err = OvernightIndexFuture::sofr(index, Month::June, 2024, Frequency::Annual)
        .unwrap_err()
        .to_string();
    assert!(err.contains("only monthly and quarterly"), "{err}");
    // expired on its maturity date
    let maturity = monthly.maturity_date();
    assert!(!monthly.is_expired(maturity - 1).unwrap());
    assert!(monthly.is_expired(maturity).unwrap());
    // a custom pillar before the reference period
    let err = OvernightIndexFutureRateHelper::new(
        quote(99.0),
        monthly,
        PillarChoice::CustomDate,
        Some(date(30, Month::April, 2024)),
        date(1, Month::April, 2024),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("before start of reference period"), "{err}");
}
