//! `testForwardValueQuoteAndImpliedStdevQuote` of QuantLib
//! `test-suite/quotes.cpp`, and cases for the quotes it leaves out, with
//! values from QuantLib 1.44. The rest of the file is in `rustingale-core`.
//!
//! C++ changes the quotes and checks that observers are notified; here each
//! value is checked on new quotes.

use std::sync::Arc;

use rustingale_core::{OptionType, Quote, SimpleQuote};
use rustingale_indexes::{Euribor, Euribor6M, ForwardValueQuote, Index, LastFixingQuote};
use rustingale_termstructures::black_formula::black_formula_implied_std_dev;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{EurodollarFuturesImpliedStdDevQuote, ImpliedStdDevQuote};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Month, Period, TimeUnit};

fn quote(value: f64) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} instead of {expected}"
    );
}

#[test]
fn test_forward_value_quote_and_implied_stdev_quote() {
    let today = Date::from_ymd(2026, Month::June, 15).unwrap();
    let tenor = Period::new(1, TimeUnit::Years);
    let fixing_date = Calendar::new(Target::new())
        .advance_period(today, tenor, BusinessDayConvention::Following, false)
        .unwrap();
    for rate in [0.05, 0.04] {
        let curve: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(
                today,
                rate,
                DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
            )
            .unwrap(),
        );
        let euribor = Euribor::with_forwarding(tenor, Some(curve))
            .unwrap()
            .into_ibor();
        let expected = euribor.fixing(fixing_date, today, true).unwrap();
        let forward = ForwardValueQuote::new(Arc::new(euribor), fixing_date, today);
        assert!(forward.is_valid());
        assert_close(forward.value().unwrap(), expected, 1.0e-15);
    }

    for (forward, price) in [(0.04, 0.02), (0.05, 0.02), (0.05, 0.03)] {
        let implied =
            ImpliedStdDevQuote::new(OptionType::Call, quote(forward), quote(price), 0.04, 0.15)
                .with_accuracy(1.0e-6);
        let expected = black_formula_implied_std_dev(
            OptionType::Call,
            0.04,
            forward,
            price,
            1.0,
            0.0,
            Some(0.15),
            1.0e-6,
            100,
        )
        .unwrap();
        assert_close(implied.value().unwrap(), expected, 1.0e-15);
    }
}

#[test]
fn forward_value_quote_is_invalid_without_a_curve() {
    let today = Date::from_ymd(2026, Month::June, 15).unwrap();
    let fixing_date = Date::from_ymd(2026, Month::December, 15).unwrap();
    let index = Arc::new(Euribor6M::new().into_ibor());
    let forward = ForwardValueQuote::new(index, fixing_date, today);
    assert!(!forward.is_valid());
    assert!(forward.value().is_err());
}

#[test]
fn implied_std_dev_matches_cpp() {
    let implied = |option_type, price| {
        ImpliedStdDevQuote::new(option_type, quote(0.05), quote(price), 0.04, 0.15)
            .value()
            .unwrap()
    };
    assert_close(
        implied(OptionType::Call, 0.012),
        0.317_153_692_245_483_4,
        1.0e-9,
    );
    assert_close(
        implied(OptionType::Put, 0.004),
        0.452_917_814_254_760_74,
        1.0e-9,
    );
    // less than the intrinsic value
    assert_close(implied(OptionType::Call, 0.005), 0.0, 0.0);

    let empty: Arc<dyn Quote> = Arc::new(SimpleQuote::empty());
    let missing = ImpliedStdDevQuote::new(OptionType::Call, quote(0.05), empty, 0.04, 0.15);
    assert!(!missing.is_valid());
    assert!(missing.value().is_err());
}

#[test]
fn eurodollar_implied_std_dev_matches_cpp() {
    let future = || quote(96.0);
    let implied = |call, put, strike| {
        EurodollarFuturesImpliedStdDevQuote::new(
            future(),
            Some(quote(call)),
            Some(quote(put)),
            strike,
        )
        .value()
        .unwrap()
    };
    assert_close(implied(0.9, 0.35, 95.5), 0.335_277_087_664_958_5, 1.0e-9);
    assert_close(implied(0.45, 0.9, 96.5), 0.452_718_973_159_790_04, 1.0e-9);

    // only the out-of-the-money option is needed
    let put_only = |strike| {
        EurodollarFuturesImpliedStdDevQuote::new(future(), None, Some(quote(0.35)), strike)
    };
    assert!(put_only(95.5).is_valid());
    assert!(!put_only(96.5).is_valid());
    assert!(put_only(96.5).value().is_err());
}

#[test]
fn last_fixing_quote_matches_cpp() {
    let june = |day| Date::from_ymd(2026, Month::June, day).unwrap();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(june(15), 0.03, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let index = Arc::new(Euribor6M::with_forwarding(Some(curve)).into_ibor());
    let last = LastFixingQuote::new(index.clone(), june(15));
    assert!(!last.is_valid());
    assert!(last.value().is_err());

    index.add_fixing(june(10), 0.0301, false).unwrap();
    index.add_fixing(june(12), 0.0302, false).unwrap();
    assert!(last.is_valid());
    assert_eq!(last.reference_date().unwrap(), june(12));
    assert_close(last.value().unwrap(), 0.0302, 0.0);

    // seen earlier, a later fixing is not known
    let earlier = LastFixingQuote::new(index, june(10));
    assert_eq!(earlier.reference_date().unwrap(), june(10));
    assert_close(earlier.value().unwrap(), 0.0301, 0.0);
}
