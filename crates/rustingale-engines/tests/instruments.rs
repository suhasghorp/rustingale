//! Port of QuantLib `test-suite/instruments.cpp`.
//!
//! C++ checks that instruments notify their observers when a quote changes or a
//! handle is relinked, and that a frozen instrument does not. Instruments here
//! are immutable values with no observers, no cache and nothing to freeze, so
//! those checks are out of scope by design; the values they rely on are
//! checked instead. Moving the global evaluation date is a market (and engine)
//! built on the new date. `Date::todaysDate()` is replaced by a fixed date.

use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::AnalyticEuropeanEngine;
use rustingale_instruments::{
    CompositeInstrument, EnginePriced, Instrument, Priced, Stock, VanillaOption,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Month};

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

/// Black-Scholes-Merton market on `evaluation_date` (C++ `flatRate`/`flatVol`
/// curves follow the evaluation date).
fn process(
    evaluation_date: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
) -> Arc<GeneralizedBlackScholesProcess> {
    let dc = DayCounter::new(Actual360::new());
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(evaluation_date, q, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(evaluation_date, r, dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                evaluation_date,
                Calendar::new(NullCalendar::new()),
                v,
                dc,
            )),
        )
        .unwrap(),
    )
}

/// `testObservable`'s values: a stock is worth its quote, a stock on another
/// quote (C++ relinks the handle) is worth that one, and it never expires. The
/// notification and freeze/unfreeze checks are `[-]` by design.
#[test]
#[expect(clippy::approx_constant, reason = "C++'s quote values")]
fn test_observable() {
    let stock = Stock::new(SimpleQuote::new(0.0).into_arc());
    assert_eq!(stock.npv().unwrap(), 0.0);

    // C++ me1->setValue(3.14)
    let stock = Stock::new(SimpleQuote::new(3.14).into_arc());
    assert_eq!(stock.npv().unwrap(), 3.14);

    // C++ h.linkTo(me2), then me2->setValue(2.71)
    let relinked = Stock::new(SimpleQuote::new(0.0).into_arc());
    assert_eq!(relinked.npv().unwrap(), 0.0);
    let relinked = Stock::new(SimpleQuote::new(2.71).into_arc());
    assert_eq!(relinked.npv().unwrap(), 2.71);

    assert!(!Instrument::is_expired(&relinked, today() + 10_000).unwrap());
    assert!(Stock::new(SimpleQuote::empty().into_arc()).npv().is_err());
}

#[test]
fn test_composite_when_shifting_dates() {
    let today = today();
    let option =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 100.0), today + 30);
    let composite_on = |evaluation_date: Date| {
        let engine = AnalyticEuropeanEngine::new(process(evaluation_date, 100.0, 0.0, 0.01, 0.1));
        CompositeInstrument::new().add(Arc::new(EnginePriced::new(option.clone(), engine)), 1.0)
    };

    let later = today + 45;
    let composite = composite_on(later);
    assert!(
        composite.is_expired(later).unwrap(),
        "composite didn't detect expiration"
    );
    assert_eq!(
        composite.npv().unwrap(),
        0.0,
        "composite didn't return a null NPV"
    );

    let composite = composite_on(today);
    assert!(
        !composite.is_expired(today).unwrap(),
        "composite didn't detect aliveness"
    );
    assert_ne!(
        composite.npv().unwrap(),
        0.0,
        "composite didn't recalculate"
    );
}

/// Rust-only: the composite is the multiplier-weighted sum of its components,
/// alive while any component is, and nests.
#[test]
fn test_composite_weighted_sum() {
    let today = today();
    let engine = AnalyticEuropeanEngine::new(process(today, 100.0, 0.0, 0.01, 0.1));
    let call = Arc::new(EnginePriced::new(
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 100.0), today + 30),
        engine.clone(),
    ));
    let put = Arc::new(EnginePriced::new(
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Put, 100.0), today + 90),
        engine,
    ));
    let stock = Arc::new(Stock::new(SimpleQuote::new(100.0).into_arc()));
    let (c, p) = (call.npv().unwrap(), put.npv().unwrap());

    let composite = CompositeInstrument::new()
        .add(call.clone(), 2.0)
        .subtract(put.clone(), 0.5)
        .add(stock, 1.0);
    let expected = 2.0 * c - 0.5 * p + 100.0;
    assert!((composite.npv().unwrap() - expected).abs() < 1e-12);

    let options = CompositeInstrument::new().add(call, 1.0).add(put, 1.0);
    // the put outlives the call
    assert!(!options.is_expired(today + 60).unwrap());
    assert!(options.is_expired(today + 91).unwrap());
    // an option expiring on the evaluation date is alive
    assert!(!options.is_expired(today + 90).unwrap());

    let nested = CompositeInstrument::new().add(Arc::new(options), 3.0);
    assert!((nested.npv().unwrap() - 3.0 * (c + p)).abs() < 1e-12);
    assert_eq!(CompositeInstrument::new().npv().unwrap(), 0.0);
}
