//! Port of QuantLib `test-suite/chooseroption.cpp`: the analytic simple and
//! complex chooser engines against Haug's examples.
//!
//! C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::{Real, SimpleQuote};
use rustingale_engines::{AnalyticComplexChooserEngine, AnalyticSimpleChooserEngine};
use rustingale_instruments::{
    ComplexChooserOption, Instrument, OptionResults, PricingEngine, SimpleChooserOption,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// Flat Black-Scholes-Merton market on `today`: the curves on `curve_dc`,
/// the volatility on `vol_dc`.
fn process_with(
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    curve_dc: &DayCounter,
    vol_dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today(), q, curve_dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today(), r, curve_dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                v,
                vol_dc.clone(),
            )),
        )
        .unwrap(),
    )
}

/// Flat market, everything on Actual/360.
fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process_with(s, q, r, v, &a360(), &a360())
}

fn european(days: i32) -> Exercise {
    Exercise::european(today() + days)
}

/// Haug, *Complete Guide to Option Pricing Formulas*, pp. 39-40: spot 50,
/// strike 50, no dividends, r 8%, vol 25%, chosen in 90 days, expiring in
/// 180; 6.1071 to 3e-5.
#[test]
fn test_analytic_simple_chooser_engine() {
    let option = SimpleChooserOption::new(today() + 90, 50.0, european(180)).unwrap();
    let calculated = AnalyticSimpleChooserEngine::new(process(50.0, 0.0, 0.08, 0.25))
        .calculate(&option)
        .unwrap()
        .value;
    let expected = 6.1071;
    assert!(
        (calculated - expected).abs() <= 3e-5,
        "{calculated} vs {expected}"
    );
}

/// Haug's complex chooser example: spot 50, call strike 55, put strike 48,
/// q 5%, r 10%, vol 35%, chosen in 90 days, the call expiring 180 days
/// later and the put 210 days later; 6.0508 to 1e-4.
#[test]
fn test_analytic_complex_chooser_engine() {
    let choosing_date = today() + 90;
    let option = ComplexChooserOption::new(
        choosing_date,
        55.0,
        48.0,
        Exercise::european(choosing_date + 180),
        Exercise::european(choosing_date + 210),
    )
    .unwrap();
    let calculated = AnalyticComplexChooserEngine::new(process(50.0, 0.05, 0.10, 0.35))
        .calculate(&option)
        .unwrap()
        .value;
    let expected = 6.0508;
    assert!(
        (calculated - expected).abs() <= 1e-4,
        "{calculated} vs {expected}"
    );
}

/// Against QuantLib 1.44 itself: a small C++ program on this file's market
/// (8 Dec 2026, Actual/360) priced both engines with dividends, strikes on
/// either side of the spot, zero rates, and a complex chooser whose put
/// expires before its call. To 1e-12.
#[test]
fn chooser_against_cpp() {
    // (s, strike, q, r, v, choosing days, maturity days, value)
    #[rustfmt::skip]
    let simple = [
        (50.0, 50.0, 0.0, 0.08, 0.25, 90, 180, 6.1070774981623366),
        (100.0, 95.0, 0.03, 0.05, 0.2, 30, 360, 11.552733187747648),
        (100.0, 110.0, 0.06, 0.02, 0.35, 200, 400, 27.636170123943394),
        (80.0, 100.0, 0.0, 0.0, 0.3, 1, 90, 20.403599347846367),
    ];
    for (s, strike, q, r, v, choosing, maturity, expected) in simple {
        let option =
            SimpleChooserOption::new(today() + choosing, strike, european(maturity)).unwrap();
        let calculated = AnalyticSimpleChooserEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-12,
            "simple {s} {strike}: {calculated} vs {expected}"
        );
    }
    // (s, call strike, put strike, q, r, v, choosing, call days, put days, value)
    #[rustfmt::skip]
    let complex = [
        (50.0, 55.0, 48.0, 0.05, 0.10, 0.35, 90, 270, 300, 6.0507858783862556),
        (100.0, 105.0, 95.0, 0.02, 0.05, 0.25, 60, 360, 300, 9.8340539782074003),
        (100.0, 90.0, 110.0, 0.04, 0.01, 0.3, 120, 400, 500, 26.219079482535186),
        (80.0, 85.0, 75.0, 0.0, 0.06, 0.2, 30, 200, 180, 3.7292637110751841),
    ];
    for (s, strike_call, strike_put, q, r, v, choosing, call, put, expected) in complex {
        let option = ComplexChooserOption::new(
            today() + choosing,
            strike_call,
            strike_put,
            european(call),
            european(put),
        )
        .unwrap();
        let calculated = AnalyticComplexChooserEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-12,
            "complex {s} {strike_call} {strike_put}: {calculated} vs {expected}"
        );
    }
}

/// Sloped zero curves (r from 3% to 6%, q from 1% to 3% over two years):
/// the engines read the rates at different times, which flat curves hide.
/// Against QuantLib 1.44 to 1e-12.
#[test]
fn chooser_on_sloped_curves_against_cpp() {
    let curve = |rates: [Real; 4]| {
        let dates = [0, 180, 360, 720].map(|d| today() + d).to_vec();
        Arc::new(ZeroCurve::new(dates, rates.to_vec(), a360()).unwrap())
    };
    let process = |s: Real, v: Real| {
        Arc::new(
            GeneralizedBlackScholesProcess::with_constant_vol(
                SimpleQuote::new(s).into_arc(),
                curve([0.01, 0.015, 0.02, 0.03]),
                curve([0.03, 0.04, 0.05, 0.06]),
                Arc::new(BlackConstantVol::new(
                    today(),
                    Calendar::new(NullCalendar::new()),
                    v,
                    a360(),
                )),
            )
            .unwrap(),
        )
    };
    // (s, call strike, put strike, v, choosing, call days, put days, value)
    #[rustfmt::skip]
    let complex = [
        (50.0, 55.0, 48.0, 0.35, 90, 270, 300, 6.219937247505861),
        (100.0, 105.0, 95.0, 0.25, 150, 450, 600, 12.373050128339049),
    ];
    for (s, strike_call, strike_put, v, choosing, call, put, expected) in complex {
        let option = ComplexChooserOption::new(
            today() + choosing,
            strike_call,
            strike_put,
            european(call),
            european(put),
        )
        .unwrap();
        let calculated = AnalyticComplexChooserEngine::new(process(s, v))
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-12,
            "complex {s}: {calculated} vs {expected}"
        );
    }
    let option = SimpleChooserOption::new(today() + 100, 95.0, european(500)).unwrap();
    let calculated = AnalyticSimpleChooserEngine::new(process(100.0, 0.3))
        .calculate(&option)
        .unwrap()
        .value;
    let expected = 20.212901457656208;
    assert!(
        (calculated - expected).abs() <= 1e-12,
        "simple: {calculated} vs {expected}"
    );
}

/// The constructors check the choosing date against the exercise dates.
#[test]
fn construction_errors() {
    let err = |result: rustingale_core::Result<()>| result.unwrap_err().to_string();
    assert!(
        err(SimpleChooserOption::new(today() + 180, 50.0, european(180)).map(drop))
            .contains("later than or equal to maturity")
    );
    assert!(SimpleChooserOption::new(today() + 179, 50.0, european(180)).is_ok());
    let complex = |choosing: i32, call: i32, put: i32| {
        ComplexChooserOption::new(
            today() + choosing,
            55.0,
            48.0,
            european(call),
            european(put),
        )
        .map(drop)
    };
    assert!(err(complex(180, 180, 200)).contains("Call maturity"));
    assert!(err(complex(180, 200, 180)).contains("Put maturity"));
    assert!(complex(179, 180, 180).is_ok());
}

/// Expired options are worth nothing; a complex chooser expires with the
/// later of its call and put.
#[test]
fn expired_options() {
    let process = process(50.0, 0.05, 0.10, 0.35);
    let simple = SimpleChooserOption::new(today() - 20, 50.0, european(-1)).unwrap();
    assert!(simple.is_expired(today()).unwrap());
    assert!(!simple.is_expired(today() - 1).unwrap());
    let results = AnalyticSimpleChooserEngine::new(Arc::clone(&process))
        .calculate(&simple)
        .unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));

    let complex = |call: i32, put: i32| {
        ComplexChooserOption::new(today() - 20, 55.0, 48.0, european(call), european(put)).unwrap()
    };
    for (call, put) in [(-1, 0), (0, -1)] {
        assert!(!complex(call, put).is_expired(today()).unwrap());
    }
    let expired = complex(-1, -2);
    assert!(expired.is_expired(today()).unwrap());
    let results = AnalyticComplexChooserEngine::new(process)
        .calculate(&expired)
        .unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
}

/// The engines' errors: different day counters (simple), a choosing date
/// not after today, a zero spot or strike, a zero volatility.
#[test]
fn engine_errors() {
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    let a365 = DayCounter::new(Actual365Fixed::new());
    let simple = |choosing: i32, strike: Real| {
        SimpleChooserOption::new(today() + choosing, strike, european(180)).unwrap()
    };
    let engine = |process| AnalyticSimpleChooserEngine::new(process);
    assert!(
        err(engine(process_with(50.0, 0.0, 0.08, 0.25, &a365, &a360()))
            .calculate(&simple(90, 50.0)))
        .contains("Risk-free rate and volatility")
    );
    let mixed_curves = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(50.0).into_arc(),
            Arc::new(FlatForward::continuous(today(), 0.0, a365).unwrap()),
            Arc::new(FlatForward::continuous(today(), 0.08, a360()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                0.25,
                a360(),
            )),
        )
        .unwrap(),
    );
    assert!(
        err(engine(mixed_curves).calculate(&simple(90, 50.0)))
            .contains("Risk-free rate and dividend yield")
    );
    let market = process(50.0, 0.0, 0.08, 0.25);
    assert!(
        err(engine(Arc::clone(&market)).calculate(&simple(0, 50.0)))
            .contains("choosing date earlier than or equal to evaluation date")
    );
    // expiring today, chosen in the past: an error, not an expired option
    let chosen = SimpleChooserOption::new(today() - 10, 50.0, european(0)).unwrap();
    assert!(
        err(engine(Arc::clone(&market)).calculate(&chosen))
            .contains("choosing date earlier than or equal to evaluation date")
    );
    assert!(
        err(engine(Arc::clone(&market)).calculate(&simple(90, 0.0)))
            .contains("negative or null strike")
    );
    assert!(
        err(engine(process(0.0, 0.0, 0.08, 0.25)).calculate(&simple(90, 50.0)))
            .contains("negative or null spot")
    );
    assert!(
        err(engine(process(50.0, 0.0, 0.08, 0.0)).calculate(&simple(90, 50.0)))
            .contains("negative or null volatility")
    );

    let complex =
        ComplexChooserOption::new(today(), 55.0, 48.0, european(180), european(210)).unwrap();
    assert!(
        err(AnalyticComplexChooserEngine::new(Arc::clone(&market)).calculate(&complex))
            .contains("choosing date earlier than or equal to evaluation date")
    );
    // a complex chooser expiring today was chosen in the past: an error,
    // not an expired option
    let chosen =
        ComplexChooserOption::new(today() - 10, 55.0, 48.0, european(0), european(-5)).unwrap();
    assert!(
        err(AnalyticComplexChooserEngine::new(market).calculate(&chosen))
            .contains("choosing date earlier than or equal to evaluation date")
    );
}
