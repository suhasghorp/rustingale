//! Full port of QuantLib C++ `test-suite/equityindex.cpp` (all 12 test cases).

use rustingale_core::{Compounding, Quote, Rate, SimpleQuote};
use rustingale_currencies::EURCurrency;
use rustingale_indexes::{EquityIndex, FixingHistory, Index};
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, Month};
use std::sync::Arc;

struct CommonVars {
    today: Date,
    calendar: Calendar,
    #[allow(dead_code)]
    day_count: DayCounter,
    equity_index: EquityIndex,
    interest_curve: Arc<dyn YieldTermStructure>,
    dividend_curve: Arc<dyn YieldTermStructure>,
    spot_quote: Arc<dyn Quote>,
}

fn flat_rate(today: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::new(today, rate, dc, Compounding::Continuous, Frequency::Annual).unwrap())
}

impl CommonVars {
    fn new(add_todays_fixing: bool) -> Self {
        let calendar: Calendar = Target::new().into();
        let day_count: DayCounter = Actual365Fixed::new().into();
        let today = calendar.adjust(
            Date::new(27, Month::January, 2023).unwrap(),
            rustingale_time::BusinessDayConvention::Following,
        );

        let interest_curve = flat_rate(today, 0.03, day_count.clone());
        let dividend_curve = flat_rate(today, 0.01, day_count.clone());
        let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(8700.0));

        let equity_index = EquityIndex::with_curves(
            "eqIndex",
            calendar.clone(),
            EURCurrency::new(),
            Some(interest_curve.clone()),
            Some(dividend_curve.clone()),
            Some(spot_quote.clone()),
        );

        if add_todays_fixing {
            equity_index.add_fixing(today, 8690.0, false).unwrap();
        }

        Self {
            today,
            calendar,
            day_count,
            equity_index,
            interest_curve,
            dividend_curve,
            spot_quote,
        }
    }
}

#[test]
fn test_todays_fixing() {
    let vars = CommonVars::new(true);
    let tolerance = 1.0e-8;

    let historical_index = 8690.0;
    let todays_fixing = vars
        .equity_index
        .fixing(vars.today, vars.today, false)
        .unwrap();
    assert!(
        (todays_fixing - historical_index).abs() <= tolerance,
        "actual={todays_fixing}, expected={historical_index}"
    );

    let spot = 8700.0;
    let forecasted_fixing = vars
        .equity_index
        .fixing(vars.today, vars.today, true)
        .unwrap();
    assert!(
        (forecasted_fixing - spot).abs() <= tolerance,
        "actual={forecasted_fixing}, expected={spot}"
    );
}

#[test]
fn test_todays_fixing_with_spot_as_proxy() {
    let vars = CommonVars::new(false);
    let tolerance = 1.0e-8;

    let spot = 8700.0;
    let fixing = vars
        .equity_index
        .fixing(vars.today, vars.today, false)
        .unwrap();
    assert!(
        (fixing - spot).abs() <= tolerance,
        "actual={fixing}, expected={spot}"
    );
}

#[test]
fn test_fixing_forecast() {
    let vars = CommonVars::new(true);
    let tolerance = 1.0e-8;

    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();
    let forecast = vars
        .equity_index
        .fixing(forecasted_date, vars.today, false)
        .unwrap();
    let expected_forecast = vars.spot_quote.value().unwrap()
        * vars
            .dividend_curve
            .discount(forecasted_date, false)
            .unwrap()
        / vars
            .interest_curve
            .discount(forecasted_date, false)
            .unwrap();

    assert!(
        (forecast - expected_forecast).abs() <= tolerance,
        "actual={forecast}, expected={expected_forecast}"
    );
}

#[test]
fn test_fixing_forecast_without_dividend() {
    let vars = CommonVars::new(true);
    let tolerance = 1.0e-8;

    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();
    let equity_index_ex_div = vars.equity_index.clone_with(
        Some(vars.interest_curve.clone()),
        None,
        Some(vars.spot_quote.clone()),
    );

    let forecast = equity_index_ex_div
        .fixing(forecasted_date, vars.today, false)
        .unwrap();
    let expected_forecast = vars.spot_quote.value().unwrap()
        / vars
            .interest_curve
            .discount(forecasted_date, false)
            .unwrap();

    assert!(
        (forecast - expected_forecast).abs() <= tolerance,
        "actual={forecast}, expected={expected_forecast}"
    );
}

#[test]
fn test_fixing_forecast_without_spot() {
    let vars = CommonVars::new(true);
    let tolerance = 1.0e-8;

    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();
    let equity_index_ex_spot = vars.equity_index.clone_with(
        Some(vars.interest_curve.clone()),
        Some(vars.dividend_curve.clone()),
        None,
    );

    let forecast = equity_index_ex_spot
        .fixing(forecasted_date, vars.today, false)
        .unwrap();
    let expected_forecast = equity_index_ex_spot
        .past_fixing(vars.today)
        .unwrap()
        .unwrap()
        * vars
            .dividend_curve
            .discount(forecasted_date, false)
            .unwrap()
        / vars
            .interest_curve
            .discount(forecasted_date, false)
            .unwrap();

    assert!(
        (forecast - expected_forecast).abs() <= tolerance,
        "actual={forecast}, expected={expected_forecast}"
    );
}

#[test]
fn test_fixing_forecast_without_spot_and_historical_fixing() {
    let vars = CommonVars::new(false);
    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();

    let equity_index_ex_spot =
        vars.equity_index
            .clone_with(Some(vars.interest_curve), Some(vars.dividend_curve), None);

    let err = equity_index_ex_spot
        .fixing(forecasted_date, vars.today, false)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Cannot forecast equity index, missing both spot and historical index"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_spot_change() {
    let vars = CommonVars::new(true);
    let tolerance = 1.0e-8;

    let new_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(9000.0));
    let updated = vars.equity_index.clone().with_spot(Some(new_spot.clone()));
    assert!(
        (new_spot.value().unwrap() - updated.spot().unwrap().value().unwrap()).abs() <= tolerance
    );

    let restored = updated.with_spot(Some(vars.spot_quote.clone()));
    assert!(
        (vars.spot_quote.value().unwrap() - restored.spot().unwrap().value().unwrap()).abs()
            <= tolerance
    );
}

#[test]
fn test_error_when_invalid_fixing_date() {
    let vars = CommonVars::new(true);

    let err = vars
        .equity_index
        .fixing(
            Date::new(1, Month::January, 2023).unwrap(),
            vars.today,
            false,
        )
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Fixing date January 1st, 2023 is not valid"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_fixing_missing() {
    let vars = CommonVars::new(true);

    let err = vars
        .equity_index
        .fixing(
            Date::new(2, Month::January, 2023).unwrap(),
            vars.today,
            false,
        )
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Missing eqIndex fixing for January 2nd, 2023"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_interest_handle_missing() {
    let vars = CommonVars::new(true);
    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();

    let equity_index_ex_div = vars.equity_index.clone_with(None, None, None);
    let err = equity_index_ex_div
        .fixing(forecasted_date, vars.today, false)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("null interest rate term structure set to this instance of eqIndex"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_fixing_observability() {
    // In Rustingale's explicit-context architecture without Observer graphs,
    // shared FixingHistory propagates added fixings immediately across instances.
    let vars = CommonVars::new(true);
    let history = FixingHistory::new();

    let i1 = EquityIndex::new(
        "observableEquityIndex",
        vars.calendar.clone(),
        EURCurrency::new(),
    )
    .with_fixing_history(history.clone());

    let i2 = EquityIndex::new("observableEquityIndex", vars.calendar, EURCurrency::new())
        .with_fixing_history(history);

    i2.add_fixing(vars.today, 100.0, false).unwrap();
    assert!(i1.has_historical_fixing(vars.today));
    assert_eq!(i1.past_fixing(vars.today).unwrap(), Some(100.0));
}

#[test]
fn test_no_error_if_today_is_not_business_day() {
    let vars = CommonVars::new(true);

    let today = Date::new(28, Month::January, 2023).unwrap();
    let forecasted_date = Date::new(20, Month::May, 2030).unwrap();

    let equity_index_ex_spot =
        vars.equity_index
            .clone_with(Some(vars.interest_curve), Some(vars.dividend_curve), None);

    assert!(
        equity_index_ex_spot
            .fixing(forecasted_date, today, false)
            .is_ok()
    );
    assert!(
        vars.equity_index
            .fixing(forecasted_date, today, false)
            .is_ok()
    );
}
