//! Regression tests for Layer 2 fixes in `rustingale-indexes`.

use rustingale_core::SimpleQuote;
use rustingale_currencies::EURCurrency;
use rustingale_indexes::{
    EquityIndex, Euribor6M, EuriborSwapIsdaFixA, FixingHistory, InterestRateIndex,
};
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};
use std::sync::Arc;

#[test]
fn fixing_history_add_fixings_is_atomic_and_reentrant_in_predicate() {
    let history = FixingHistory::new();
    let d1 = Date::new(15, Month::January, 2025).unwrap();
    let d2 = Date::new(16, Month::January, 2025).unwrap();
    let d3 = Date::new(17, Month::January, 2025).unwrap();

    history.add_fixing("Euribor6M", d1, 0.03, |_| true, false).unwrap();

    // Predicate reads `history` concurrently while validating -> must not deadlock.
    // Conflicting duplicate on d1 -> entire batch [d2, d1] must roll back (d2 must not be stored).
    let res = history.add_fixings(
        "euribor6m",
        &[d2, d1],
        &[0.031, 0.099],
        |d| history.has_historical_fixing("EURIBOR6M", d) || d == d2,
        false,
    );
    assert!(res.is_err());
    assert!(!history.has_historical_fixing("EURIBOR6M", d2));
    assert_eq!(history.history("EURIBOR6M").get(d1).copied(), Some(0.03));

    // Invalid date in batch -> entire batch rejected cleanly.
    let res_invalid = history.add_fixings(
        "EURIBOR6M",
        &[d2, d3],
        &[0.031, 0.032],
        |d| d != d3,
        false,
    );
    assert!(res_invalid.is_err());
    assert!(!history.has_historical_fixing("EURIBOR6M", d2));
}

#[test]
fn ibor_forecast_rejects_non_positive_spanning_time() {
    let eval_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, 0.03, dc).unwrap());
    let euribor = Euribor6M::with_forwarding(Some(curve)).into_ibor();

    let d1 = Date::new(17, Month::February, 2025).unwrap();
    let d2 = Date::new(18, Month::August, 2025).unwrap();
    assert!(euribor.forecast_fixing_for_dates(d1, d2, 0.0).is_err());
    assert!(euribor.forecast_fixing_for_dates(d1, d2, -0.25).is_err());
    assert!(euribor.forecast_fixing_for_dates(d1, d2, f64::NAN).is_err());
}

#[test]
fn equity_index_uses_spot_quote_without_historical_fixings() {
    let eval_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, 0.04, dc).unwrap());
    let spot = Arc::new(SimpleQuote::new(5_000.0));
    let eq = EquityIndex::with_curves(
        "SX5E",
        Target::new().into(),
        EURCurrency::new(),
        Some(curve),
        None,
        Some(spot),
    );
    let target = Date::new(15, Month::July, 2025).unwrap();
    let fwd = eq.forecast_fixing(target, eval_date).unwrap();
    assert!(fwd > 5_000.0);
}

#[test]
fn swap_index_maturity_date_matches_schedule_endpoints() {
    let swap_idx = EuriborSwapIsdaFixA::new(Period::new(5, TimeUnit::Years))
        .unwrap()
        .into_swap_index();
    let value_date = Date::new(17, Month::February, 2025).unwrap();
    let fix_date = swap_idx.fixing_date(value_date).unwrap();
    let (fixed_sched, float_sched) = swap_idx.fixed_and_floating_schedules(fix_date).unwrap();
    let pay_conv = swap_idx.ibor_index().business_day_convention();
    let expected = fixed_sched
        .calendar()
        .adjust(fixed_sched.end_date().unwrap(), pay_conv)
        .max(
            float_sched
                .calendar()
                .adjust(float_sched.end_date().unwrap(), pay_conv),
        );
    assert_eq!(swap_idx.maturity_date(value_date).unwrap(), expected);
}
