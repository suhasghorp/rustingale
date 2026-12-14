//! Regression tests for Layer 4 fixes in `rustingale-engines`.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, PlainVanillaPayoff, SimpleQuote};
use rustingale_engines::historical_forward_rates::HistoricalForwardRatesTerms;
use rustingale_engines::{
    AnalyticEuropeanEngine, AnalyticPdfHestonEngine, IntegralEngine, OisRateHelperTerms,
};
use rustingale_indexes::Euribor6M;
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_models::HestonModel;
use rustingale_termstructures::{BlackConstantVol, FlatForward};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeUnit};

#[test]
fn integral_engine_handles_zero_variance_without_nan() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let expiry = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let spot = Arc::new(SimpleQuote::new(110.0));
    let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.05, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.0, dc.clone()).unwrap());
    let vol = Arc::new(BlackConstantVol::new(
        ref_date,
        NullCalendar::new().into(),
        0.0,
        dc,
    ));
    let process = Arc::new(GeneralizedBlackScholesProcess::new(spot, q_ts, r_ts, vol));
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Call, 100.0),
        Exercise::european(expiry),
    );
    let results = IntegralEngine::new(process).calculate(&option).unwrap();
    let df = (-0.05_f64).exp();
    let expected = df * (110.0 / df - 100.0);
    assert!(results.value.is_finite());
    assert!((results.value - expected).abs() < 1e-10);
}

#[test]
fn analytic_european_engine_at_zero_tte_returns_finite_volatility() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let spot = Arc::new(SimpleQuote::new(105.0));
    let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.04, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.01, dc.clone()).unwrap());
    let vol = Arc::new(BlackConstantVol::new(
        ref_date,
        NullCalendar::new().into(),
        0.25,
        dc,
    ));
    let process = Arc::new(GeneralizedBlackScholesProcess::new(spot, q_ts, r_ts, vol));
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Call, 100.0),
        Exercise::european(ref_date),
    );
    let results = AnalyticEuropeanEngine::new(process)
        .calculate(&option)
        .unwrap();
    let vol_res = results.additional_results["volatility"];
    assert!(vol_res.is_finite(), "expected finite volatility, got {vol_res}");
}

#[test]
fn analytic_pdf_heston_cdf_rejects_non_positive_spot() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.01, dc).unwrap());
    let spot = Arc::new(SimpleQuote::new(100.0));
    let process = Arc::new(HestonProcess::new(
        r_ts, q_ts, spot, 0.04, 1.5, 0.04, 0.3, -0.5,
    ));
    let model = Arc::new(RwLock::new(HestonModel::new(process).unwrap()));
    let engine = AnalyticPdfHestonEngine::new(model, 1e-6);

    assert!(engine.cdf(0.0, 1.0).is_err());
    assert!(engine.cdf(-10.0, 1.0).is_err());
    assert!(engine.cdf(f64::NAN, 1.0).is_err());
}

#[test]
fn rate_helper_and_forward_analysis_terms_implement_debug() {
    let ois_terms = OisRateHelperTerms::tenor(None, Period::new(1, TimeUnit::Years));
    assert!(format!("{ois_terms:?}").contains("OisRateHelperTerms"));

    let d1 = Date::new(15, Month::January, 2024).unwrap();
    let d2 = Date::new(15, Month::January, 2025).unwrap();
    let fwd_terms = HistoricalForwardRatesTerms {
        start_date: d1,
        end_date: d2,
        step: Period::new(1, TimeUnit::Months),
        forward_index: Arc::new(Euribor6M::new()),
        initial_gap: Period::new(3, TimeUnit::Months),
        horizon: Period::new(1, TimeUnit::Years),
        ibor_indexes: Vec::new(),
        swap_indexes: Vec::new(),
        curve_day_counter: DayCounter::new(Actual365Fixed::new()),
        curve_accuracy: 1e-10,
    };
    assert!(format!("{fwd_terms:?}").contains("HistoricalForwardRatesTerms"));
}
