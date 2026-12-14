//! Port of QuantLib `test-suite/fxforward.cpp`.
//!
//! C++ relinks curve and quote handles to move the market; here a new
//! engine is built on the moved market. The evaluation date goes to the
//! engine and to `settlement_date`.

use std::sync::Arc;

use rustingale_core::{Quote, Real, SimpleQuote};
use rustingale_currencies::{Currency, SGDCurrency, USDCurrency};
use rustingale_engines::DiscountingFxForwardEngine;
use rustingale_instruments::{FxForward, FxForwardResults, Instrument, PricingEngine};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Month, Period, TimeUnit};

struct CommonVars {
    today: Date,
    maturity_date: Date,
    usd: Currency,
    sgd: Currency,
    usd_curve: Arc<dyn YieldTermStructure>,
    sgd_curve: Arc<dyn YieldTermStructure>,
    spot_fx: Arc<dyn Quote>,
}

fn flat_rate(today: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, DayCounter::new(Actual365Fixed::new())).unwrap())
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

impl CommonVars {
    fn new() -> Self {
        let today = Date::new(15, Month::March, 2024).unwrap();
        Self {
            today,
            maturity_date: today + Period::new(6, TimeUnit::Months),
            usd: USDCurrency::new(),
            sgd: SGDCurrency::new(),
            // USD discount rate: 5%
            usd_curve: flat_rate(today, 0.05),
            // SGD discount rate: 3.5%
            sgd_curve: flat_rate(today, 0.035),
            // spot: 1.35 SGD per USD
            spot_fx: quote(1.35),
        }
    }

    fn engine(&self) -> DiscountingFxForwardEngine {
        DiscountingFxForwardEngine::new(
            Arc::clone(&self.usd_curve),
            Arc::clone(&self.sgd_curve),
            Arc::clone(&self.spot_fx),
            self.today,
        )
    }

    fn forward(&self, pay_usd: bool) -> FxForward {
        FxForward::new(
            1_000_000.0,
            self.usd.clone(),
            1_350_000.0,
            self.sgd.clone(),
            self.maturity_date,
            pay_usd,
        )
        .unwrap()
    }
}

fn price(engine: &DiscountingFxForwardEngine, forward: &FxForward) -> FxForwardResults {
    engine.calculate(forward).unwrap()
}

fn check_close(x: Real, y: Real, percent: Real) {
    let diff = (x - y).abs();
    assert!(
        diff <= percent / 100.0 * x.abs() && diff <= percent / 100.0 * y.abs(),
        "{x} vs {y}"
    );
}

#[test]
fn test_fx_forward_construction() {
    let vars = CommonVars::new();
    // pay USD, receive SGD
    let fwd = vars.forward(true);
    assert_eq!(fwd.source_nominal(), 1_000_000.0);
    assert_eq!(fwd.target_nominal(), 1_350_000.0);
    assert_eq!(fwd.source_currency(), &vars.usd);
    assert_eq!(fwd.target_currency(), &vars.sgd);
    assert_eq!(fwd.maturity_date(), vars.maturity_date);
    assert!(fwd.pay_source_currency());
    assert!(!fwd.is_expired(vars.today).unwrap());
}

#[test]
fn test_fx_forward_construction_with_rate() {
    let vars = CommonVars::new();
    let fwd = FxForward::from_rate(
        1_000_000.0,
        vars.usd.clone(),
        vars.sgd.clone(),
        1.36,
        vars.maturity_date,
        true,
    )
    .unwrap();
    assert_eq!(fwd.source_nominal(), 1_000_000.0);
    check_close(fwd.target_nominal(), 1_000_000.0 * 1.36, 1.0e-4);
    assert_eq!(fwd.source_currency(), &vars.usd);
    assert_eq!(fwd.target_currency(), &vars.sgd);
}

#[test]
fn test_contracted_forward_rate() {
    let vars = CommonVars::new();
    let fwd1 = vars.forward(true);
    check_close(fwd1.forward_rate(), 1.35, 1.0e-10);
    let fwd2 = FxForward::from_rate(
        1_000_000.0,
        vars.usd.clone(),
        vars.sgd.clone(),
        1.36,
        vars.maturity_date,
        true,
    )
    .unwrap();
    check_close(fwd2.forward_rate(), 1.36, 1.0e-10);
    // the contracted rate is not the fair one
    let fair = price(&vars.engine(), &fwd1).fair_forward_rate;
    assert!((fwd1.forward_rate() - fair).abs() > 0.0);
}

#[test]
fn test_fx_forward_expiry() {
    let vars = CommonVars::new();
    let expired = FxForward::new(
        1_000_000.0,
        vars.usd.clone(),
        1_350_000.0,
        vars.sgd.clone(),
        vars.today - 1,
        true,
    )
    .unwrap();
    assert!(expired.is_expired(vars.today).unwrap());
}

#[test]
fn test_discounting_fx_forward_engine() {
    let vars = CommonVars::new();
    let results = price(&vars.engine(), &vars.forward(true));
    assert!(results.value.is_finite());
    assert!(results.fair_forward_rate > 0.0);
}

#[test]
fn test_fair_forward_rate() {
    let vars = CommonVars::new();
    let fwd = vars.forward(true);
    let engine = vars.engine();
    // F = S * DF_USD / DF_SGD, from settlement to maturity
    let settlement = fwd.settlement_date(vars.today).unwrap();
    let df = |curve: &Arc<dyn YieldTermStructure>| {
        curve.discount(vars.maturity_date, false).unwrap()
            / curve.discount(settlement, false).unwrap()
    };
    let expected = vars.spot_fx.value().unwrap() * df(&vars.usd_curve) / df(&vars.sgd_curve);
    let calculated = price(&engine, &fwd).fair_forward_rate;
    check_close(calculated, expected, 1.0e-4);
    let atm = FxForward::from_rate(
        1_000_000.0,
        vars.usd.clone(),
        vars.sgd.clone(),
        calculated,
        vars.maturity_date,
        true,
    )
    .unwrap();
    assert!(price(&engine, &atm).value.abs() <= 1.0e-4);
}

#[test]
fn test_at_the_money() {
    let vars = CommonVars::new();
    let spot = vars.spot_fx.value().unwrap();
    let usd_nominal = 1_000_000.0;
    let temp = FxForward::new(
        usd_nominal,
        vars.usd.clone(),
        usd_nominal,
        vars.sgd.clone(),
        vars.maturity_date,
        true,
    )
    .unwrap();
    let settlement = temp.settlement_date(vars.today).unwrap();
    let df = |curve: &Arc<dyn YieldTermStructure>| {
        curve.discount(vars.maturity_date, false).unwrap()
            / curve.discount(settlement, false).unwrap()
    };
    let sgd_nominal = usd_nominal * df(&vars.usd_curve) * spot / df(&vars.sgd_curve);
    let fwd = FxForward::new(
        usd_nominal,
        vars.usd.clone(),
        sgd_nominal,
        vars.sgd.clone(),
        vars.maturity_date,
        true,
    )
    .unwrap();
    assert!(price(&vars.engine(), &fwd).value.abs() <= 1.0e-4);
}

#[test]
fn test_position_direction() {
    let vars = CommonVars::new();
    let engine = vars.engine();
    let long_usd = price(&engine, &vars.forward(false)).value;
    let short_usd = price(&engine, &vars.forward(true)).value;
    check_close(long_usd, -short_usd, 1.0e-4);
}

#[test]
fn test_ir_curve_sensitivity() {
    let mut vars = CommonVars::new();
    let fwd = vars.forward(true);
    let base = price(&vars.engine(), &fwd).value;
    // USD curve up 10bp
    vars.usd_curve = flat_rate(vars.today, 0.051);
    let usd_up = price(&vars.engine(), &fwd).value;
    // back, and SGD curve up 10bp
    vars.usd_curve = flat_rate(vars.today, 0.05);
    vars.sgd_curve = flat_rate(vars.today, 0.036);
    let sgd_up = price(&vars.engine(), &fwd).value;
    assert!(usd_up > base);
    assert!(sgd_up < base);
}

#[test]
fn test_spot_fx_sensitivity() {
    let mut vars = CommonVars::new();
    let fwd = vars.forward(true);
    let base = price(&vars.engine(), &fwd).value;
    vars.spot_fx = quote(1.40);
    let up = price(&vars.engine(), &fwd).value;
    vars.spot_fx = quote(1.30);
    let down = price(&vars.engine(), &fwd).value;
    assert!(up < base);
    assert!(down > base);
}

#[test]
fn test_additional_results() {
    let vars = CommonVars::new();
    let results = price(&vars.engine(), &vars.forward(true));
    let extra = &results.additional_results;
    let spot = extra["spotFx"];
    let df_source = extra["sourceCurrencyDiscountFactor"];
    let df_target = extra["targetCurrencyDiscountFactor"];
    check_close(spot, 1.35, 1.0e-4);
    assert!(df_source > 0.0 && df_source < 1.0);
    assert!(df_target > 0.0 && df_target < 1.0);
}

#[test]
fn test_settlement_days() {
    let vars = CommonVars::new();
    // overnight
    let overnight = vars.forward(true).with_settlement_days(0);
    assert_eq!(overnight.settlement_days(), 0);
    assert_eq!(overnight.settlement_date(vars.today).unwrap(), vars.today);
    // tom-next
    let tom_next = vars.forward(true).with_settlement_days(1);
    assert_eq!(tom_next.settlement_days(), 1);
    assert_eq!(
        tom_next.settlement_date(vars.today).unwrap(),
        vars.today + 1
    );
    // spot (the default)
    let spot = vars.forward(true);
    assert_eq!(spot.settlement_days(), 2);
    assert_eq!(spot.settlement_date(vars.today).unwrap(), vars.today + 2);
}

#[test]
fn test_settlement_days_with_calendar() {
    let vars = CommonVars::new();
    let cal = Calendar::new(Target::new());
    // 15 March 2024 is a Friday
    let friday = Date::new(15, Month::March, 2024).unwrap();
    let fwd = vars
        .forward(true)
        .with_settlement_days(2)
        .with_payment_calendar(cal.clone());
    let expected = cal
        .advance(
            friday,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    assert_eq!(fwd.settlement_date(friday).unwrap(), expected);
}

// ---------------------------------------------------------------------------
// Rust-only checks against hand values, and of the argument checks.

#[test]
fn test_values_against_hand_calculation() {
    let vars = CommonVars::new();
    let engine = vars.engine();
    for (pay_usd, settlement_days) in [(true, 2), (false, 2), (true, 0), (false, 5)] {
        let fwd = vars.forward(pay_usd).with_settlement_days(settlement_days);
        let settlement = fwd.settlement_date(vars.today).unwrap();
        let usd_s = vars.usd_curve.discount(settlement, false).unwrap();
        let sgd_s = vars.sgd_curve.discount(settlement, false).unwrap();
        let usd = vars.usd_curve.discount(vars.maturity_date, false).unwrap() / usd_s;
        let sgd = vars.sgd_curve.discount(vars.maturity_date, false).unwrap() / sgd_s;
        let at_settlement = 1_350_000.0 * sgd / 1.35 - 1_000_000.0 * usd;
        let at_settlement = if pay_usd {
            at_settlement
        } else {
            -at_settlement
        };
        let r = engine.calculate(&fwd).unwrap();
        let close = |a: Real, b: Real| assert!((a - b).abs() < 1.0e-8, "{a} vs {b}");
        close(r.value, at_settlement * usd_s);
        close(r.npv_source_currency, at_settlement * usd_s);
        close(r.npv_target_currency, at_settlement * 1.35 * sgd_s);
        close(r.fair_forward_rate, 1.35 * usd / sgd);
        let extra = &r.additional_results;
        close(extra["sourceCurrencyDiscountFactor"], usd);
        close(extra["targetCurrencyDiscountFactor"], sgd);
        close(extra["sourceCurrencySettlementDiscountFactor"], usd_s);
        close(extra["targetCurrencySettlementDiscountFactor"], sgd_s);
        close(extra["sourceCurrencyPV"], 1_000_000.0 * usd);
        close(extra["targetCurrencyPV"], 1_350_000.0 * sgd);
        assert_eq!(extra.len(), 7);
    }
}

#[test]
fn test_engine_checks() {
    let vars = CommonVars::new();
    let fwd = vars.forward(true);
    // curves starting after the settlement date
    let late = flat_rate(vars.today + 10, 0.05);
    let engine = DiscountingFxForwardEngine::new(
        Arc::clone(&late),
        Arc::clone(&vars.sgd_curve),
        Arc::clone(&vars.spot_fx),
        vars.today,
    );
    let err = engine.calculate(&fwd).unwrap_err().to_string();
    assert!(
        err.contains("source currency discount curve reference date"),
        "{err}"
    );
    let engine = DiscountingFxForwardEngine::new(
        Arc::clone(&vars.usd_curve),
        late,
        Arc::clone(&vars.spot_fx),
        vars.today,
    );
    let err = engine.calculate(&fwd).unwrap_err().to_string();
    assert!(
        err.contains("target currency discount curve reference date"),
        "{err}"
    );
    // a curve starting on the settlement date is fine
    let on_settlement = flat_rate(fwd.settlement_date(vars.today).unwrap(), 0.05);
    let engine = DiscountingFxForwardEngine::new(
        Arc::clone(&on_settlement),
        Arc::clone(&on_settlement),
        Arc::clone(&vars.spot_fx),
        vars.today,
    );
    assert!(engine.calculate(&fwd).is_ok());
    // a spot rate that is not positive
    let engine = DiscountingFxForwardEngine::new(
        Arc::clone(&vars.usd_curve),
        Arc::clone(&vars.sgd_curve),
        quote(0.0),
        vars.today,
    );
    let err = engine.calculate(&fwd).unwrap_err().to_string();
    assert!(err.contains("spot FX rate must be positive"), "{err}");
}

#[test]
fn test_instrument_checks_and_expiry() {
    let vars = CommonVars::new();
    let make = |source_nominal, source: Currency, target_nominal, target: Currency| {
        FxForward::new(
            source_nominal,
            source,
            target_nominal,
            target,
            vars.maturity_date,
            true,
        )
        .map(|_| ())
        .unwrap_err()
        .to_string()
    };
    let (usd, sgd, none) = (
        vars.usd.clone(),
        vars.sgd.clone(),
        Currency::empty_currency(),
    );
    assert!(
        make(1.0, none.clone(), 1.0, sgd.clone()).contains("source currency must not be empty")
    );
    assert!(
        make(1.0, usd.clone(), 1.0, none.clone()).contains("target currency must not be empty")
    );
    assert!(make(1.0, usd.clone(), 1.0, usd.clone()).contains("must be different"));
    assert!(make(0.0, usd.clone(), 1.0, sgd.clone()).contains("source nominal must be positive"));
    assert!(make(1.0, usd.clone(), 0.0, sgd.clone()).contains("target nominal must be positive"));
    let from_rate = |nominal, source: Currency, target: Currency, rate| {
        FxForward::from_rate(nominal, source, target, rate, vars.maturity_date, true)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    assert!(
        from_rate(1.0, none.clone(), sgd.clone(), 1.0)
            .contains("source currency must not be empty")
    );
    assert!(from_rate(1.0, usd.clone(), none, 1.0).contains("target currency must not be empty"));
    assert!(from_rate(1.0, sgd.clone(), sgd.clone(), 1.0).contains("must be different"));
    assert!(
        from_rate(0.0, usd.clone(), sgd.clone(), 1.0).contains("source nominal must be positive")
    );
    assert!(from_rate(1.0, usd, sgd, 0.0).contains("forward rate must be positive"));
    // still alive on its maturity date
    let fwd = vars.forward(true);
    assert!(!fwd.is_expired(vars.maturity_date).unwrap());
    assert!(fwd.is_expired(vars.maturity_date + 1).unwrap());
    let from_rate_fwd = FxForward::from_rate(
        2.0,
        vars.usd.clone(),
        vars.sgd.clone(),
        1.5,
        vars.maturity_date,
        false,
    )
    .unwrap();
    assert_eq!(from_rate_fwd.settlement_days(), 2);
    assert!(!from_rate_fwd.pay_source_currency());
    assert!((from_rate_fwd.target_nominal() - 3.0).abs() < 1.0e-15);
}
