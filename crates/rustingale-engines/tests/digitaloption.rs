//! Port of QuantLib `test-suite/digitaloption.cpp`: European digitals with the
//! analytic engine, American digitals (paid at hit or at expiry, knock-in or
//! knock-out) with the analytic engine, and the Monte Carlo at-hit engine.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its
//! own immutable market.

use std::sync::Arc;

use rustingale_core::{
    AssetOrNothingPayoff, CashOrNothingPayoff, GapPayoff, OptionType, PlainVanillaPayoff, Real,
    Result, SimpleQuote, StrikedPayoff, SuperFundPayoff, SuperSharePayoff,
};
use rustingale_engines::{
    AmericanPayoffAtExpiry, AmericanPayoffAtHit, AnalyticDigitalAmericanEngine,
    AnalyticEuropeanEngine, FdBlackScholesVanillaEngine, McAccuracy, McDigitalEngine, McTimeSteps,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// `today + round(360 t)` days (C++ `timeToDays`).
fn time_to_days(t: Real) -> Date {
    today() + (t * 360.0).round() as i32
}

/// Flat Black-Scholes-Merton market on `today`, all curves Actual/360.
fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today(), q, dc()).unwrap()),
            Arc::new(FlatForward::continuous(today(), r, dc()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

/// C++ `DigitalOptionData`: `(type, strike, spot, q, r, t, vol, value, tol, knock_in)`.
type DigitalOptionData = (
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    bool,
);

fn american(t: Real, payoff_at_expiry: bool) -> Exercise {
    Exercise::american(today(), time_to_days(t), payoff_at_expiry).unwrap()
}

/// Prices each case with the payoff `make` builds and the engine `engine`
/// builds, and checks the value.
fn check_values(
    values: &[DigitalOptionData],
    make: impl Fn(OptionType, Real) -> StrikedPayoff,
    exercise: impl Fn(Real) -> Exercise,
    engine: impl Fn(
        Arc<GeneralizedBlackScholesProcess>,
        bool,
    ) -> Box<dyn PricingEngine<VanillaOption, Results = OptionResults>>,
) {
    for &(option_type, strike, s, q, r, t, v, expected, tol, knock_in) in values {
        let option = VanillaOption::new(make(option_type, strike), exercise(t));
        let calculated = engine(process(s, q, r, v), knock_in)
            .calculate(&option)
            .unwrap()
            .value;
        let error = (calculated - expected).abs();
        assert!(
            error <= tol,
            "{option_type:?} strike {strike} spot {s} q {q} r {r} t {t} vol {v} knock-in \
             {knock_in}: expected {expected}, calculated {calculated}, error {error}"
        );
    }
}

fn european_engine(
    process: Arc<GeneralizedBlackScholesProcess>,
    _: bool,
) -> Box<dyn PricingEngine<VanillaOption, Results = OptionResults>> {
    Box::new(AnalyticEuropeanEngine::new(process))
}

fn american_engine(
    process: Arc<GeneralizedBlackScholesProcess>,
    knock_in: bool,
) -> Box<dyn PricingEngine<VanillaOption, Results = OptionResults>> {
    Box::new(if knock_in {
        AnalyticDigitalAmericanEngine::new(process)
    } else {
        AnalyticDigitalAmericanEngine::knock_out(process)
    })
}

fn cash(cash: Real) -> impl Fn(OptionType, Real) -> StrikedPayoff {
    move |option_type, strike| CashOrNothingPayoff::new(option_type, strike, cash).into()
}

fn asset(option_type: OptionType, strike: Real) -> StrikedPayoff {
    AssetOrNothingPayoff::new(option_type, strike).into()
}

fn european(t: Real) -> Exercise {
    Exercise::european(time_to_days(t))
}

use OptionType::{Call, Put};

#[test]
fn test_cash_or_nothing_european_values() {
    // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 88
    let values = [(Put, 80.0, 100.0, 0.06, 0.06, 0.75, 0.35, 2.6710, 1e-4, true)];
    check_values(&values, cash(10.0), european, european_engine);
}

#[test]
fn test_asset_or_nothing_european_values() {
    // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 90
    let values = [(Put, 65.0, 70.0, 0.05, 0.07, 0.50, 0.27, 20.2069, 1e-4, true)];
    check_values(&values, asset, european, european_engine);
}

#[test]
fn test_gap_european_values() {
    // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 88
    let values = [(
        Call, 50.0, 50.0, 0.00, 0.09, 0.50, 0.20, -0.0053, 1e-4, true,
    )];
    let gap = |option_type, strike| GapPayoff::new(option_type, strike, 57.0).into();
    check_values(&values, gap, european, european_engine);
}

#[test]
fn test_cash_at_hit_or_nothing_american_values() {
    let values = [
        // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 1,2
        (Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 9.7264, 1e-4, true),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 11.6553, 1e-4, true,
        ),
        // in the money options (guaranteed immediate payoff)
        (
            Call, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 15.0000, 1e-16, true,
        ),
        (
            Put, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 15.0000, 1e-16, true,
        ),
        // non null dividend (cross-tested with MC simulation)
        (
            Put, 100.0, 105.0, 0.20, 0.10, 0.5, 0.20, 12.2715, 1e-4, true,
        ),
        (Call, 100.0, 95.0, 0.20, 0.10, 0.5, 0.20, 8.9109, 1e-4, true),
        (
            Call, 100.0, 105.0, 0.20, 0.10, 0.5, 0.20, 15.0000, 1e-16, true,
        ),
        (
            Put, 100.0, 95.0, 0.20, 0.10, 0.5, 0.20, 15.0000, 1e-16, true,
        ),
    ];
    check_values(&values, cash(15.0), |t| american(t, false), american_engine);
}

#[test]
fn test_asset_at_hit_or_nothing_american_values() {
    let values = [
        // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 3,4
        // (Haug's values are wrong here, his VBA code is right)
        (
            Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 64.8426, 1e-4, true,
        ),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 77.7017, 1e-4, true,
        ),
        // data from Haug VBA code results
        (
            Put, 100.0, 105.0, 0.01, 0.10, 0.5, 0.20, 65.7811, 1e-4, true,
        ),
        (
            Call, 100.0, 95.0, 0.01, 0.10, 0.5, 0.20, 76.8858, 1e-4, true,
        ),
        // in the money options (guaranteed immediate payoff = spot)
        (
            Call, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 105.0000, 1e-16, true,
        ),
        (
            Put, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 95.0000, 1e-16, true,
        ),
        (
            Call, 100.0, 105.0, 0.01, 0.10, 0.5, 0.20, 105.0000, 1e-16, true,
        ),
        (
            Put, 100.0, 95.0, 0.01, 0.10, 0.5, 0.20, 95.0000, 1e-16, true,
        ),
    ];
    check_values(&values, asset, |t| american(t, false), american_engine);
}

#[test]
fn test_cash_at_expiry_or_nothing_american_values() {
    let discounted = 15.0 * (-0.05_f64).exp();
    let values = [
        // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 5,6,9,10
        (Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 9.3604, 1e-4, true),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 11.2223, 1e-4, true,
        ),
        (
            Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 4.9081, 1e-4, false,
        ),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 3.0461, 1e-4, false,
        ),
        // in the money options (guaranteed discounted payoff)
        (
            Call, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, discounted, 1e-12, true,
        ),
        (
            Put, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, discounted, 1e-12, true,
        ),
        // out of bonds case
        (
            Call, 2.37, 2.33, 0.07, 0.43, 0.19, 0.005, 0.0000, 1e-4, false,
        ),
    ];
    check_values(&values, cash(15.0), |t| american(t, true), american_engine);
}

#[test]
fn test_asset_at_expiry_or_nothing_american_values() {
    let values = [
        // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 7,8,11,12
        (
            Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 64.8426, 1e-4, true,
        ),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 77.7017, 1e-4, true,
        ),
        (
            Put, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 40.1574, 1e-4, false,
        ),
        (
            Call, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 17.2983, 1e-4, false,
        ),
        // data from Haug VBA code results
        (
            Put, 100.0, 105.0, 0.01, 0.10, 0.5, 0.20, 65.5291, 1e-4, true,
        ),
        (
            Call, 100.0, 95.0, 0.01, 0.10, 0.5, 0.20, 76.5951, 1e-4, true,
        ),
        // in the money options (guaranteed discounted payoff = forward *
        // riskFreeDiscount = spot * dividendDiscount)
        (
            Call, 100.0, 105.0, 0.00, 0.10, 0.5, 0.20, 105.0000, 1e-12, true,
        ),
        (
            Put, 100.0, 95.0, 0.00, 0.10, 0.5, 0.20, 95.0000, 1e-12, true,
        ),
        (
            Call,
            100.0,
            105.0,
            0.01,
            0.10,
            0.5,
            0.20,
            105.0 * (-0.005_f64).exp(),
            1e-12,
            true,
        ),
        (
            Put,
            100.0,
            95.0,
            0.01,
            0.10,
            0.5,
            0.20,
            95.0 * (-0.005_f64).exp(),
            1e-12,
            true,
        ),
    ];
    check_values(&values, asset, |t| american(t, true), american_engine);
}

/// C++ `relativeError`.
fn relative_error(x1: Real, x2: Real, reference: Real) -> Real {
    if reference == 0.0 {
        (x1 - x2).abs()
    } else {
        (x1 - x2).abs() / reference
    }
}

#[test]
fn test_cash_at_hit_or_nothing_american_greeks() {
    let tolerance = 5.0e-5;
    let cash_payoff = 100.0;
    let u = 100.0;
    // there is no cycling on different residual times
    let ex_date = today() + 360;
    let exercises = [
        Exercise::european(ex_date),
        Exercise::american(today(), ex_date, false).unwrap(),
    ];
    let price = |j: usize, option: &VanillaOption, s, q, r, v| -> OptionResults {
        let process = process(s, q, r, v);
        if j == 0 {
            AnalyticEuropeanEngine::new(process)
                .calculate(option)
                .unwrap()
        } else {
            AnalyticDigitalAmericanEngine::new(process)
                .calculate(option)
                .unwrap()
        }
    };
    let mut checked = 0;
    for (j, exercise) in exercises.iter().enumerate() {
        for option_type in [Call, Put] {
            for strike in [50.0, 99.5, 100.5, 150.0] {
                let option = VanillaOption::new(
                    CashOrNothingPayoff::new(option_type, strike, cash_payoff),
                    exercise.clone(),
                );
                for q in [0.04, 0.05, 0.06] {
                    for r in [0.01, 0.05, 0.15] {
                        for v in [0.11, 0.5, 1.2] {
                            // theta, dividend rho and vega are not available for
                            // digital options with American exercise
                            let results = price(j, &option, u, q, r, v);
                            let value = results.value;
                            if value <= 1.0e-6 {
                                continue;
                            }
                            // perturb spot and get delta and gamma
                            let du = u * 1.0e-4;
                            let up = price(j, &option, u + du, q, r, v);
                            let down = price(j, &option, u - du, q, r, v);
                            let expected_delta = (up.value - down.value) / (2.0 * du);
                            let expected_gamma =
                                (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du);
                            // perturb rates and get rho
                            let dr = r * 1.0e-4;
                            let up = price(j, &option, u, q, r + dr, v).value;
                            let down = price(j, &option, u, q, r - dr, v).value;
                            let expected_rho = (up - down) / (2.0 * dr);
                            for (greek, expected, calculated) in [
                                ("delta", expected_delta, results.delta().unwrap()),
                                ("gamma", expected_gamma, results.gamma().unwrap()),
                                ("rho", expected_rho, results.rho().unwrap()),
                            ] {
                                let error = relative_error(expected, calculated, value);
                                assert!(
                                    error <= tolerance,
                                    "engine {j} {option_type:?} strike {strike} q {q} r {r} \
                                     vol {v} {greek}: expected {expected}, calculated \
                                     {calculated}, error {error}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 300, "only {checked} greeks checked");
}

#[test]
fn test_cash_at_hit_or_nothing_american_low_volatility() {
    // expected values are the closed form evaluated in 50-digit arithmetic
    let values = [
        (
            Call,
            105.0,
            100.0,
            0.03,
            0.08,
            1.0,
            0.01,
            5.476_515_201_457_13,
        ),
        (
            Call,
            105.0,
            100.0,
            0.03,
            0.08,
            1.0,
            0.003,
            6.187_488_326_995_30,
        ),
        (
            Call,
            100.0 * 0.03_f64.exp(),
            100.0,
            0.00,
            0.03,
            1.0,
            0.001,
            4.918_670_264_693_75,
        ),
        (
            Put,
            99.0,
            100.0,
            0.03,
            -0.02,
            1.0,
            0.0001,
            10.040_282_256_787_3,
        ),
    ];
    for (option_type, strike, s, q, r, t, v, expected) in values {
        let option = VanillaOption::new(
            CashOrNothingPayoff::new(option_type, strike, 10.0),
            american(t, false),
        );
        let price = |s, r| {
            AnalyticDigitalAmericanEngine::new(process(s, q, r, v))
                .calculate(&option)
                .unwrap()
        };
        let results = price(s, r);
        let error = (results.value - expected).abs();
        assert!(
            error <= 1e-8,
            "{option_type:?} vol {v}: expected {expected}, calculated {}, error {error}",
            results.value
        );
        let (ds, dr) = (1.0e-4, 1.0e-7);
        let expected_delta = (price(s + ds, r).value - price(s - ds, r).value) / (2.0 * ds);
        let expected_rho = (price(s, r + dr).value - price(s, r - dr).value) / (2.0 * dr);
        for (greek, expected, calculated) in [
            ("delta", expected_delta, results.delta().unwrap()),
            ("rho", expected_rho, results.rho().unwrap()),
        ] {
            let error = (calculated - expected).abs();
            assert!(
                error <= 1.0e-4 * expected.abs().max(1.0),
                "{option_type:?} vol {v} {greek}: expected {expected}, calculated \
                 {calculated}, error {error}"
            );
        }
    }
}

#[test]
fn test_mc_cash_at_hit() {
    let values = [
        (Put, 100.0, 105.0, 0.20, 0.10, 0.5, 0.20, 12.2715, 1e-2),
        (Call, 100.0, 95.0, 0.20, 0.10, 0.5, 0.20, 8.9109, 1e-2),
    ];
    let required_samples = (1 << 14) - 1;
    for (option_type, strike, s, q, r, t, v, expected, tol) in values {
        let option = VanillaOption::new(
            CashOrNothingPayoff::new(option_type, strike, 15.0),
            american(t, false),
        );
        let engine = McDigitalEngine::<LowDiscrepancy>::new(
            process(s, q, r, v),
            McTimeSteps::PerYear(90),
            McAccuracy::Samples(required_samples),
        )
        .unwrap()
        .with_brownian_bridge(true)
        .with_seed(1);
        let calculated = engine.calculate(&option).unwrap().value;
        let error = (calculated - expected).abs();
        assert!(
            error <= tol,
            "{option_type:?}: expected {expected}, calculated {calculated}, error {error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Rust-only tests
// ---------------------------------------------------------------------------

/// Knocked in or out, a digital paid at expiry is paid exactly when the
/// European digital is: knock-in + knock-out = European, for cash and asset,
/// calls and puts, on either side of the strike.
#[test]
fn in_out_parity_at_expiry() {
    for (payoff, s) in [
        (
            StrikedPayoff::from(CashOrNothingPayoff::new(Call, 100.0, 15.0)),
            95.0,
        ),
        (CashOrNothingPayoff::new(Put, 100.0, 15.0).into(), 105.0),
        (asset(Call, 100.0), 90.0),
        (asset(Put, 100.0), 110.0),
    ] {
        for (q, r, v) in [(0.0, 0.10, 0.20), (0.03, 0.05, 0.35), (0.08, 0.02, 0.15)] {
            let process = process(s, q, r, v);
            let at_expiry = VanillaOption::new(payoff, american(0.75, true));
            let knock_in = AnalyticDigitalAmericanEngine::new(Arc::clone(&process))
                .calculate(&at_expiry)
                .unwrap()
                .value;
            let knock_out = AnalyticDigitalAmericanEngine::knock_out(Arc::clone(&process))
                .calculate(&at_expiry)
                .unwrap()
                .value;
            let european = AnalyticEuropeanEngine::new(process)
                .calculate(&VanillaOption::new(payoff, european(0.75)))
                .unwrap()
                .value;
            assert!(
                knock_in > 0.0 && knock_out > 0.0,
                "{payoff:?}: {knock_in} {knock_out}"
            );
            // touched or not, one of them pays at expiry: the cash, or the
            // asset (worth its forward)
            let t = 0.75;
            let paid = match payoff {
                StrikedPayoff::CashOrNothing(p) => p.cash_payoff() * (-r * t).exp(),
                _ => s * (-q * t).exp(),
            };
            assert!(
                (knock_in + knock_out - paid).abs() < 1e-10,
                "{payoff:?} q {q} r {r} v {v}: {knock_in} + {knock_out} vs {paid}"
            );
            // paid at expiry once touched: worth more than the European
            // digital, which needs the strike crossed at expiry
            assert!(knock_in > european, "{payoff:?}: {knock_in} vs {european}");
            // paid at hit is worth at least as much: the cash earlier, or the
            // asset without losing its dividends (the same without them)
            let at_hit = AnalyticDigitalAmericanEngine::new(process_at(s, q, r, v))
                .calculate(&VanillaOption::new(payoff, american(0.75, false)))
                .unwrap()
                .value;
            assert!(
                at_hit > knock_in - 1e-10,
                "{payoff:?}: {at_hit} vs {knock_in}"
            );
            if q > 0.0 || matches!(payoff, StrikedPayoff::CashOrNothing(_)) {
                assert!(
                    at_hit > knock_in + 1e-3,
                    "{payoff:?}: {at_hit} vs {knock_in}"
                );
            }
        }
    }
}

/// [`process`], for scopes where a local of that name hides it.
fn process_at(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process(s, q, r, v)
}

/// Touched already: knock-in pays (now, or discounted from expiry), knock-out
/// is worth nothing. C++'s knock-out engine prices an at-hit payoff as the
/// knock-in one.
#[test]
fn touched_and_knock_out_at_hit() {
    let process = process(105.0, 0.02, 0.06, 0.25);
    let call = CashOrNothingPayoff::new(Call, 100.0, 10.0);
    let at_expiry = VanillaOption::new(call, american(1.0, true));
    let ko = AnalyticDigitalAmericanEngine::knock_out(Arc::clone(&process));
    assert!(!ko.knock_in());
    assert!(AnalyticDigitalAmericanEngine::new(Arc::clone(&process)).knock_in());
    assert_eq!(ko.calculate(&at_expiry).unwrap().value, 0.0);
    let ki = AnalyticDigitalAmericanEngine::new(Arc::clone(&process))
        .calculate(&at_expiry)
        .unwrap();
    let discount = (-0.06_f64).exp();
    assert!((ki.value - 10.0 * discount).abs() < 1e-12, "{}", ki.value);
    // no Greeks paid at expiry
    assert!(ki.delta().is_err() && ki.rho().is_err());

    // at the strike: touched too
    let at_strike = process_at(100.0, 0.02, 0.06, 0.25);
    let put = VanillaOption::new(
        CashOrNothingPayoff::new(Put, 100.0, 10.0),
        american(1.0, true),
    );
    let ki = AnalyticDigitalAmericanEngine::new(Arc::clone(&at_strike))
        .calculate(&put)
        .unwrap()
        .value;
    assert!((ki - 10.0 * discount).abs() < 1e-12, "{ki}");
    assert_eq!(
        AnalyticDigitalAmericanEngine::knock_out(at_strike)
            .calculate(&put)
            .unwrap()
            .value,
        0.0
    );

    // the at-hit knock-out engine gives the knock-in results
    let otm = process_at(95.0, 0.02, 0.06, 0.25);
    let at_hit = VanillaOption::new(call, american(1.0, false));
    let ki = AnalyticDigitalAmericanEngine::new(Arc::clone(&otm))
        .calculate(&at_hit)
        .unwrap();
    let ko = AnalyticDigitalAmericanEngine::knock_out(otm)
        .calculate(&at_hit)
        .unwrap();
    assert_eq!(ki.value, ko.value);
    assert_eq!(ki.delta, ko.delta);
    // in the money at hit: paid now, no sensitivity
    let itm = AnalyticDigitalAmericanEngine::new(process)
        .calculate(&at_hit)
        .unwrap();
    assert_eq!(itm.value, 10.0);
    assert_eq!(
        (itm.delta, itm.gamma, itm.rho),
        (Some(0.0), Some(0.0), Some(0.0))
    );
}

/// Below machine-epsilon variance the at-expiry probabilities are the
/// indicators of the spot's side of the strike.
#[test]
fn at_expiry_without_variance() {
    let discount = 0.95;
    let put = StrikedPayoff::from(CashOrNothingPayoff::new(Put, 100.0, 10.0));
    let tiny = 1e-17;
    let ko = AmericanPayoffAtExpiry::new(105.0, discount, discount, tiny, &put, false).unwrap();
    let ki = AmericanPayoffAtExpiry::new(105.0, discount, discount, tiny, &put, true).unwrap();
    assert!(
        (ko.value() - 10.0 * discount).abs() < 1e-14,
        "{}",
        ko.value()
    );
    assert_eq!(ki.value(), 0.0);
    let call = StrikedPayoff::from(CashOrNothingPayoff::new(Call, 100.0, 10.0));
    let ko = AmericanPayoffAtExpiry::new(95.0, discount, discount, tiny, &call, false).unwrap();
    let ki = AmericanPayoffAtExpiry::new(95.0, discount, discount, tiny, &call, true).unwrap();
    assert!(
        (ko.value() - 10.0 * discount).abs() < 1e-14,
        "{}",
        ko.value()
    );
    assert_eq!(ki.value(), 0.0);
}

/// Delta, gamma and rho of the asset-or-nothing at-hit payoff against finite
/// differences of its value.
#[test]
fn asset_at_hit_greeks() {
    let price = |payoff: &StrikedPayoff, s: Real, r: Real| {
        let (t, q, v) = (0.8, 0.03, 0.3);
        let discount = (-r * t).exp();
        let dividend_discount = (-q * t).exp();
        AmericanPayoffAtHit::new(s, discount, dividend_discount, v * v * t, payoff).unwrap()
    };
    for (payoff, s) in [(asset(Call, 110.0), 100.0), (asset(Put, 90.0), 100.0)] {
        for r in [0.01, 0.07] {
            let pricer = price(&payoff, s, r);
            let ds = 1e-3;
            let delta = (price(&payoff, s + ds, r).value() - price(&payoff, s - ds, r).value())
                / (2.0 * ds);
            let gamma = (price(&payoff, s + ds, r).delta() - price(&payoff, s - ds, r).delta())
                / (2.0 * ds);
            let dr = 1e-6;
            let rho = (price(&payoff, s, r + dr).value() - price(&payoff, s, r - dr).value())
                / (2.0 * dr);
            for (greek, expected, calculated) in [
                ("delta", delta, pricer.delta()),
                ("gamma", gamma, pricer.gamma()),
                ("rho", rho, pricer.rho(0.8).unwrap()),
            ] {
                assert!(
                    (expected - calculated).abs() < 1e-6 * expected.abs().max(1.0),
                    "{payoff:?} r {r} {greek}: {expected} vs {calculated}"
                );
            }
        }
    }
}

#[test]
fn errors() {
    let process = process(100.0, 0.02, 0.05, 0.2);
    let engine = AnalyticDigitalAmericanEngine::new(Arc::clone(&process));
    let call = CashOrNothingPayoff::new(Call, 110.0, 10.0);
    let error = |r: Result<OptionResults>| r.unwrap_err().to_string();
    assert!(
        error(engine.calculate(&VanillaOption::new(call, european(1.0))))
            .contains("non-American exercise given")
    );
    let window = Exercise::american(today() + 1, time_to_days(1.0), false).unwrap();
    assert!(
        error(engine.calculate(&VanillaOption::new(call, window)))
            .contains("American option with window exercise not handled yet")
    );
    for payoff in [
        StrikedPayoff::from(PlainVanillaPayoff::new(Call, 110.0)),
        GapPayoff::new(Call, 110.0, 115.0).into(),
    ] {
        for at_expiry in [false, true] {
            assert!(
                error(engine.calculate(&VanillaOption::new(payoff, american(1.0, at_expiry))))
                    .contains("cash-or-nothing or asset-or-nothing payoff required")
            );
        }
    }
    let zero_spot = AnalyticDigitalAmericanEngine::new(process_at(0.0, 0.02, 0.05, 0.2));
    assert!(
        error(zero_spot.calculate(&VanillaOption::new(call, american(1.0, false))))
            .contains("negative or null underlying given")
    );
    // expired
    let expired = Exercise::american(today() - 10, today() - 1, false).unwrap();
    let results = engine
        .calculate(&VanillaOption::new(call, expired.clone()))
        .unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));

    let payoff = StrikedPayoff::from(call);
    for (spot, discount, dividend, variance, message) in [
        (0.0, 0.9, 0.9, 0.04, "positive spot value required"),
        (100.0, 0.0, 0.9, 0.04, "positive discount required"),
        (100.0, 0.9, 0.0, 0.04, "positive dividend discount required"),
        (100.0, 0.9, 0.9, -0.04, "negative variance not allowed"),
    ] {
        let at_hit = AmericanPayoffAtHit::new(spot, discount, dividend, variance, &payoff);
        assert!(at_hit.unwrap_err().to_string().contains(message));
        let at_expiry =
            AmericanPayoffAtExpiry::new(spot, discount, dividend, variance, &payoff, true);
        assert!(at_expiry.unwrap_err().to_string().contains(message));
    }
    let pricer = AmericanPayoffAtHit::new(100.0, 0.9, 0.95, 0.04, &payoff).unwrap();
    assert!(
        pricer
            .rho(-0.1)
            .unwrap_err()
            .to_string()
            .contains("negative maturity not allowed")
    );
    assert_eq!(pricer.rho(0.0).unwrap(), 0.0);

    // Monte Carlo
    let mc = |accuracy| {
        McDigitalEngine::<PseudoRandom>::new(Arc::clone(&process), McTimeSteps::Total(4), accuracy)
            .unwrap()
    };
    let mc_engine = mc(McAccuracy::Samples(10));
    assert!(
        error(mc_engine.calculate(&VanillaOption::new(
            asset(Call, 110.0),
            american(1.0, false)
        )))
        .contains("wrong payoff given")
    );
    assert!(
        error(mc_engine.calculate(&VanillaOption::new(call, european(1.0))))
            .contains("wrong exercise given")
    );
    let results = mc_engine
        .calculate(&VanillaOption::new(call, expired))
        .unwrap();
    assert_eq!(results.value, 0.0);
    let sobol = McDigitalEngine::<LowDiscrepancy>::new(
        Arc::clone(&process),
        McTimeSteps::Total(4),
        McAccuracy::Tolerance {
            tolerance: 0.01,
            max_samples: None,
        },
    );
    assert!(
        sobol
            .unwrap_err()
            .to_string()
            .contains("chosen random generator policy does not allow an error estimate")
    );
    let _ = mc(McAccuracy::Tolerance {
        tolerance: 0.01,
        max_samples: None,
    });
}

/// The Monte Carlo engine replayed by hand: the same paths and crossing
/// uniforms (a Mersenne twister seeded with 76, one draw per path, antithetic
/// paths included), the Brownian-bridge extreme within each step, and the
/// discount from the end of the crossing step or from expiry.
#[test]
fn mc_hand_rolled() {
    use rustingale_math::randomnumbers::{
        MersenneTwisterUniformRng, RandomSequenceGenerator, RngTraits,
    };
    use rustingale_methods::montecarlo::{PathGenerator, PathSource};
    use rustingale_methods::stochastic_process::StochasticProcess1D;
    use rustingale_time::TimeGrid;

    let (s, q, r, v, t) = (100.0, 0.03, 0.06, 0.3, 1.0);
    let process = process(s, q, r, v);
    let steps = 4;
    let samples = 64;
    for (option_type, strike) in [(Call, 112.0), (Put, 90.0)] {
        for payoff_at_expiry in [false, true] {
            for antithetic in [false, true] {
                let payoff = CashOrNothingPayoff::new(option_type, strike, 7.0);
                let engine = McDigitalEngine::<PseudoRandom>::new(
                    Arc::clone(&process),
                    McTimeSteps::Total(steps),
                    McAccuracy::Samples(samples),
                )
                .unwrap()
                .with_seed(42)
                .with_antithetic_variate(antithetic);
                let results = engine
                    .calculate(&VanillaOption::new(payoff, american(t, payoff_at_expiry)))
                    .unwrap();

                let maturity = 1.0; // 360 days, Actual/360
                let grid = TimeGrid::new(maturity, steps).unwrap();
                let mut paths = PathGenerator::new(
                    Arc::clone(&process) as Arc<dyn StochasticProcess1D>,
                    grid.clone(),
                    <PseudoRandom as RngTraits>::make_sequence_generator(steps, 42).unwrap(),
                    false,
                )
                .unwrap();
                let mut uniforms =
                    RandomSequenceGenerator::<MersenneTwisterUniformRng>::from_seed(steps, 76)
                        .unwrap();
                let mut price = |path: &rustingale_methods::montecarlo::Path| {
                    let u = uniforms.next_sequence().value.clone();
                    let k = strike.ln();
                    for i in 0..steps {
                        let x0 = path.value(i).ln();
                        let x = path.value(i + 1).ln() - x0;
                        let var = v * v * grid.dt(i);
                        let crossed = match option_type {
                            Call => {
                                x0 + f64::midpoint(
                                    x,
                                    (x * x - 2.0 * var * (1.0 - u[i]).ln()).sqrt(),
                                ) >= k
                            }
                            Put => x0 + 0.5 * (x - (x * x - 2.0 * var * u[i].ln()).sqrt()) <= k,
                        };
                        if crossed {
                            let paid = if payoff_at_expiry {
                                maturity
                            } else {
                                grid[i + 1]
                            };
                            return 7.0 * (-r * paid).exp();
                        }
                    }
                    0.0
                };
                let mut sum = 0.0;
                let mut hits = 0;
                for _ in 0..samples {
                    let (path, _) = paths.next_sample().unwrap();
                    let mut value = price(&path);
                    if value > 0.0 {
                        hits += 1;
                    }
                    if antithetic {
                        let (anti, _) = paths.antithetic_sample().unwrap();
                        value = f64::midpoint(value, price(&anti));
                    }
                    sum += value;
                }
                let expected = sum / samples as Real;
                assert!(
                    hits > 5 && hits < samples - 5,
                    "{option_type:?}: {hits} hits"
                );
                assert!(
                    (results.value - expected).abs() < 1e-12,
                    "{option_type:?} at expiry {payoff_at_expiry} antithetic {antithetic}: \
                     {} vs {expected}",
                    results.value
                );
                assert!(results.error_estimate.unwrap() > 0.0);
            }
        }
    }
}

/// With pseudo-random numbers to a tolerance, the engine matches the closed
/// forms, at hit and at expiry.
#[test]
fn mc_against_analytic() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    for (option_type, strike) in [(Call, 110.0), (Put, 92.0)] {
        for payoff_at_expiry in [false, true] {
            let option = VanillaOption::new(
                CashOrNothingPayoff::new(option_type, strike, 10.0),
                american(0.5, payoff_at_expiry),
            );
            let analytic = AnalyticDigitalAmericanEngine::new(Arc::clone(&process))
                .calculate(&option)
                .unwrap()
                .value;
            let results = McDigitalEngine::<PseudoRandom>::new(
                Arc::clone(&process),
                McTimeSteps::PerYear(250),
                McAccuracy::Tolerance {
                    tolerance: 0.02,
                    max_samples: Some(1_000_000),
                },
            )
            .unwrap()
            .with_seed(7)
            .with_antithetic_variate(true)
            .calculate(&option)
            .unwrap();
            let error = results.error_estimate.unwrap();
            assert!(error <= 0.02);
            assert!(
                (results.value - analytic).abs() < 3.0 * error + 0.02,
                "{option_type:?} at expiry {payoff_at_expiry}: {} vs {analytic}",
                results.value
            );
        }
    }
}

/// Edge inputs of the closed forms: no variance at all, a variance below
/// machine epsilon where a power overflows, a variance just above it next to
/// the strike, and the spot on the strike.
#[test]
fn closed_form_edges() {
    let cash =
        |option_type| StrikedPayoff::from(CashOrNothingPayoff::new(option_type, 100.0, 10.0));
    // a zero variance is allowed
    assert!(AmericanPayoffAtExpiry::new(105.0, 0.95, 0.95, 0.0, &cash(Put), false).is_ok());
    let itm = AmericanPayoffAtHit::new(105.0, 0.95, 0.97, 0.0, &cash(Call)).unwrap();
    assert_eq!(itm.value(), 10.0);

    // (K/S)^(2 mu) overflows where the probability it multiplies is zero
    let ki = AmericanPayoffAtExpiry::new(95.0, 0.9, 0.95, 1e-17, &cash(Call), true).unwrap();
    assert_eq!(ki.value(), 0.0);

    // just above machine epsilon the probabilities are not yet indicators: a
    // spot a hair above the strike is likely to touch it
    let (discount, tiny) = (0.95, 1e-14);
    let ko = AmericanPayoffAtExpiry::new(100.000_001, discount, discount, tiny, &cash(Put), false)
        .unwrap()
        .value();
    assert!(ko > 0.0 && ko < 0.9 * 10.0 * discount, "{ko}");

    // on the strike: paid now, with the sensitivity of the powers only
    let (discount, dividend_discount, variance) = (0.95, 0.97, 0.04);
    let mu = (dividend_discount / discount as Real).ln() / variance - 0.5;
    for option_type in [Call, Put] {
        let pricer = AmericanPayoffAtHit::new(
            100.0,
            discount,
            dividend_discount,
            variance,
            &cash(option_type),
        )
        .unwrap();
        assert!((pricer.value() - 10.0).abs() < 1e-14, "{option_type:?}");
        let delta = pricer.delta();
        assert!(
            (delta - -10.0 * mu / 100.0).abs() < 1e-14,
            "{option_type:?}: {delta}"
        );
    }
}

/// At low volatility the power multiplying the second probability overflows
/// and the product is taken in logs; the reference is the closed form
/// evaluated in logs independently.
#[test]
fn at_hit_low_volatility_second_term() {
    let (s, q, r, v) = (100.0, 0.03, 0.02, 3e-4);
    let option = VanillaOption::new(
        CashOrNothingPayoff::new(Put, 99.0, 10.0),
        american(1.0, false),
    );
    let price = |s, r| {
        AnalyticDigitalAmericanEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
    };
    let results = price(s, r);
    assert!(
        (results.value - 4.308_087_782_258_197).abs() < 1e-9,
        "{}",
        results.value
    );
    let (ds, dr) = (1e-4, 1e-7);
    let delta = (price(s + ds, r).value - price(s - ds, r).value) / (2.0 * ds);
    let rho = (price(s, r + dr).value - price(s, r - dr).value) / (2.0 * dr);
    let calculated_delta = results.delta().unwrap();
    let calculated_rho = results.rho().unwrap();
    assert!(
        (calculated_delta - delta).abs() <= 1e-4 * delta.abs().max(1.0),
        "{calculated_delta} vs {delta}"
    );
    assert!(
        (calculated_rho - rho).abs() <= 1e-4 * rho.abs().max(1.0),
        "{calculated_rho} vs {rho}"
    );
}

/// An option whose last exercise date is today is not expired: the analytic
/// engine pays an in-the-money at-hit digital at once, and Monte Carlo has no
/// time to simulate.
#[test]
fn expiring_today() {
    let process = process(105.0, 0.02, 0.05, 0.2);
    let option = VanillaOption::new(
        CashOrNothingPayoff::new(Call, 100.0, 10.0),
        Exercise::american(today(), today(), false).unwrap(),
    );
    let results = AnalyticDigitalAmericanEngine::new(Arc::clone(&process))
        .calculate(&option)
        .unwrap();
    assert_eq!(results.value, 10.0);
    let mc = McDigitalEngine::<PseudoRandom>::new(
        process,
        McTimeSteps::Total(4),
        McAccuracy::Samples(10),
    )
    .unwrap();
    assert!(mc.calculate(&option).is_err());
}

/// The superfund and supershare payoffs, which the Black calculator does not
/// know, are differences of digitals at the ends of their range.
#[test]
fn super_fund_and_super_share_are_differences_of_digitals() {
    let process = process(100.0, 0.04, 0.08, 0.2);
    let exercise = Exercise::european(time_to_days(0.5));
    let analytic = AnalyticEuropeanEngine::new(Arc::clone(&process));
    let value = |payoff: StrikedPayoff| {
        analytic
            .calculate(&VanillaOption::new(payoff, exercise.clone()))
            .unwrap()
            .value
    };
    let asset = |k| value(AssetOrNothingPayoff::new(OptionType::Call, k).into());
    let cash = |k| value(CashOrNothingPayoff::new(OptionType::Call, k, 10.0).into());
    let cases: [(StrikedPayoff, Real); 2] = [
        (
            SuperFundPayoff::new(90.0, 110.0).unwrap().into(),
            (asset(90.0) - asset(110.0)) / 90.0,
        ),
        (
            SuperSharePayoff::new(90.0, 110.0, 10.0).unwrap().into(),
            cash(90.0) - cash(110.0),
        ),
    ];
    let engine = FdBlackScholesVanillaEngine::new(process)
        .with_t_grid(200)
        .with_x_grid(1000)
        .with_damping_steps(2);
    for (payoff, expected) in cases {
        let option = VanillaOption::new(payoff, exercise.clone());
        let calculated = engine.calculate(&option).unwrap().value;
        assert!(
            (calculated - expected).abs() < 2e-3 * expected,
            "{payoff:?}: {calculated}, expected {expected}"
        );
        assert!(analytic.calculate(&option).is_err());
    }
}
