//! Port of QuantLib `test-suite/europeanoption.cpp` (analytic, binomial and
//! finite-difference engine cases).
//!
//! C++ reprices one option after setting quotes and moving the global evaluation
//! date. Here each scenario builds its own immutable market and engine.

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_cashflows::dividend_vector;
use rustingale_core::{
    AssetOrNothingPayoff, CashOrNothingPayoff, GapPayoff, OptionType, PlainVanillaPayoff, Real,
    SimpleQuote, StrikedPayoff,
};
use rustingale_engines::{
    AnalyticDividendEuropeanEngine, AnalyticEuropeanEngine, BinomialTreeType,
    BinomialVanillaEngine, FdBlackScholesVanillaEngine, IntegralEngine, McAccuracy,
    McEuropeanEngine, McTimeSteps, vanilla_implied_volatility,
    vanilla_implied_volatility_with_dividends,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::interpolations::Bicubic;
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_methods::finitedifferences::{FdmSchemeDesc, FdmSchemeType};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::{BlackScholesProcess, GeneralizedBlackScholesProcess};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, ForwardCurve, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

/// `today + round(360 t)` days (C++ `timeToDays`).
fn time_to_days(today: Date, t: Real) -> Date {
    today + (t * 360.0).round() as i32
}

/// Flat Black-Scholes-Merton market on `today`, all curves Actual/360 (C++
/// `flatRate`/`flatVol`). C++'s process detects a `BlackConstantVol` and uses a
/// constant local vol; `with_constant_vol` is the Rust equivalent.
fn process(today: Date, s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process_dc(today, s, q, r, v, &dc())
}

fn process_dc(
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today,
                Calendar::new(NullCalendar::new()),
                v,
                dc.clone(),
            )),
        )
        .unwrap(),
    )
}

fn price(option: &VanillaOption, process: &Arc<GeneralizedBlackScholesProcess>) -> OptionResults {
    AnalyticEuropeanEngine::new(Arc::clone(process))
        .calculate(option)
        .unwrap()
}

/// C++ `relativeError`.
fn relative_error(x1: Real, x2: Real, reference: Real) -> Real {
    if reference == 0.0 {
        (x1 - x2).abs()
    } else {
        (x1 - x2).abs() / reference
    }
}

/// `(type, strike, spot, q, r, t, vol, value)`.
type EuropeanOptionData = (OptionType, Real, Real, Real, Real, Real, Real, Real);

#[test]
fn test_values() {
    use OptionType::{Call, Put};
    // Haug, "Option pricing formulas", McGraw-Hill 1998, pp. 2-8, 24, 27
    let values: [EuropeanOptionData; 43] = [
        (Call, 65.00, 60.00, 0.00, 0.08, 0.25, 0.30, 2.1334),
        (Put, 95.00, 100.00, 0.05, 0.10, 0.50, 0.20, 2.4648),
        (Put, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28, 1.7011),
        (Call, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28, 1.7011),
        (Call, 1.60, 1.56, 0.08, 0.06, 0.50, 0.12, 0.0291),
        (Put, 70.00, 75.00, 0.05, 0.10, 0.50, 0.35, 4.0870),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0205),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 9.9413),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 0.3150),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3556),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 0.9474),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1381),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 0.8069),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.5769),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 2.7026),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 12.7857),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 4.9329),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.3086),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 9.9210),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0408),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 10.2155),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 0.4551),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 10.8479),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 1.2376),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 10.3192),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 1.0646),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 12.2149),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 3.2734),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 14.4452),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 5.7963),
        (Call, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35, 5.0975),
    ];
    let today = today();
    for (i, &(t, strike, s, q, r, tau, v, expected)) in values.iter().enumerate() {
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(t, strike), time_to_days(today, tau));
        let p = process(today, s, q, r, v);
        let calculated = price(&option, &p).npv();
        assert!(
            (calculated - expected).abs() <= 1.0e-4,
            "{i}: {t} K={strike}: {calculated} vs {expected}"
        );
        let fd = FdBlackScholesVanillaEngine::new(p)
            .with_t_grid(200)
            .with_x_grid(400)
            .calculate(&option)
            .unwrap()
            .npv();
        assert!(
            (fd - expected).abs() <= 1.0e-3,
            "{i}: FD {t} K={strike}: {fd} vs {expected}"
        );
    }
}

#[test]
fn test_greek_values() {
    use OptionType::{Call, Put};
    type Greek = fn(&OptionResults) -> Real;
    // Haug, "Option pricing formulas", McGraw-Hill 1998, pp. 11-16
    let values: [(&str, Greek, EuropeanOptionData); 11] = [
        (
            "delta",
            |r| r.delta().unwrap(),
            (Call, 100.0, 105.0, 0.10, 0.10, 0.5, 0.36, 0.5946),
        ),
        (
            "delta",
            |r| r.delta().unwrap(),
            (Put, 100.0, 105.0, 0.10, 0.10, 0.5, 0.36, -0.3566),
        ),
        (
            "elasticity",
            |r| r.elasticity().unwrap(),
            (Put, 100.0, 105.0, 0.10, 0.10, 0.5, 0.36, -4.8775),
        ),
        (
            "gamma",
            |r| r.gamma().unwrap(),
            (Call, 60.0, 55.0, 0.00, 0.10, 0.75, 0.30, 0.0278),
        ),
        (
            "gamma",
            |r| r.gamma().unwrap(),
            (Put, 60.0, 55.0, 0.00, 0.10, 0.75, 0.30, 0.0278),
        ),
        (
            "vega",
            |r| r.vega().unwrap(),
            (Call, 60.0, 55.0, 0.00, 0.10, 0.75, 0.30, 18.9358),
        ),
        (
            "vega",
            |r| r.vega().unwrap(),
            (Put, 60.0, 55.0, 0.00, 0.10, 0.75, 0.30, 18.9358),
        ),
        (
            "theta",
            |r| r.theta().unwrap(),
            (Put, 405.0, 430.0, 0.05, 0.07, 1.0 / 12.0, 0.20, -31.1924),
        ),
        (
            "theta per day",
            |r| r.theta_per_day().unwrap(),
            (Put, 405.0, 430.0, 0.05, 0.07, 1.0 / 12.0, 0.20, -0.0855),
        ),
        (
            "rho",
            |r| r.rho().unwrap(),
            (Call, 75.0, 72.0, 0.00, 0.09, 1.0, 0.19, 38.7325),
        ),
        (
            "dividend rho",
            |r| r.dividend_rho().unwrap(),
            (Put, 490.0, 500.0, 0.05, 0.08, 0.25, 0.15, 42.2254),
        ),
    ];
    let today = today();
    for (name, greek, (t, strike, s, q, r, tau, v, expected)) in values {
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(t, strike), time_to_days(today, tau));
        let calculated = greek(&price(&option, &process(today, s, q, r, v)));
        assert!(
            (calculated - expected).abs() <= 1.0e-4,
            "{t} {name}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_greeks() {
    let tolerance = 1.0e-5;
    let strikes = [50.0, 99.5, 100.0, 100.5, 150.0];
    let u = 100.0;
    let today = today();
    for t in [OptionType::Call, OptionType::Put] {
        for strike in strikes {
            for residual_time in [1.0, 2.0] {
                let ex_date = time_to_days(today, residual_time);
                let payoffs: [StrikedPayoff; 4] = [
                    PlainVanillaPayoff::new(t, strike).into(),
                    CashOrNothingPayoff::new(t, strike, 100.0).into(),
                    AssetOrNothingPayoff::new(t, strike).into(),
                    GapPayoff::new(t, strike, 100.0).into(),
                ];
                for payoff in payoffs {
                    let option = VanillaOption::european(payoff, ex_date);
                    for q in [0.04, 0.05, 0.06] {
                        for r in [0.01, 0.05, 0.15] {
                            for v in [0.11, 0.50, 1.20] {
                                check_greeks(&option, today, u, q, r, v, tolerance);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn check_greeks(
    option: &VanillaOption,
    today: Date,
    u: Real,
    q: Real,
    r: Real,
    v: Real,
    tol: Real,
) {
    let npv = |d: Date, s: Real, q: Real, r: Real, v: Real| price(option, &process(d, s, q, r, v));
    let base = npv(today, u, q, r, v);
    if base.npv() <= u * 1.0e-5 {
        return;
    }
    let mut calculated = BTreeMap::new();
    calculated.insert("delta", base.delta().unwrap());
    calculated.insert("gamma", base.gamma().unwrap());
    calculated.insert("theta", base.theta().unwrap());
    calculated.insert("rho", base.rho().unwrap());
    calculated.insert("divRho", base.dividend_rho().unwrap());
    calculated.insert("vega", base.vega().unwrap());

    let mut expected = BTreeMap::new();
    let du = u * 1.0e-4;
    let (up, down) = (npv(today, u + du, q, r, v), npv(today, u - du, q, r, v));
    expected.insert("delta", (up.npv() - down.npv()) / (2.0 * du));
    expected.insert(
        "gamma",
        (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du),
    );
    let dr = r * 1.0e-4;
    expected.insert(
        "rho",
        (npv(today, u, q, r + dr, v).npv() - npv(today, u, q, r - dr, v).npv()) / (2.0 * dr),
    );
    let dq = q * 1.0e-4;
    expected.insert(
        "divRho",
        (npv(today, u, q + dq, r, v).npv() - npv(today, u, q - dq, r, v).npv()) / (2.0 * dq),
    );
    let dv = v * 1.0e-4;
    expected.insert(
        "vega",
        (npv(today, u, q, r, v + dv).npv() - npv(today, u, q, r, v - dv).npv()) / (2.0 * dv),
    );
    // C++ moves the global evaluation date; the flat curves float with it
    let dt = dc().year_fraction(today - 1, today + 1);
    expected.insert(
        "theta",
        (npv(today + 1, u, q, r, v).npv() - npv(today - 1, u, q, r, v).npv()) / dt,
    );

    for (greek, calc) in &calculated {
        let expct = expected[greek];
        let error = relative_error(expct, *calc, u);
        assert!(
            error <= tol,
            "{:?} {greek}: q={q} r={r} v={v}: expected {expct}, calculated {calc}, error {error}",
            option.payoff()
        );
    }
}

#[test]
fn test_implied_vol() {
    let (max_evaluations, tolerance) = (100, 1.0e-6);
    let today = today();
    for t in [OptionType::Call, OptionType::Put] {
        for strike in [90.0, 99.5, 100.0, 100.5, 110.0] {
            for length in [36, 180, 360, 1080] {
                let option =
                    VanillaOption::european(PlainVanillaPayoff::new(t, strike), today + length);
                for u in [90.0, 95.0, 99.9, 100.0, 100.1, 105.0, 110.0] {
                    for q in [0.01, 0.05, 0.10] {
                        for r in [0.01, 0.05, 0.10] {
                            for v in [0.01, 0.20, 0.30, 0.70, 0.90] {
                                let value = price(&option, &process(today, u, q, r, v)).npv();
                                if value == 0.0 {
                                    continue;
                                }
                                // shift the guess; skip if the price is flat in vol
                                let shifted = price(&option, &process(today, u, q, r, v * 0.5));
                                if (value - shifted.npv()).abs() <= 1.0e-12 {
                                    continue;
                                }
                                // C++ passes the process holding the shifted vol
                                let implied_vol = vanilla_implied_volatility(
                                    &option,
                                    value,
                                    &process(today, u, q, r, v * 0.5),
                                    tolerance,
                                    max_evaluations,
                                    1.0e-7,
                                    4.0,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("{t} K={strike} {length}d u={u} q={q} r={r} v={v}: {e}")
                                });
                                if (implied_vol - v).abs() > tolerance {
                                    // the difference might not matter
                                    let value2 =
                                        price(&option, &process(today, u, q, r, implied_vol)).npv();
                                    let error = relative_error(value, value2, u);
                                    assert!(
                                        error <= tolerance,
                                        "{t} K={strike} {length}d u={u} q={q} r={r} v={v}: \
                                         implied {implied_vol}, error {error}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The value-checking part of C++ `testImpliedVolContainment`. Its observer checks
/// (no notification reaches another option; a vol change does) have no counterpart:
/// instruments are immutable and nothing is observed.
#[test]
fn test_implied_vol_containment() {
    let today = today();
    let process = process(today, 100.0, 0.05, 0.03, 0.20);
    let ex_date = today + Period::new(1, TimeUnit::Years);
    let option1 =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 100.0), ex_date);
    let option2 = option1.clone();
    let ref_value = price(&option2, &process).npv();

    vanilla_implied_volatility(
        &option1,
        ref_value * 1.5,
        &process,
        1.0e-6,
        100,
        1.0e-7,
        4.0,
    )
    .unwrap();
    assert!((price(&option2, &process).npv() - ref_value).abs() < 1.0e-8);

    let bumped = process_with_vol(today, 0.20 * 1.5);
    assert!((price(&option2, &bumped).npv() - ref_value).abs() > 1.0e-8);
}

fn process_with_vol(today: Date, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process(today, 100.0, 0.05, 0.03, v)
}

#[test]
fn test_analytic_engine_discount_curve() {
    let today = today();
    let process = process(today, 1000.0, 0.01, 0.015, 0.02);
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 1025.0),
        today + Period::new(1, TimeUnit::Years),
    );
    let single = AnalyticEuropeanEngine::new(Arc::clone(&process));
    let disc = |rate: Real| Arc::new(FlatForward::continuous(today, rate, dc()).unwrap());
    let multi = AnalyticEuropeanEngine::with_discount_curve(Arc::clone(&process), disc(0.015));
    let npv_single = single.calculate(&option).unwrap().npv();
    let npv_multi = multi.calculate(&option).unwrap().npv();
    // C++ BOOST_CHECK_EQUAL: same curve data, so bit-identical
    assert!(
        npv_single.to_bits() == npv_multi.to_bits(),
        "{npv_single} vs {npv_multi}"
    );
    let multi = AnalyticEuropeanEngine::with_discount_curve(Arc::clone(&process), disc(0.023));
    let npv_multi = multi.calculate(&option).unwrap().npv();
    assert!((npv_single - npv_multi).abs() > 0.0);
}

/// Not in C++ here: an option past its exercise date is worth nothing with zero
/// Greeks (C++ `Instrument::NPV` with `setupExpired`), and an expired option has no
/// implied volatility.
#[test]
fn test_expired_option() {
    let today = today();
    let process = process(today, 100.0, 0.05, 0.03, 0.20);
    let option =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 90.0), today - 1);
    let results = price(&option, &process);
    assert!(results.npv().abs() < 1e-15 && results.delta().unwrap().abs() < 1e-15);
    let err = vanilla_implied_volatility(&option, 1.0, &process, 1e-6, 100, 1e-7, 4.0);
    assert!(err.unwrap_err().to_string().contains("expired"));
}

/// Not in C++: with a separate discount curve the forward still comes from the
/// risk-free curve, and only the discounting moves (C++ only checks that the value
/// changes).
#[test]
fn test_analytic_engine_discount_curve_value() {
    use rustingale_termstructures::black_formula::black_formula;
    let today = today();
    let process = process(today, 1000.0, 0.01, 0.015, 0.02);
    let ex_date = today + Period::new(1, TimeUnit::Years);
    let option =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 1025.0), ex_date);
    let disc = Arc::new(FlatForward::continuous(today, 0.023, dc()).unwrap());
    let npv = AnalyticEuropeanEngine::with_discount_curve(Arc::clone(&process), disc)
        .calculate(&option)
        .unwrap()
        .npv();
    let tau = dc().year_fraction(today, ex_date);
    let forward = 1000.0 * ((0.015 - 0.01) * tau).exp();
    let expected = black_formula(
        OptionType::Call,
        1025.0,
        forward,
        0.02 * tau.sqrt(),
        (-0.023 * tau).exp(),
        0.0,
    )
    .unwrap();
    assert!((npv - expected).abs() < 1e-10, "{npv} vs {expected}");
}

/// Not in C++: rho, dividend rho and vega each use their own curve's day counter.
/// The risk-free curve here is Actual/365, the others Actual/360; each sensitivity
/// must match a finite difference of the curve's own rate.
#[test]
fn test_greeks_with_different_day_counters() {
    use rustingale_time::daycounters::Actual365Fixed;
    let today = today();
    let a365 = DayCounter::new(Actual365Fixed::new());
    let market = |q: Real, r: Real, v: Real| {
        Arc::new(
            GeneralizedBlackScholesProcess::with_constant_vol(
                SimpleQuote::new(100.0).into_arc(),
                Arc::new(FlatForward::continuous(today, q, dc()).unwrap()),
                Arc::new(FlatForward::continuous(today, r, a365.clone()).unwrap()),
                Arc::new(BlackConstantVol::new(
                    today,
                    Calendar::new(NullCalendar::new()),
                    v,
                    dc(),
                )),
            )
            .unwrap(),
        )
    };
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 105.0),
        today + Period::new(2, TimeUnit::Years),
    );
    let (q, r, v) = (0.03, 0.05, 0.25);
    let base = price(&option, &market(q, r, v));
    let fd = |f: &dyn Fn(Real) -> Arc<GeneralizedBlackScholesProcess>, x: Real| {
        let h = x * 1e-4;
        (price(&option, &f(x + h)).npv() - price(&option, &f(x - h)).npv()) / (2.0 * h)
    };
    let rho = fd(&|x| market(q, x, v), r);
    let div_rho = fd(&|x| market(x, r, v), q);
    let vega = fd(&|x| market(q, r, x), v);
    assert!(
        (base.rho().unwrap() - rho).abs() < 1e-5,
        "rho {} vs {rho}",
        base.rho().unwrap()
    );
    assert!(
        (base.dividend_rho().unwrap() - div_rho).abs() < 1e-5,
        "div rho"
    );
    assert!((base.vega().unwrap() - vega).abs() < 1e-5, "vega");
}

/// Not in C++: an option expiring on the evaluation date is not yet expired (C++
/// `isExpired` excludes reference-date events) and is worth its intrinsic value.
#[test]
fn test_option_expiring_today() {
    let today = today();
    let process = process(today, 100.0, 0.05, 0.03, 0.20);
    let option = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 90.0), today);
    let npv = price(&option, &process).npv();
    assert!((npv - 10.0).abs() < 1e-12, "{npv}");
}

/// C++ `testEngineConsistency` against the analytic engine, for value and (with
/// `test_greeks`) delta, gamma and theta, as relative errors on the spot.
fn test_engine_consistency(
    engine: &dyn Fn(
        Arc<GeneralizedBlackScholesProcess>,
    ) -> Box<dyn PricingEngine<VanillaOption, Results = OptionResults>>,
    tolerance: &[(&str, Real)],
    test_greeks: bool,
) {
    let tolerance: BTreeMap<&str, Real> = tolerance.iter().copied().collect();
    let today = today();
    let u = 100.0;
    for t in [OptionType::Call, OptionType::Put] {
        for strike in [75.0, 100.0, 125.0] {
            let option = VanillaOption::european(PlainVanillaPayoff::new(t, strike), today + 360);
            for q in [0.00, 0.05] {
                for r in [0.01, 0.05, 0.15] {
                    for v in [0.11, 0.50, 1.20] {
                        let p = process(today, u, q, r, v);
                        let reference = price(&option, &p);
                        let calculated = engine(p).calculate(&option).unwrap();
                        let mut pairs = vec![("value", reference.npv(), calculated.npv())];
                        if test_greeks && calculated.npv() > u * 1.0e-5 {
                            pairs.push((
                                "delta",
                                reference.delta().unwrap(),
                                calculated.delta().unwrap(),
                            ));
                            pairs.push((
                                "gamma",
                                reference.gamma().unwrap(),
                                calculated.gamma().unwrap(),
                            ));
                            pairs.push((
                                "theta",
                                reference.theta().unwrap(),
                                calculated.theta().unwrap(),
                            ));
                        }
                        for (greek, expct, calcl) in pairs {
                            let error = relative_error(expct, calcl, u);
                            assert!(
                                error <= tolerance[greek],
                                "{t} K={strike} q={q} r={r} v={v} {greek}: \
                                 expected {expct}, calculated {calcl}, error {error}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn binomial(
    tree: BinomialTreeType,
    steps: usize,
) -> impl Fn(
    Arc<GeneralizedBlackScholesProcess>,
) -> Box<dyn PricingEngine<VanillaOption, Results = OptionResults>> {
    move |p| Box::new(BinomialVanillaEngine::new(p, tree, steps).unwrap())
}

fn binomial_tolerance(value: Real) -> [(&'static str, Real); 4] {
    [
        ("value", value),
        ("delta", 1.0e-3),
        ("gamma", 1.0e-4),
        ("theta", 0.03),
    ]
}

#[test]
fn test_jr_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::JarrowRudd, 251),
        &binomial_tolerance(0.002),
        true,
    );
}

#[test]
fn test_crr_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::CoxRossRubinstein, 501),
        &binomial_tolerance(0.02),
        true,
    );
}

#[test]
fn test_eqp_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::AdditiveEqp, 501),
        &binomial_tolerance(0.02),
        true,
    );
}

#[test]
fn test_tgeo_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::Trigeorgis, 251),
        &binomial_tolerance(0.002),
        true,
    );
}

#[test]
fn test_tian_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::Tian, 251),
        &binomial_tolerance(0.002),
        true,
    );
}

#[test]
fn test_lr_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::LeisenReimer, 251),
        &binomial_tolerance(1.0e-6),
        true,
    );
}

#[test]
fn test_joshi_binomial_engines() {
    test_engine_consistency(
        &binomial(BinomialTreeType::Joshi4, 251),
        &binomial_tolerance(1.0e-7),
        true,
    );
}

fn a365_market(today: Date, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    use rustingale_time::daycounters::Actual365Fixed;
    process_dc(
        today,
        100.0,
        q,
        r,
        v,
        &DayCounter::new(Actual365Fixed::new()),
    )
}

fn error_message(result: rustingale_core::Result<OptionResults>) -> String {
    result.map(|r| r.npv()).unwrap_err().to_string()
}

#[test]
fn test_far_out_of_the_money_binomial_engines() {
    let today = Date::new(15, Month::August, 2026).unwrap();
    let p = a365_market(today, 0.01, 0.03, 0.15);
    let exercise = today + Period::new(1, TimeUnit::Days);
    let option = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Put, 500.0), exercise);
    let steps = 801;
    let expected = price(&option, &p).npv();
    let lr =
        BinomialVanillaEngine::new(Arc::clone(&p), BinomialTreeType::LeisenReimer, steps).unwrap();
    let calculated = lr.calculate(&option).unwrap().npv();
    assert!(
        (calculated - expected).abs() <= 1.0e-6 * expected,
        "{calculated} vs {expected}"
    );

    // the Joshi up probability is an asymptotic series, and diverges this far
    // from the money
    let joshi =
        BinomialVanillaEngine::new(Arc::clone(&p), BinomialTreeType::Joshi4, steps).unwrap();
    let message = error_message(joshi.calculate(&option));
    assert!(message.contains("invalid up probability"), "{message}");

    // the other direction rounds the Leisen-Reimer up probability to one
    let deep = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 20.0), exercise);
    let message = error_message(lr.calculate(&deep));
    assert!(message.contains("invalid up probability"), "{message}");
}

#[test]
fn test_large_drift_binomial_engines() {
    let today = Date::new(15, Month::August, 2026).unwrap();
    let p = a365_market(today, 0.0, 0.10, 0.02);
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 100.0),
        today + Period::new(1, TimeUnit::Years),
    );
    let expected = price(&option, &p).npv();
    // at ten steps 4*variance is below 3*drift^2: no real equal-probability up step
    let eqp =
        BinomialVanillaEngine::new(Arc::clone(&p), BinomialTreeType::AdditiveEqp, 10).unwrap();
    let message = error_message(eqp.calculate(&option));
    assert!(message.contains("more steps are needed"), "{message}");
    let eqp =
        BinomialVanillaEngine::new(Arc::clone(&p), BinomialTreeType::AdditiveEqp, 501).unwrap();
    let calculated = eqp.calculate(&option).unwrap().npv();
    assert!(
        (calculated - expected).abs() <= 0.02 * expected,
        "{calculated} vs {expected}"
    );
}

#[test]
fn test_binomial_greeks_with_coincident_nodes() {
    // at low vol deep in the money the Leisen-Reimer up probability is
    // 0.99999999999999645 and the up and down factors round to one double
    let today = today();
    let p = process(today, 100.0, 0.0, 0.0, 0.01);
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 20.0),
        today + Period::new(1, TimeUnit::Years),
    );
    let results = BinomialVanillaEngine::new(Arc::clone(&p), BinomialTreeType::LeisenReimer, 801)
        .unwrap()
        .calculate(&option)
        .unwrap();
    let reference = price(&option, &p).npv();
    // BOOST_CHECK_CLOSE is a percentage tolerance
    assert!(
        (results.npv() - reference).abs() <= 1.0e-10 * reference.abs(),
        "{}",
        results.npv()
    );
    for (name, r) in [
        ("delta", results.delta()),
        ("gamma", results.gamma()),
        ("theta", results.theta()),
    ] {
        let message = r.unwrap_err().to_string();
        assert!(
            message.contains(&format!("{name} not provided")),
            "{message}"
        );
    }
}

#[test]
fn test_fd_engines() {
    test_engine_consistency(
        &|p| {
            Box::new(
                FdBlackScholesVanillaEngine::new(p)
                    .with_t_grid(500)
                    .with_x_grid(500),
            )
        },
        &[
            ("value", 1.0e-4),
            ("delta", 1.0e-6),
            ("gamma", 1.0e-6),
            ("theta", 1.0e-3),
        ],
        true,
    );
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn fd(
    process: &Arc<GeneralizedBlackScholesProcess>,
    t_grid: usize,
    x_grid: usize,
    scheme: FdmSchemeDesc,
) -> FdBlackScholesVanillaEngine {
    FdBlackScholesVanillaEngine::new(Arc::clone(process))
        .with_t_grid(t_grid)
        .with_x_grid(x_grid)
        .with_scheme(scheme)
}

#[test]
fn test_pde_schemes() {
    let today = Date::new(18, Month::February, 2018).unwrap();
    let p = process_dc(today, 100.0, 0.06, 0.10, 0.35, &a365());
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Put, 100.0),
        today + Period::new(6, TimeUnit::Months),
    );
    let expected = price(&option, &p).npv();
    // Crank-Nicolson and Douglas are the same scheme in one dimension
    let engines = [
        ("Douglas", fd(&p, 15, 100, FdmSchemeDesc::douglas())),
        (
            "Crank-Nicolson",
            fd(&p, 15, 100, FdmSchemeDesc::crank_nicolson()),
        ),
        (
            "Implicit-Euler",
            fd(&p, 500, 100, FdmSchemeDesc::implicit_euler()),
        ),
        (
            "Explicit-Euler",
            fd(&p, 1000, 100, FdmSchemeDesc::explicit_euler()),
        ),
        (
            "Method-of-Lines",
            fd(&p, 1, 100, FdmSchemeDesc::method_of_lines(0.001, 0.01)),
        ),
        ("Hundsdorfer", fd(&p, 10, 100, FdmSchemeDesc::hundsdorfer())),
        ("Craig-Sneyd", fd(&p, 10, 100, FdmSchemeDesc::craig_sneyd())),
        (
            "Modified Craig-Sneyd",
            fd(&p, 15, 100, FdmSchemeDesc::modified_craig_sneyd()),
        ),
        ("TR-BDF2", fd(&p, 15, 100, FdmSchemeDesc::tr_bdf2())),
    ];
    for (name, engine) in engines {
        let calculated = engine.calculate(&option).unwrap().npv();
        let diff = (expected - calculated).abs();
        assert!(
            diff <= 0.006,
            "{name}: calculated {calculated}, expected {expected}, difference {diff}"
        );
    }
}

#[test]
fn test_fd_engine_with_non_constant_parameters() {
    let today = today();
    let dc = dc();
    let r_ts = Arc::new(
        ForwardCurve::new(
            vec![today, today + 90, today + 180, today + 270, today + 360],
            vec![0.0, 0.001, 0.002, 0.005, 0.01],
            dc.clone(),
        )
        .unwrap(),
    );
    let vol = Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        0.20,
        dc,
    ));
    let p = Arc::new(
        BlackScholesProcess::with_constant_vol(SimpleQuote::new(190.0).into_arc(), r_ts, vol)
            .unwrap()
            .into_inner(),
    );
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 190.0),
        today + 360,
    );
    let expected = price(&option, &p).npv();
    let calculated = fd(&p, 200, 201, FdmSchemeDesc::douglas())
        .calculate(&option)
        .unwrap()
        .npv();
    let error = (expected - calculated).abs();
    assert!(
        error <= 0.01,
        "expected {expected}, calculated {calculated}"
    );
}

#[test]
fn test_douglas_vs_crank_nicolson() {
    let today = Date::new(5, Month::October, 2018).unwrap();
    let p = process_dc(today, 100.0, 0.02, 0.075, 0.25, &a365());
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Put, 102.0),
        today + Period::new(6, TimeUnit::Months),
    );
    let npv = price(&option, &p).npv();
    // C++ steps theta by 0.1 from 0.2 while theta < 0.81
    for theta in (2..=8).map(|i| Real::from(i) / 10.0) {
        let cn = fd(
            &p,
            500,
            100,
            FdmSchemeDesc::new(FdmSchemeType::CrankNicolson, theta, 0.0),
        )
        .calculate(&option)
        .unwrap()
        .npv();
        assert!(
            (cn - npv).abs() <= 1e-2,
            "theta {theta}: Crank-Nicolson {cn}, analytic {npv}"
        );
        let douglas = fd(
            &p,
            500,
            100,
            FdmSchemeDesc::new(FdmSchemeType::Douglas, theta, 0.0),
        )
        .calculate(&option)
        .unwrap()
        .npv();
        assert!(
            (cn - douglas).abs() <= 1e-12,
            "theta {theta}: Douglas {douglas}, Crank-Nicolson {cn}"
        );
    }
}

/// C++ `testLocalVolatility` market: a zero curve and a bicubic Black variance
/// surface on 5 July 2002, spot 4500. Returns the process, the curve dates and
/// the surface strikes.
fn local_vol_market() -> (Arc<GeneralizedBlackScholesProcess>, Vec<Date>, Vec<Real>) {
    let settlement = Date::new(5, Month::July, 2002).unwrap();
    let dc = a365();
    let t = [13, 41, 75, 165, 256, 345, 524, 703];
    let r = [
        0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401,
    ];
    let mut dates = vec![settlement];
    let mut rates = vec![0.0357];
    dates.extend(t.iter().map(|&d| settlement + d));
    rates.extend(r);
    let r_ts = Arc::new(ZeroCurve::new(dates.clone(), rates, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(settlement, 0.0, dc.clone()).unwrap());

    let strikes = vec![
        100.0, 500.0, 2000.0, 3400.0, 3600.0, 3800.0, 4000.0, 4200.0, 4400.0, 4500.0, 4600.0,
        4800.0, 5000.0, 5200.0, 5400.0, 5600.0, 7500.0, 10000.0, 20000.0, 30000.0,
    ];
    #[rustfmt::skip]
    let v = [
        1.015873, 1.015873, 1.015873, 0.89729, 0.796493, 0.730914, 0.631335, 0.568895,
        0.711309, 0.711309, 0.711309, 0.641309, 0.635593, 0.583653, 0.508045, 0.463182,
        0.516034, 0.500534, 0.500534, 0.500534, 0.448706, 0.416661, 0.375470, 0.353442,
        0.516034, 0.482263, 0.447713, 0.387703, 0.355064, 0.337438, 0.316966, 0.306859,
        0.497587, 0.464373, 0.430764, 0.374052, 0.344336, 0.328607, 0.310619, 0.301865,
        0.479511, 0.446815, 0.414194, 0.361010, 0.334204, 0.320301, 0.304664, 0.297180,
        0.461866, 0.429645, 0.398092, 0.348638, 0.324680, 0.312512, 0.299082, 0.292785,
        0.444801, 0.413014, 0.382634, 0.337026, 0.315788, 0.305239, 0.293855, 0.288660,
        0.428604, 0.397219, 0.368109, 0.326282, 0.307555, 0.298483, 0.288972, 0.284791,
        0.420971, 0.389782, 0.361317, 0.321274, 0.303697, 0.295302, 0.286655, 0.282948,
        0.413749, 0.382754, 0.354917, 0.316532, 0.300016, 0.292251, 0.284420, 0.281164,
        0.400889, 0.370272, 0.343525, 0.307904, 0.293204, 0.286549, 0.280189, 0.277767,
        0.390685, 0.360399, 0.334344, 0.300507, 0.287149, 0.281380, 0.276271, 0.274588,
        0.383477, 0.353434, 0.327580, 0.294408, 0.281867, 0.276746, 0.272655, 0.271617,
        0.379106, 0.349214, 0.323160, 0.289618, 0.277362, 0.272641, 0.269332, 0.268846,
        0.377073, 0.347258, 0.320776, 0.286077, 0.273617, 0.269057, 0.266293, 0.266265,
        0.399925, 0.369232, 0.338895, 0.289042, 0.265509, 0.255589, 0.249308, 0.249665,
        0.423432, 0.406891, 0.373720, 0.314667, 0.281009, 0.263281, 0.246451, 0.242166,
        0.453704, 0.453704, 0.453704, 0.381255, 0.334578, 0.305527, 0.268909, 0.251367,
        0.517748, 0.517748, 0.517748, 0.416577, 0.364770, 0.331595, 0.287423, 0.264285,
    ];
    let n_dates = dates.len() - 1;
    let matrix = Matrix::from_fn(strikes.len(), n_dates, |i, j| v[i * n_dates + j]);
    let mut vol_ts = BlackVarianceSurface::new(
        settlement,
        Calendar::new(Target::new()),
        &dates[1..],
        strikes.clone(),
        &matrix,
        dc,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();
    vol_ts.set_interpolation(&Bicubic).unwrap();
    let p = Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(4500.0).into_arc(),
        q_ts,
        r_ts,
        Arc::new(vol_ts),
    ));

    (p, dates, strikes)
}

#[test]
fn test_local_volatility() {
    let (p, dates, strikes) = local_vol_market();
    let schemes = [
        ("Douglas", FdmSchemeDesc::douglas()),
        ("Crank-Nicolson", FdmSchemeDesc::crank_nicolson()),
        ("Mod. Craig-Sneyd", FdmSchemeDesc::modified_craig_sneyd()),
    ];
    let tol = 0.001;
    for &ex_date in dates.iter().skip(2).step_by(2) {
        for &strike in strikes[..strikes.len() - 5].iter().skip(3).step_by(5) {
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, strike), ex_date);
            let expected = price(&option, &p);
            let calculated = fd(&p, 200, 400, FdmSchemeDesc::douglas())
                .calculate(&option)
                .unwrap();
            for (greek, e, c) in [
                ("NPV", expected.npv(), calculated.npv()),
                (
                    "delta",
                    expected.delta().unwrap(),
                    calculated.delta().unwrap(),
                ),
                (
                    "gamma",
                    expected.gamma().unwrap(),
                    calculated.gamma().unwrap(),
                ),
            ] {
                assert!(
                    (e - c).abs() <= tol * e,
                    "K={strike} {ex_date}: {greek} {c} vs {e}"
                );
            }
            // local vol pricing; delta and gamma are model implied and differ
            for (name, scheme) in schemes {
                let local = fd(&p, 25, 100, scheme)
                    .with_volatility(FdmBlackScholesVolatility::Local {
                        illegal_local_vol_overwrite: Some(0.35),
                    })
                    .calculate(&option)
                    .unwrap()
                    .npv();
                assert!(
                    (expected.npv() - local).abs() <= tol * expected.npv(),
                    "K={strike} {ex_date} {name}: local vol {local} vs {}",
                    expected.npv()
                );
            }
        }
    }
}

/// Rust-only: the FD engine's early-exercise paths and the American implied vol
/// (C++ `VanillaOption::impliedVolatility` reprices with a default
/// `FdBlackScholesVanillaEngine`). An American put is worth more than the European
/// one, a Bermudan put with only the expiry date is worth the European one (up
/// to cell averaging at the strike), and
/// the implied vol of an American price recovers the vol that produced it.
#[test]
fn test_fd_early_exercise_and_american_implied_vol() {
    let today = today();
    let expiry = today + 360;
    let p = process(today, 100.0, 0.0, 0.08, 0.30);
    let payoff = PlainVanillaPayoff::new(OptionType::Put, 110.0);
    let european = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
        .calculate(&VanillaOption::european(payoff, expiry))
        .unwrap()
        .npv();
    let bermudan = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
        .calculate(&VanillaOption::new(
            payoff,
            Exercise::bermudan(vec![expiry], false).unwrap(),
        ))
        .unwrap()
        .npv();
    // exercising at maturity floors the cell-averaged payoff at the pointwise one
    // around the strike, as in C++, so the two differ slightly
    assert!(
        (bermudan - european).abs() < 1e-5,
        "{bermudan} vs {european}"
    );
    let american_option =
        VanillaOption::new(payoff, Exercise::american(today, expiry, false).unwrap());
    let american = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
        .calculate(&american_option)
        .unwrap()
        .npv();
    assert!(american > european + 0.1, "{american} vs {european}");
    assert!(american >= 10.0, "below intrinsic: {american}");

    let vol =
        vanilla_implied_volatility(&american_option, american, &p, 1e-6, 100, 1e-7, 4.0).unwrap();
    assert!((vol - 0.30).abs() < 1e-4, "{vol}");
}

#[test]
fn test_integral_engines() {
    test_engine_consistency(
        &|p| Box::new(IntegralEngine::new(p)),
        &[("value", 0.0001)],
        false,
    );
}

#[test]
fn test_implied_vol_with_dividends() {
    let max_evaluations = 100;
    let tolerance = 1.0e-6;
    let today = today();
    for t in [OptionType::Call, OptionType::Put] {
        for strike in [90.0, 99.5, 100.0, 100.5, 110.0] {
            for length in [36, 180, 360, 1080] {
                let option =
                    VanillaOption::european(PlainVanillaPayoff::new(t, strike), today + length);
                let dividends = dividend_vector(&[today + length / 2], &[1.0]).unwrap();
                let npv = |p: &Arc<GeneralizedBlackScholesProcess>| {
                    AnalyticDividendEuropeanEngine::new(Arc::clone(p), dividends.clone())
                        .calculate(&option)
                        .unwrap()
                        .npv()
                };
                for u in [90.0, 95.0, 99.9, 100.0, 100.1, 105.0, 110.0] {
                    for q in [0.01, 0.05, 0.10] {
                        for r in [0.01, 0.05, 0.10] {
                            for v in [0.01, 0.20, 0.30, 0.70, 0.90] {
                                let value = npv(&process(today, u, q, r, v));
                                if value == 0.0 {
                                    continue;
                                }
                                // shift guess somehow
                                let shifted = process(today, u, q, r, v * 0.5);
                                if (value - npv(&shifted)).abs() <= 1.0e-12 {
                                    // flat price vs vol: pointless (and numerically
                                    // unstable) to solve
                                    continue;
                                }
                                let impl_vol = vanilla_implied_volatility_with_dividends(
                                    &option,
                                    value,
                                    &shifted,
                                    &dividends,
                                    tolerance,
                                    max_evaluations,
                                    1.0e-7,
                                    4.0,
                                )
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{t} K={strike} days={length} u={u} q={q} r={r} v={v} \
                                         value={value}: {e}"
                                    )
                                });
                                if (impl_vol - v).abs() > tolerance {
                                    // the difference might not matter
                                    let value2 = npv(&process(today, u, q, r, impl_vol));
                                    let error = relative_error(value, value2, u);
                                    assert!(
                                        error <= tolerance,
                                        "{t} K={strike} days={length} u={u} q={q} r={r} v={v}: \
                                         implied {impl_vol}, price {value} vs {value2}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Rust-only: `AnalyticDividendEuropeanEngine` Greeks against bump-and-reprice
/// (the dividend terms of theta and rho included). Its value is checked against
/// the escrowed-dividend FD model in `dividendoption.cpp`; the spot-dividend FD
/// model ported here is a different model (about 1% apart on this market).
#[test]
fn test_analytic_dividend_engine_greeks() {
    let today = today();
    let (u, q, r, v) = (100.0, 0.03, 0.06, 0.25);
    let div_date = today + 120;
    let dividends = dividend_vector(&[div_date], &[3.0]).unwrap();
    let expiry = today + 360;
    for t in [OptionType::Call, OptionType::Put] {
        let option = VanillaOption::european(PlainVanillaPayoff::new(t, 100.0), expiry);
        let price_on = |today: Date, u: Real, r: Real, v: Real| {
            AnalyticDividendEuropeanEngine::new(process(today, u, q, r, v), dividends.clone())
                .calculate(&option)
                .unwrap()
        };
        let base = price_on(today, u, r, v);
        let value = base.npv();

        let du = 1e-3 * u;
        let (up, down) = (
            price_on(today, u + du, r, v).npv(),
            price_on(today, u - du, r, v).npv(),
        );
        let delta = (up - down) / (2.0 * du);
        let gamma = (up - 2.0 * value + down) / (du * du);
        let h = 1e-5;
        let rho =
            (price_on(today, u, r + h, v).npv() - price_on(today, u, r - h, v).npv()) / (2.0 * h);
        let vega =
            (price_on(today, u, r, v + h).npv() - price_on(today, u, r, v - h).npv()) / (2.0 * h);
        // theta: one day later with the same dividend and expiry dates; Actual/360
        let theta = (price_on(today + 1, u, r, v).npv() - price_on(today - 1, u, r, v).npv())
            / (2.0 / 360.0);

        for (greek, calculated, expected, tol) in [
            ("delta", base.delta().unwrap(), delta, 1e-6),
            ("gamma", base.gamma().unwrap(), gamma, 1e-5),
            ("rho", base.rho().unwrap(), rho, 1e-4),
            ("vega", base.vega().unwrap(), vega, 1e-4),
            ("theta", base.theta().unwrap(), theta, 1e-3),
        ] {
            assert!(
                (calculated - expected).abs() <= tol,
                "{t} {greek}: {calculated} vs bumped {expected}"
            );
        }
    }
}

/// Hull's known value for a European call with two cash dividends (borrowed from
/// `dividendoption.cpp`'s `testEuropeanKnownValue` so this file checks the dividend
/// engine's value independently).
#[test]
fn test_analytic_dividend_engine_known_value() {
    let today = today();
    let dividends = dividend_vector(&[today + 60, today + 150], &[0.50, 0.50]).unwrap();
    let option =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 40.0), today + 180);
    let calculated =
        AnalyticDividendEuropeanEngine::new(process(today, 40.0, 0.0, 0.09, 0.30), dividends)
            .calculate(&option)
            .unwrap()
            .npv();
    assert!((calculated - 3.67).abs() <= 1.0e-2, "{calculated}");
}

#[test]
fn test_mc_engines() {
    test_engine_consistency(
        &|p| {
            Box::new(
                McEuropeanEngine::<PseudoRandom>::new(
                    p,
                    McTimeSteps::Total(1),
                    McAccuracy::Samples(40000),
                )
                .unwrap()
                .with_seed(42),
            )
        },
        &[("value", 0.01)],
        false,
    );
}

#[test]
fn test_qmc_engines() {
    test_engine_consistency(
        &|p| {
            Box::new(
                McEuropeanEngine::<LowDiscrepancy>::new(
                    p,
                    McTimeSteps::Total(1),
                    McAccuracy::Samples(4095), // 2^12 - 1
                )
                .unwrap(),
            )
        },
        &[("value", 0.01)],
        false,
    );
}

/// Rust-only: the MC engine's tolerance mode, antithetic variates and Brownian
/// bridge over several steps, and the C++ errors for a tolerance without an
/// error estimate and for running out of samples.
#[test]
fn test_mc_engine_settings() {
    let today = today();
    let p = process(today, 100.0, 0.02, 0.05, 0.25);
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, 105.0),
        today + 360,
    );
    let expected = price(&option, &p).npv();

    let tolerance = 0.02;
    let r = McEuropeanEngine::<PseudoRandom>::new(
        Arc::clone(&p),
        McTimeSteps::PerYear(4),
        McAccuracy::Tolerance {
            tolerance,
            max_samples: None,
        },
    )
    .unwrap()
    .with_seed(42)
    .with_antithetic_variate(true)
    .calculate(&option)
    .unwrap();
    let error = r.error_estimate().unwrap();
    assert!(error <= tolerance, "error estimate {error}");
    assert!(
        (r.npv() - expected).abs() <= 3.0 * error,
        "{} vs {expected} ± {error}",
        r.npv()
    );

    let bridged = McEuropeanEngine::<LowDiscrepancy>::new(
        Arc::clone(&p),
        McTimeSteps::Total(8),
        McAccuracy::Samples(8191),
    )
    .unwrap()
    .with_brownian_bridge(true)
    .calculate(&option)
    .unwrap();
    assert!(
        (bridged.npv() - expected).abs() <= 0.02,
        "{} vs {expected}",
        bridged.npv()
    );
    assert!(
        bridged.error_estimate().is_err(),
        "QMC gives no error estimate"
    );

    let no_estimate = McEuropeanEngine::<LowDiscrepancy>::new(
        Arc::clone(&p),
        McTimeSteps::Total(1),
        McAccuracy::Tolerance {
            tolerance,
            max_samples: None,
        },
    );
    assert!(
        no_estimate
            .unwrap_err()
            .to_string()
            .contains("does not allow an error estimate")
    );

    let capped = McEuropeanEngine::<PseudoRandom>::new(
        p,
        McTimeSteps::Total(1),
        McAccuracy::Tolerance {
            tolerance: 1e-4,
            max_samples: Some(2000),
        },
    )
    .unwrap()
    .with_seed(42)
    .calculate(&option);
    assert!(error_message(capped).contains("max number of samples (2000) reached"));
}
