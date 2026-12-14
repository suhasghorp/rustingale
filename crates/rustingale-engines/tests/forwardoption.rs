//! Port of QuantLib `test-suite/forwardoption.cpp`.
//!
//! C++ reprices one option after setting quotes and moving the global
//! evaluation date. Here each scenario builds its own immutable market and
//! engine; a moved evaluation date is a market built on that date (C++'s
//! `flatRate(quote, dc)` curves follow the evaluation date). `Date::todaysDate()`
//! is replaced by a fixed date.
//!
//! `AnalyticHestonForwardEuropeanEngine` lives in `ql/experimental/forward`, so
//! `testHestonAnalyticalVsMCPrices` and the analytic forward check of
//! `testHestonMCPrices` are in `rustingale-experimental`'s tests.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::mc_simulation::{McAccuracy, McTimeSteps};
use rustingale_engines::{
    AnalyticHestonEngine, BinomialTreeType, BinomialVanillaEngine, ForwardPerformanceVanillaEngine,
    ForwardVanillaEngine, McForwardEuropeanBsEngine, McForwardEuropeanHestonEngine,
};
use rustingale_instruments::{ForwardVanillaOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

const CALL: OptionType = OptionType::Call;
const PUT: OptionType = OptionType::Put;

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

/// C++ `timeToDays` (Actual/360 days).
fn time_to_days(today: Date, t: Real) -> Date {
    today + (t * 360.0 + 0.5) as i32
}

fn flat_rate(today: Date, r: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc()).unwrap())
}

fn process(today: Date, s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            flat_rate(today, q),
            flat_rate(today, r),
            Arc::new(BlackConstantVol::new(
                today,
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per model parameter"
)]
fn heston(
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        flat_rate(today, r),
        flat_rate(today, q),
        SimpleQuote::new(s).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ))
}

/// C++ `relativeError`.
fn relative_error(x1: Real, x2: Real, reference: Real) -> Real {
    if reference == 0.0 {
        (x1 - x2).abs()
    } else {
        (x1 - x2).abs() / reference
    }
}

fn forward_option(
    option_type: OptionType,
    moneyness: Real,
    reset: Date,
    expiry: Date,
) -> ForwardVanillaOption {
    ForwardVanillaOption::new(
        moneyness,
        reset,
        PlainVanillaPayoff::new(option_type, 0.0),
        Exercise::european(expiry),
    )
    .unwrap()
}

/// `(type, moneyness, spot, q, r, time to reset, time to maturity, vol,
/// expected value)` (C++ `ForwardOptionData`; the tolerance is 1e-4).
type ForwardOptionData = (OptionType, Real, Real, Real, Real, Real, Real, Real, Real);

fn check_values<E, F>(values: &[ForwardOptionData], engine: F)
where
    E: PricingEngine<ForwardVanillaOption, Results = OptionResults>,
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> E,
{
    let today = today();
    for &(option_type, moneyness, s, q, r, start, t, v, expected) in values {
        let option = forward_option(
            option_type,
            moneyness,
            time_to_days(today, start),
            time_to_days(today, t),
        );
        let calculated = engine(process(today, s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-4,
            "{option_type:?} moneyness {moneyness}: expected {expected}, calculated {calculated}"
        );
    }
}

/// Haug, "Option pricing formulas", McGraw-Hill 1998, p. 37 and the VBA code.
#[test]
fn test_values() {
    check_values(
        &[
            (CALL, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 4.4064),
            (PUT, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 8.2971),
        ],
        ForwardVanillaEngine::analytic,
    );
}

/// The performance equivalents of `test_values`.
#[test]
fn test_performance_values() {
    let factor = (-0.04_f64 * 0.25).exp() / 60.0;
    check_values(
        &[
            (
                CALL,
                1.1,
                60.0,
                0.04,
                0.08,
                0.25,
                1.0,
                0.30,
                4.4064 * factor,
            ),
            (PUT, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 8.2971 * factor),
        ],
        ForwardPerformanceVanillaEngine::analytic,
    );
}

/// C++ `testForwardGreeks<Engine>`: every Greek against bump-and-reprice,
/// relative to the spot at 1e-5.
fn check_forward_greeks<E, F>(engine: F)
where
    E: PricingEngine<ForwardVanillaOption, Results = OptionResults>,
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> E,
{
    let today = today();
    let dc = dc();
    let u = 100.0;
    let tolerance = 1.0e-5;
    for option_type in [CALL, PUT] {
        for moneyness in [0.9, 1.0, 1.1] {
            for length in [1, 2] {
                for start_months in [6, 9] {
                    let option = forward_option(
                        option_type,
                        moneyness,
                        today + Period::new(start_months, TimeUnit::Months),
                        today + Period::new(length, TimeUnit::Years),
                    );
                    for q in [0.04, 0.05, 0.06] {
                        for r in [0.01, 0.05, 0.15] {
                            for v in [0.11, 0.50, 1.20] {
                                let price = |today: Date, s: Real, q: Real, r: Real, v: Real| {
                                    engine(process(today, s, q, r, v))
                                        .calculate(&option)
                                        .unwrap()
                                };
                                let results = price(today, u, q, r, v);
                                if results.value <= u * 1.0e-5 {
                                    continue;
                                }
                                let du = u * 1.0e-4;
                                let (up, down) =
                                    (price(today, u + du, q, r, v), price(today, u - du, q, r, v));
                                let dr = r * 1.0e-4;
                                let dq = q * 1.0e-4;
                                let dv = v * 1.0e-4;
                                let dt = dc.year_fraction(today - 1, today + 1);
                                let mut expected = BTreeMap::new();
                                expected.insert("delta", (up.value - down.value) / (2.0 * du));
                                expected.insert(
                                    "gamma",
                                    (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du),
                                );
                                expected.insert(
                                    "rho",
                                    (price(today, u, q, r + dr, v).value
                                        - price(today, u, q, r - dr, v).value)
                                        / (2.0 * dr),
                                );
                                expected.insert(
                                    "divRho",
                                    (price(today, u, q + dq, r, v).value
                                        - price(today, u, q - dq, r, v).value)
                                        / (2.0 * dq),
                                );
                                expected.insert(
                                    "vega",
                                    (price(today, u, q, r, v + dv).value
                                        - price(today, u, q, r, v - dv).value)
                                        / (2.0 * dv),
                                );
                                expected.insert(
                                    "theta",
                                    (price(today + 1, u, q, r, v).value
                                        - price(today - 1, u, q, r, v).value)
                                        / dt,
                                );
                                let calculated = [
                                    ("delta", results.delta()),
                                    ("gamma", results.gamma()),
                                    ("theta", results.theta()),
                                    ("rho", results.rho()),
                                    ("divRho", results.dividend_rho()),
                                    ("vega", results.vega()),
                                ];
                                for (greek, calculated) in calculated {
                                    let calculated = calculated.unwrap();
                                    let expected = expected[greek];
                                    let error = relative_error(expected, calculated, u);
                                    assert!(
                                        error <= tolerance,
                                        "{option_type:?} moneyness {moneyness} q={q} r={r} v={v} \
                                         reset {start_months}M maturity {length}Y: {greek} expected \
                                         {expected}, calculated {calculated}, error {error}"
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

#[test]
fn test_greeks() {
    check_forward_greeks(ForwardVanillaEngine::analytic);
}

#[test]
fn test_performance_greeks() {
    check_forward_greeks(ForwardPerformanceVanillaEngine::analytic);
}

/// A Greek the vanilla engine cannot give, the forward engine does not give
/// either (C++ checks that both throw; here both are `None`).
#[test]
fn test_greeks_initialization() {
    let today = today();
    let process = process(today, 100.0, 0.04, 0.01, 0.11);
    let binomial = |p| BinomialVanillaEngine::new(p, BinomialTreeType::CoxRossRubinstein, 300);
    let expiry = today + Period::new(1, TimeUnit::Years);
    let reset = today + Period::new(6, TimeUnit::Months);
    let payoff = PlainVanillaPayoff::new(CALL, 0.0);

    let forward = ForwardVanillaEngine::new(Arc::clone(&process), binomial)
        .calculate(
            &ForwardVanillaOption::new(0.9, reset, payoff, Exercise::european(expiry)).unwrap(),
        )
        .unwrap();
    let control = binomial(process)
        .unwrap()
        .calculate(&VanillaOption::european(payoff, expiry))
        .unwrap();

    for (greek, control, forward) in [
        ("delta", control.delta, forward.delta),
        ("rho", control.rho, forward.rho),
        ("dividend rho", control.dividend_rho, forward.dividend_rho),
        ("vega", control.vega, forward.vega),
    ] {
        if control.is_none() {
            assert!(forward.is_none(), "forward {greek} invalid");
        }
    }
    // the binomial engine gives no rho, dividend rho or vega
    assert!(control.rho.is_none() && control.vega.is_none() && control.dividend_rho.is_none());
}

#[test]
fn test_mc_prices() {
    let tolerances = [0.002, 0.001, 0.0006, 5e-4, 5e-4];
    let (q, r, sigma, s) = (0.04, 0.01, 0.11, 100.0);
    let today = today();
    let process = process(today, s, q, r, sigma);
    let analytic = ForwardVanillaEngine::analytic(Arc::clone(&process));
    let mc = McForwardEuropeanBsEngine::<PseudoRandom>::new(
        process,
        McTimeSteps::Total(100),
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42);
    let expiry = today + Period::new(1, TimeUnit::Years);
    let reset = today + Period::new(6, TimeUnit::Months);

    for (moneyness, tolerance) in [0.8, 0.9, 1.0, 1.1, 1.2].into_iter().zip(tolerances) {
        let option = forward_option(CALL, moneyness, reset, expiry);
        let analytic_price = analytic.calculate(&option).unwrap().value;
        let mc_price = mc.calculate(&option).unwrap().value;
        let error = relative_error(analytic_price, mc_price, s);
        assert!(
            error <= tolerance,
            "moneyness {moneyness}: analytic {analytic_price}, MC {mc_price}, error {error}"
        );
    }
}

/// C++'s first check, and the Monte Carlo half of its second; the analytic
/// half is in `rustingale-experimental`.
#[test]
fn test_heston_mc_prices() {
    let mc_forward_start_tolerance = [
        [7e-4, 8e-4, 6e-4, 5e-4, 5e-4],
        [6e-4, 5e-4, 6e-4, 0.001, 0.001],
    ];
    let tolerances = [
        [9e-4, 9e-4, 6e-4, 5e-4, 5e-4],
        [6e-4, 5e-4, 8e-4, 0.002, 0.002],
    ];
    let moneyness = [0.8, 0.9, 1.0, 1.1, 1.2];
    let today = today();
    let (q, r, sigma_bs, s) = (0.04, 0.01, 0.245, 100.0);
    let expiry = today + Period::new(1, TimeUnit::Years);

    for (type_index, option_type) in [CALL, PUT].into_iter().enumerate() {
        let mc_engine = |process| {
            McForwardEuropeanHestonEngine::<LowDiscrepancy>::new(
                process,
                McTimeSteps::Total(50),
                McAccuracy::Samples(4095),
            )
            .unwrap()
            .with_seed(42)
        };

        // 1: a flat Heston against the Black-Scholes forward price
        let reset = today + Period::new(6, TimeUnit::Months);
        let analytic = ForwardVanillaEngine::analytic(process(today, s, q, r, sigma_bs));
        let flat = mc_engine(heston(
            today,
            s,
            q,
            r,
            sigma_bs * sigma_bs,
            1e-8,
            sigma_bs * sigma_bs,
            1e-8,
            -0.93,
        ));
        for (index, &m) in moneyness.iter().enumerate() {
            let option = forward_option(option_type, m, reset, expiry);
            let analytic_price = analytic.calculate(&option).unwrap().value;
            let mc_price = flat.calculate(&option).unwrap().value;
            let error = relative_error(analytic_price, mc_price, s);
            let tolerance = mc_forward_start_tolerance[type_index][index];
            assert!(
                error <= tolerance,
                "{option_type:?} moneyness {m}: BS forward {analytic_price}, MC {mc_price}, error {error}"
            );
        }

        // 2: a smile Heston with the reset today against the vanilla price
        let smile = heston(today, s, q, r, sigma_bs * sigma_bs, 1.0, 0.08, 0.39, -0.93);
        let heston_engine = AnalyticHestonEngine::with_laguerre(
            Arc::new(RwLock::new(HestonModel::new(Arc::clone(&smile)).unwrap())),
            96,
        );
        let mc = mc_engine(smile);
        for (index, &m) in moneyness.iter().enumerate() {
            let vanilla =
                VanillaOption::european(PlainVanillaPayoff::new(option_type, s * m), expiry);
            let analytic_price = heston_engine.calculate(&vanilla).unwrap().value;
            let mc_price = mc
                .calculate(&forward_option(option_type, m, today, expiry))
                .unwrap()
                .value;
            let error = relative_error(analytic_price, mc_price, s);
            let tolerance = tolerances[type_index][index];
            assert!(
                error <= tolerance,
                "{option_type:?} moneyness {m}: Heston {analytic_price}, forward MC {mc_price}, error {error}"
            );
        }
    }
}

/// Rust-only: with the reset today the control variate is the option itself,
/// so the control-variate estimate is the analytic Heston price exactly; with
/// a 6-month reset it agrees with the plain estimate within C++'s
/// `testHestonAnalyticalVsMCPrices` tolerances; with a reset a week away it
/// at least halves the error estimate (with fast mean reversion it does not
/// help at 6 months, as C++ notes).
#[test]
fn test_heston_control_variate() {
    let today = today();
    let s = 100.0;
    let process = heston(today, s, 0.03, 0.005, 0.09, 11.35, 0.022, 0.618, -0.5);
    let expiry = today + Period::new(1, TimeUnit::Years);
    let engine = McForwardEuropeanHestonEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(50),
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42);
    let cv_engine = engine.clone().with_control_variate(true);
    let analytic =
        AnalyticHestonEngine::new(Arc::new(RwLock::new(HestonModel::new(process).unwrap())));

    for (option_type, tolerance) in [(CALL, 0.002), (PUT, 0.003)] {
        for m in [0.8, 1.0, 1.2] {
            let vanilla =
                VanillaOption::european(PlainVanillaPayoff::new(option_type, s * m), expiry);
            let exact = analytic.calculate(&vanilla).unwrap().value;
            let today_reset = cv_engine
                .calculate(&forward_option(option_type, m, today, expiry))
                .unwrap();
            assert!(
                (today_reset.value - exact).abs() < 1e-10,
                "{} vs {exact}",
                today_reset.value
            );

            let option = forward_option(
                option_type,
                m,
                today + Period::new(6, TimeUnit::Months),
                expiry,
            );
            let plain = engine.calculate(&option).unwrap();
            let cv = cv_engine.calculate(&option).unwrap();
            assert!(
                relative_error(plain.value, cv.value, s) <= tolerance,
                "{option_type:?} moneyness {m}: plain {}, control variate {}",
                plain.value,
                cv.value
            );

            // close to today the control variate pays off
            let near = forward_option(option_type, m, today + 7, expiry);
            let (plain, cv) = (
                engine.calculate(&near).unwrap(),
                cv_engine.calculate(&near).unwrap(),
            );
            assert!(
                cv.error_estimate.unwrap() < 0.5 * plain.error_estimate.unwrap(),
                "{option_type:?} moneyness {m}: plain error {:?}, control variate error {:?}",
                plain.error_estimate,
                cv.error_estimate
            );
        }
    }
}

/// Rust-only: the option's own checks and the engines' reset-date check.
#[test]
fn test_forward_option_validation() {
    let today = today();
    let expiry = today + 360;
    let payoff = PlainVanillaPayoff::new(CALL, 0.0);
    assert!(ForwardVanillaOption::new(0.0, today, payoff, Exercise::european(expiry)).is_err());
    assert!(ForwardVanillaOption::new(1.0, expiry, payoff, Exercise::european(expiry)).is_err());
    let past_reset = forward_option(CALL, 1.0, today - 1, expiry);
    let process = process(today, 100.0, 0.0, 0.01, 0.2);
    assert!(
        ForwardVanillaEngine::analytic(Arc::clone(&process))
            .calculate(&past_reset)
            .is_err()
    );
    // a reset today is the vanilla option struck at the moneyness times the spot
    let fwd = ForwardVanillaEngine::analytic(Arc::clone(&process))
        .calculate(&forward_option(CALL, 1.1, today, expiry))
        .unwrap();
    let vanilla = rustingale_engines::AnalyticEuropeanEngine::new(process)
        .calculate(&VanillaOption::european(
            PlainVanillaPayoff::new(CALL, 110.0),
            expiry,
        ))
        .unwrap();
    assert!((fwd.value - vanilla.value).abs() < 1e-12);
}
