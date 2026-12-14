//! Port of QuantLib `test-suite/americanoption.cpp`.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its own
//! immutable market and engine. `Date::todaysDate()` is replaced by a fixed date.

use std::sync::Arc;

use rustingale_cashflows::dividend_vector;
use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticEuropeanEngine, BaroneAdesiWhaleyApproximationEngine,
    BjerksundStenslandApproximationEngine, CashDividendModel, FdBlackScholesShoutEngine,
    FdBlackScholesVanillaEngine, JuQuadraticApproximationEngine, QdFpAmericanEngine,
    QdFpFixedPointEquation, QdFpIterationScheme, QdPlusAmericanEngine, QdPlusBoundary,
    QdPlusSolverType, qd_gauss_lobatto_integrator,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::{InverseCumulativeNormal, NormalDistribution};
use rustingale_math::integrals::Integrator;
use rustingale_math::randomnumbers::{InverseCumulativeRng, MersenneTwisterUniformRng};
use rustingale_math::statistics::IncrementalStatistics;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn today() -> Date {
    Date::new(19, Month::August, 2026).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

/// C++ `timeToDays` (Actual/360 days).
fn time_to_days(today: Date, t: Real) -> Date {
    today + (t * 360.0 + 0.5) as i32
}

/// Flat Black-Scholes-Merton market on `today` (C++ `flatRate`/`flatVol`).
fn process(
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

/// Flat market whose curves each carry their own day counter.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per market quantity"
)]
fn process_dcs(
    today: Date,
    s: Real,
    q: Real,
    q_dc: &DayCounter,
    r: Real,
    r_dc: &DayCounter,
    v: Real,
    v_dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today, q, q_dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today, r, r_dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today,
                Calendar::new(NullCalendar::new()),
                v,
                v_dc.clone(),
            )),
        )
        .unwrap(),
    )
}

fn thirty360(convention: Thirty360Convention) -> DayCounter {
    DayCounter::new(Thirty360::new(convention))
}

fn american(today: Date, maturity: Date) -> Exercise {
    Exercise::american(today, maturity, false).unwrap()
}

fn price(
    engine: &impl PricingEngine<VanillaOption, Results = OptionResults>,
    option: &VanillaOption,
) -> OptionResults {
    engine.calculate(option).unwrap()
}

/// C++ `AmericanOptionData`: type, strike, spot, q, r, t, vol, expected value.
type AmericanOptionData = (OptionType, Real, Real, Real, Real, Real, Real, Real);

const CALL: OptionType = OptionType::Call;
const PUT: OptionType = OptionType::Put;

/// Prices each case with an Actual/360 market and checks it within `tolerance`.
fn check_values<E>(
    values: &[AmericanOptionData],
    tolerance: Real,
    engine_for: impl Fn(Arc<GeneralizedBlackScholesProcess>) -> E,
) where
    E: PricingEngine<VanillaOption, Results = OptionResults>,
{
    let today = today();
    for &(option_type, strike, s, q, r, t, v, expected) in values {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            american(today, time_to_days(today, t)),
        );
        let engine = engine_for(process(today, s, q, r, v, &a360()));
        let calculated = price(&engine, &option).value;
        let error = (calculated - expected).abs();
        assert!(
            error <= tolerance,
            "{option_type:?} K={strike} S={s} q={q} r={r} t={t} v={v}: expected {expected}, \
             calculated {calculated}, error {error}"
        );
    }
}

#[test]
fn test_barone_adesi_whaley_values() {
    // Haug, "Option pricing formulas", McGraw-Hill 1998, p. 24
    let values: [AmericanOptionData; 37] = [
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.10, 0.15, 0.0206),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.10, 0.15, 1.8771),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.10, 0.15, 10.0089),
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.10, 0.25, 0.3159),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.10, 0.25, 3.1280),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.10, 0.25, 10.3919),
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.10, 0.35, 0.9495),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.10, 0.35, 4.3777),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.10, 0.35, 11.1679),
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.50, 0.15, 0.8208),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.50, 0.15, 4.0842),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.50, 0.15, 10.8087),
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.50, 0.25, 2.7437),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.50, 0.25, 6.8015),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.50, 0.25, 13.0170),
        (CALL, 100.0, 90.0, 0.10, 0.10, 0.50, 0.35, 5.0063),
        (CALL, 100.0, 100.0, 0.10, 0.10, 0.50, 0.35, 9.5106),
        (CALL, 100.0, 110.0, 0.10, 0.10, 0.50, 0.35, 15.5689),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.10, 0.15, 10.0000),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.10, 0.15, 1.8770),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.10, 0.15, 0.0410),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.10, 0.25, 10.2533),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.10, 0.25, 3.1277),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.10, 0.25, 0.4562),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.10, 0.35, 10.8787),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.10, 0.35, 4.3777),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.10, 0.35, 1.2402),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.50, 0.15, 10.5595),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.50, 0.15, 4.0842),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.50, 0.15, 1.0822),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.50, 0.25, 12.4419),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.50, 0.25, 6.8014),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.50, 0.25, 3.3226),
        (PUT, 100.0, 90.0, 0.10, 0.10, 0.50, 0.35, 14.6945),
        (PUT, 100.0, 100.0, 0.10, 0.10, 0.50, 0.35, 9.5104),
        (PUT, 100.0, 110.0, 0.10, 0.10, 0.50, 0.35, 5.8823),
        (PUT, 100.0, 100.0, 0.00, 0.00, 0.50, 0.15, 4.2294),
    ];
    check_values(&values, 3.0e-3, BaroneAdesiWhaleyApproximationEngine::new);
}

#[test]
fn test_barone_adesi_whaley_values_at_non_positive_rate() {
    // criticalPrice() rejects a discount factor above 1; holding dominates, so
    // the value is European
    let today = today();
    let maturity = today + years(1);
    for r in [0.0, -1.0e-10, -0.05] {
        for q in [0.0, 0.04] {
            for s in [70.0, 85.0, 100.0, 115.0, 130.0] {
                let p = process(today, s, q, r, 0.30, &a360());
                let payoff = PlainVanillaPayoff::new(PUT, 100.0);
                let expected = price(
                    &AnalyticEuropeanEngine::new(p.clone()),
                    &VanillaOption::new(payoff, Exercise::european(maturity)),
                )
                .value;
                let calculated = price(
                    &BaroneAdesiWhaleyApproximationEngine::new(p),
                    &VanillaOption::new(payoff, american(today, maturity)),
                )
                .value;
                assert!(
                    (calculated - expected).abs() <= 1.0e-6,
                    "r={r} q={q} S={s}: expected {expected}, calculated {calculated}"
                );
            }
        }
    }
}

#[test]
fn test_bjerksund_stensland_values() {
    let values: [AmericanOptionData; 8] = [
        // Haug, "Option pricing formulas", McGraw-Hill 1998, p. 27
        (CALL, 40.0, 42.0, 0.08, 0.04, 0.75, 0.35, 5.2704),
        // Haug, VBA code
        (PUT, 40.0, 36.0, 0.00, 0.06, 1.00, 0.20, 4.4531),
        // ATM with very small volatility, reference from R
        (CALL, 100.0, 100.0, 0.05, 0.05, 1.0, 0.0021, 0.08032314),
        // ATM with very small volatility, reference from Barone-Adesi-Whaley
        (CALL, 100.0, 100.0, 0.05, 0.05, 1.0, 0.0001, 0.003860656),
        (CALL, 100.0, 99.99, 0.05, 0.05, 1.0, 0.0001, 0.00081),
        // ITM with a very small volatility
        (CALL, 100.0, 110.0, 0.05, 0.05, 1.0, 0.0001, 10.0),
        (PUT, 110.0, 100.0, 0.05, 0.05, 1.0, 0.0001, 10.0),
        // very large volatility
        (PUT, 100.0, 110.0, 0.05, 0.05, 1.0, 10.0, 95.12289),
    ];
    check_values(&values, 5.0e-5, BjerksundStenslandApproximationEngine::new);
}

/// Ju, "An Approximate Formula for Pricing American Options", Journal of
/// Derivatives, Winter 1999: Exhibit 3 (short-dated puts) and Exhibit 6
/// (long-dated calls with dividends).
const JU_VALUES: [AmericanOptionData; 47] = [
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.0833, 0.2, 0.006),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.3333, 0.2, 0.201),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.5833, 0.2, 0.433),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.0833, 0.2, 0.851),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.3333, 0.2, 1.576),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.5833, 0.2, 1.984),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.0833, 0.2, 5.000),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.3333, 0.2, 5.084),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.5833, 0.2, 5.260),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.0833, 0.3, 0.078),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.3333, 0.3, 0.697),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.5833, 0.3, 1.218),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.0833, 0.3, 1.309),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.3333, 0.3, 2.477),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.5833, 0.3, 3.161),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.0833, 0.3, 5.059),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.3333, 0.3, 5.699),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.5833, 0.3, 6.231),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.0833, 0.4, 0.247),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.3333, 0.4, 1.344),
    (PUT, 35.0, 40.0, 0.0, 0.0488, 0.5833, 0.4, 2.150),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.0833, 0.4, 1.767),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.3333, 0.4, 3.381),
    (PUT, 40.0, 40.0, 0.0, 0.0488, 0.5833, 0.4, 4.342),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.0833, 0.4, 5.288),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.3333, 0.4, 6.501),
    (PUT, 45.0, 40.0, 0.0, 0.0488, 0.5833, 0.4, 7.367),
    (CALL, 100.0, 80.0, 0.07, 0.03, 3.0, 0.2, 2.605),
    (CALL, 100.0, 90.0, 0.07, 0.03, 3.0, 0.2, 5.182),
    (CALL, 100.0, 100.0, 0.07, 0.03, 3.0, 0.2, 9.065),
    (CALL, 100.0, 110.0, 0.07, 0.03, 3.0, 0.2, 14.430),
    (CALL, 100.0, 120.0, 0.07, 0.03, 3.0, 0.2, 21.398),
    (CALL, 100.0, 80.0, 0.07, 0.03, 3.0, 0.4, 11.336),
    (CALL, 100.0, 90.0, 0.07, 0.03, 3.0, 0.4, 15.711),
    (CALL, 100.0, 100.0, 0.07, 0.03, 3.0, 0.4, 20.760),
    (CALL, 100.0, 110.0, 0.07, 0.03, 3.0, 0.4, 26.440),
    (CALL, 100.0, 120.0, 0.07, 0.03, 3.0, 0.4, 32.709),
    (CALL, 100.0, 80.0, 0.07, 0.00001, 3.0, 0.3, 5.552),
    (CALL, 100.0, 90.0, 0.07, 0.00001, 3.0, 0.3, 8.868),
    (CALL, 100.0, 100.0, 0.07, 0.00001, 3.0, 0.3, 13.158),
    (CALL, 100.0, 110.0, 0.07, 0.00001, 3.0, 0.3, 18.458),
    (CALL, 100.0, 120.0, 0.07, 0.00001, 3.0, 0.3, 24.786),
    (CALL, 100.0, 80.0, 0.03, 0.07, 3.0, 0.3, 12.177),
    (CALL, 100.0, 90.0, 0.03, 0.07, 3.0, 0.3, 17.411),
    (CALL, 100.0, 100.0, 0.03, 0.07, 3.0, 0.3, 23.402),
    (CALL, 100.0, 110.0, 0.03, 0.07, 3.0, 0.3, 30.028),
    (CALL, 100.0, 120.0, 0.03, 0.07, 3.0, 0.3, 37.177),
];

#[test]
fn test_ju_values() {
    check_values(&JU_VALUES, 1.0e-3, JuQuadraticApproximationEngine::new);
}

#[test]
fn test_ju_values_at_zero_rate() {
    // the approximation used to return NaN at exactly r = 0 (QuantLib issue
    // #2737); the result must be the limit of a negligible rate
    let today = today();
    let exercise = american(today, today + years(1));
    for option_type in [CALL, PUT] {
        for q in [0.04, 0.0] {
            for s in [70.0, 85.0, 100.0, 115.0, 130.0] {
                let option = VanillaOption::new(
                    PlainVanillaPayoff::new(option_type, 100.0),
                    exercise.clone(),
                );
                let value_at = |r: Real| {
                    price(
                        &JuQuadraticApproximationEngine::new(process(
                            today,
                            s,
                            q,
                            r,
                            0.30,
                            &a360(),
                        )),
                        &option,
                    )
                    .value
                };
                let calculated = value_at(0.0);
                let expected = value_at(1.0e-10);
                assert!(
                    (calculated - expected).abs() <= 1.0e-6,
                    "{option_type:?} q={q} S={s}: expected {expected}, calculated {calculated}"
                );
            }
        }
    }
}

#[test]
fn test_barone_adesi_whaley_and_ju_at_low_volatility() {
    // both engines used to fail for a put once σ√T dropped below about 7e-4
    // (QuantLib issue #2749); with no time value the American price is the
    // European one floored at intrinsic
    let today = Date::new(15, Month::May, 2026).unwrap();
    let ex_date = today + 180;
    let tolerance = 1.0e-6;
    let band = 1.0e-2;
    for option_type in [PUT, CALL] {
        for s in [80.0, 100.0, 120.0] {
            for v in [1.0e-3, 5.0e-4, 0.0] {
                let p = process(today, s, 0.02, 0.05, v, &a365());
                let payoff = PlainVanillaPayoff::new(option_type, 100.0);
                let intrinsic = payoff.value(s);
                let european = price(
                    &AnalyticEuropeanEngine::new(p.clone()),
                    &VanillaOption::new(payoff, Exercise::european(ex_date)),
                )
                .value;
                let floor = european.max(intrinsic);
                let option = VanillaOption::new(payoff, american(today, ex_date));
                for (name, calculated) in [
                    (
                        "BAW",
                        price(
                            &BaroneAdesiWhaleyApproximationEngine::new(p.clone()),
                            &option,
                        )
                        .value,
                    ),
                    (
                        "Ju",
                        price(&JuQuadraticApproximationEngine::new(p.clone()), &option).value,
                    ),
                ] {
                    assert!(
                        calculated >= floor - tolerance && calculated <= floor + band,
                        "{name} {option_type:?} S={s} v={v}: floor {floor}, calculated {calculated}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_ju_not_below_exercise_value() {
    // deep in the money the Ju-Zhong correction can push the price below the
    // exercise value at ordinary positive rates
    let today = Date::new(15, Month::August, 2026).unwrap();
    let cases = [
        (CALL, 60.0, 0.03, 0.02, 0.10, 3),
        (CALL, 60.0, 0.06, 0.04, 0.10, 10),
        (PUT, 140.0, 0.03, 0.04, 0.03, 10),
    ];
    for (option_type, strike, r, q, v, n) in cases {
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let intrinsic = payoff.value(100.0);
        let option = VanillaOption::new(payoff, american(today, today + years(n)));
        let calculated = price(
            &JuQuadraticApproximationEngine::new(process(today, 100.0, q, r, v, &a365())),
            &option,
        )
        .value;
        assert!(
            calculated >= intrinsic,
            "{option_type:?} K={strike}: intrinsic {intrinsic}, calculated {calculated}"
        );
    }
}

#[test]
fn test_bjerksund_stensland_at_unit_beta() {
    // a call with q = 0 and -σ²/2 <= r < 0 (or by symmetry a put with r = 0 and
    // -σ²/2 <= q < 0) gives β = 1 and an infinite perpetual boundary; the results
    // must match those for a carry a hair away
    let today = Date::new(15, Month::August, 2026).unwrap();
    let exercise = american(today, today + years(5));
    let cases = [
        (CALL, -0.005, 0.0, -0.005, 1.0e-6),
        (PUT, 0.0, -0.005, 1.0e-6, -0.005),
    ];
    for (option_type, r, q, r_bumped, q_bumped) in cases {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, 100.0),
            exercise.clone(),
        );
        let results_for = |r: Real, q: Real| {
            price(
                &BjerksundStenslandApproximationEngine::new(process(
                    today,
                    100.0,
                    q,
                    r,
                    0.20,
                    &a365(),
                )),
                &option,
            )
        };
        let calculated = results_for(r, q);
        let expected = results_for(r_bumped, q_bumped);
        let pairs = [
            ("value", calculated.value, expected.value),
            (
                "delta",
                calculated.delta().unwrap(),
                expected.delta().unwrap(),
            ),
            (
                "gamma",
                calculated.gamma().unwrap(),
                expected.gamma().unwrap(),
            ),
            ("rho", calculated.rho().unwrap(), expected.rho().unwrap()),
            (
                "dividend rho",
                calculated.dividend_rho().unwrap(),
                expected.dividend_rho().unwrap(),
            ),
            ("vega", calculated.vega().unwrap(), expected.vega().unwrap()),
        ];
        for (name, c, e) in pairs {
            assert!(
                (c - e).abs() <= 1.0e-3 * e.abs().max(1.0),
                "{option_type:?} {name}: expected {e}, calculated {c}"
            );
        }
    }

    // where r = -σ²/2 exactly, rounding can take the radicand of β below zero
    let kink = price(
        &BjerksundStenslandApproximationEngine::new(process(
            today,
            100.0,
            0.0,
            -0.02,
            0.20,
            &a360(),
        )),
        &VanillaOption::new(PlainVanillaPayoff::new(CALL, 100.0), exercise),
    );
    assert!(kink.value.is_finite());
}

#[test]
fn test_bjerksund_stensland_european_greeks() {
    // early exercise is never optimal: the results must be the European ones
    let today = Date::new(5, Month::November, 2022).unwrap();
    let maturity = today + 724;
    for (option_type, r, q) in [(PUT, -0.05, 0.02), (CALL, 0.05, -0.025)] {
        let p = process_dcs(
            today,
            100.0,
            q,
            &a365(),
            r,
            &a360(),
            0.40,
            &thirty360(Thirty360Convention::European),
        );
        let payoff = PlainVanillaPayoff::new(option_type, 105.0);
        let american = price(
            &BjerksundStenslandApproximationEngine::new(p.clone()),
            &VanillaOption::new(payoff, american(today, maturity)),
        );
        let european = price(
            &AnalyticEuropeanEngine::new(p),
            &VanillaOption::new(payoff, Exercise::european(maturity)),
        );
        let pairs = [
            ("value", european.value, american.value),
            (
                "delta",
                european.delta().unwrap(),
                american.delta().unwrap(),
            ),
            (
                "strike sensitivity",
                european.strike_sensitivity().unwrap(),
                american.strike_sensitivity().unwrap(),
            ),
            (
                "gamma",
                european.gamma().unwrap(),
                american.gamma().unwrap(),
            ),
            ("vega", european.vega().unwrap(), american.vega().unwrap()),
            (
                "theta",
                european.theta().unwrap(),
                american.theta().unwrap(),
            ),
            (
                "theta per day",
                european.theta_per_day().unwrap(),
                american.theta_per_day().unwrap(),
            ),
            ("rho", european.rho().unwrap(), american.rho().unwrap()),
            (
                "dividend rho",
                european.dividend_rho().unwrap(),
                american.dividend_rho().unwrap(),
            ),
        ];
        // C++ QL_CHECK_CLOSE with 1000 ε percent
        let tolerance = 1000.0 * f64::EPSILON / 100.0;
        for (name, e, a) in pairs {
            assert!(
                (e - a).abs() <= tolerance * e.abs().max(a.abs()),
                "{option_type:?} {name}: European {e}, Bjerksund-Stensland {a}"
            );
        }
    }
}

#[test]
fn test_bjerksund_stensland_american_greeks() {
    // analytic Greeks against finite differences over a grid of markets
    let today = Date::new(5, Month::December, 2022).unwrap();
    let strike = 100.0;
    let (f_d, f_g, f_q) = (1e-5, 5e-5, 1e-6);
    let isda = thirty360(Thirty360Convention::ISDA);
    for option_type in [CALL, PUT] {
        for t in [30, 182, 365, 1825] {
            let maturity = today + t;
            let option_with = |k: Real, offset: i32| {
                VanillaOption::new(
                    PlainVanillaPayoff::new(option_type, k),
                    american(today, maturity + offset),
                )
            };
            let option = option_with(strike, 0);
            let strike_up = option_with(strike * (1.0 + f_d), 0);
            let strike_down = option_with(strike * (1.0 - f_d), 0);
            let day_up = option_with(strike, 1);
            let day_down = option_with(strike, -1);
            for r in [0.0, 0.02, 0.06, 0.1, 0.2] {
                for q in [0.0, 0.08, 0.12] {
                    for v in [0.1, 0.2, 0.4, 1.0] {
                        for s in [25.0, 50.0, 99.9, 110.0, 150.0, 200.0] {
                            let npv_at = |o: &VanillaOption, s: Real, q: Real, r: Real, v: Real| {
                                price(
                                    &BjerksundStenslandApproximationEngine::new(process_dcs(
                                        today,
                                        s,
                                        q,
                                        &a360(),
                                        r,
                                        &a365(),
                                        v,
                                        &isda,
                                    )),
                                    o,
                                )
                            };
                            let npv = |s: Real, q: Real, r: Real, v: Real| {
                                npv_at(&option, s, q, r, v).value
                            };
                            let results = npv_at(&option, s, q, r, v);
                            let context = format!("{option_type:?} t={t} r={r} q={q} v={v} S={s}");

                            let delta = (npv(s * (1.0 + f_d), q, r, v)
                                - npv(s * (1.0 - f_d), q, r, v))
                                / (2.0 * f_d * s);
                            let error = (results.delta().unwrap() - delta).abs();
                            assert!(error <= 5e-6, "{context}: delta error {error}");

                            let gamma = (-npv(s * (1.0 + 2.0 * f_g), q, r, v)
                                + 16.0 * npv(s * (1.0 + f_g), q, r, v)
                                - 30.0 * results.value
                                + 16.0 * npv(s * (1.0 - f_g), q, r, v)
                                - npv(s * (1.0 - 2.0 * f_g), q, r, v))
                                / (12.0 * (f_g * s).powi(2));
                            let error = (results.gamma().unwrap() - gamma).abs();
                            assert!(error <= 1e-4 || t >= 1000, "{context}: gamma error {error}");

                            let strike_sensitivity = (npv_at(&strike_up, s, q, r, v).value
                                - npv_at(&strike_down, s, q, r, v).value)
                                / (2.0 * f_d * strike);
                            let error =
                                (results.strike_sensitivity().unwrap() - strike_sensitivity).abs();
                            assert!(error <= 5e-6, "{context}: strike sensitivity error {error}");

                            if q != 0.0 {
                                let dividend_rho =
                                    (npv(s, q + f_q, r, v) - npv(s, q - f_q, r, v)) / (2.0 * f_q);
                                let error = (results.dividend_rho().unwrap() - dividend_rho).abs();
                                assert!(error <= 3e-2, "{context}: dividend rho error {error}");

                                let rho =
                                    (npv(s, q, r + f_q, v) - npv(s, q, r - f_q, v)) / (2.0 * f_q);
                                let error = (results.rho().unwrap() - rho).abs();
                                assert!(error <= 3e-2, "{context}: rho error {error}");
                            }

                            let vega =
                                (npv(s, q, r, v + f_d) - npv(s, q, r, v - f_d)) / (2.0 * f_d);
                            let error = (results.vega().unwrap() - vega).abs();
                            assert!(error <= 5e-4, "{context}: vega error {error}");

                            if results.additional_label("exerciseType").unwrap() == "American" {
                                let theta = 365.0
                                    * (npv_at(&day_down, s, q, r, v).value
                                        - npv_at(&day_up, s, q, r, v).value)
                                    / 2.0;
                                let error = (results.theta().unwrap() - theta).abs();
                                let tolerance = if t < 60 { 3.0 } else { 5e-4 };
                                assert!(error <= tolerance, "{context}: theta error {error}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_single_bjerksund_stensland_greeks() {
    let today = Date::new(20, Month::January, 2023).unwrap();
    let results = price(
        &BjerksundStenslandApproximationEngine::new(process(
            today,
            100.0,
            0.04,
            0.07,
            0.3,
            &a365(),
        )),
        &VanillaOption::new(
            PlainVanillaPayoff::new(CALL, 100.0),
            american(today, today + years(2)),
        ),
    );
    let expected_theta = -4.225_402_938_402_067;
    let pairs = [
        ("npv", results.value, 17.925_183_448_839_917),
        ("delta", results.delta().unwrap(), 0.590_801_845_261_082_6),
        ("gamma", results.gamma().unwrap(), 0.008_253_471_100_635_457),
        (
            "strike sensitivity",
            results.strike_sensitivity().unwrap(),
            -0.411_550_010_772_683_4,
        ),
        (
            "dividend rho",
            results.dividend_rho().unwrap(),
            -114.137_818_682_236_83,
        ),
        ("rho", results.rho().unwrap(), 80.490_001_390_155_44),
        ("vega", results.vega().unwrap(), 49.290_633_154_593_32),
        ("theta", results.theta().unwrap(), expected_theta),
        (
            "theta per day",
            results.theta_per_day().unwrap(),
            expected_theta / 365.0,
        ),
    ];
    let tolerance = 1e6 * f64::EPSILON;
    for (name, calculated, expected) in pairs {
        assert!(
            (calculated - expected).abs() <= tolerance,
            "{name}: expected {expected}, calculated {calculated}"
        );
    }
    assert_eq!(
        results.additional_label("exerciseType").unwrap(),
        "American"
    );
}

#[test]
fn test_fd_values() {
    // C++ also prices with a default-grid engine it calls "QR+" (it is the FD
    // engine with its default 100x100 grid) and checks it within 2e-2
    let today = today();
    for &(option_type, strike, s, q, r, t, v, expected) in &JU_VALUES {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            american(today, time_to_days(today, t)),
        );
        let p = process(today, s, q, r, v, &a360());
        let pde = price(
            &FdBlackScholesVanillaEngine::new(p.clone())
                .with_t_grid(100)
                .with_x_grid(400),
            &option,
        )
        .value;
        let error = (pde - expected).abs();
        assert!(
            error <= 8.0e-2,
            "{option_type:?} K={strike} S={s} t={t} v={v}: expected {expected}, calculated {pde}"
        );
        let default_grid = price(&FdBlackScholesVanillaEngine::new(p), &option).value;
        assert!(
            (pde - default_grid).abs() <= 2e-2,
            "{option_type:?} K={strike} S={s} t={t} v={v}: 100x400 {pde}, 100x100 {default_grid}"
        );
    }
}

/// C++ `testFdGreeks`: engine delta and gamma against bumped values and deltas,
/// relative to the spot.
fn check_fd_greeks<E>(engine_for: impl Fn(Arc<GeneralizedBlackScholesProcess>) -> E)
where
    E: PricingEngine<VanillaOption, Results = OptionResults>,
{
    let today = today();
    let u = 100.0;
    for option_type in [CALL, PUT] {
        for strike in [50.0, 99.5, 100.0, 100.5, 150.0] {
            for n in [1, 2] {
                let option = VanillaOption::new(
                    PlainVanillaPayoff::new(option_type, strike),
                    american(today, today + years(n)),
                );
                for q in [0.04, 0.05, 0.06] {
                    for r in [0.01, 0.05, 0.15] {
                        for v in [0.11, 0.50, 1.20] {
                            let at = |s: Real| {
                                price(&engine_for(process(today, s, q, r, v, &a360())), &option)
                            };
                            let results = at(u);
                            if results.value <= u * 1.0e-5 {
                                continue;
                            }
                            let du = u * 1.0e-4;
                            let (up, down) = (at(u + du), at(u - du));
                            let delta = (up.value - down.value) / (2.0 * du);
                            let gamma = (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du);
                            let context =
                                format!("{option_type:?} K={strike} {n}y q={q} r={r} v={v}");
                            let error = (results.delta().unwrap() - delta).abs() / u;
                            assert!(error <= 7.0e-4, "{context}: delta error {error}");
                            let error = (results.gamma().unwrap() - gamma).abs() / u;
                            assert!(error <= 2.0e-4, "{context}: gamma error {error}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_fd_american_greeks() {
    check_fd_greeks(|p| FdBlackScholesVanillaEngine::new(p).with_t_grid(50));
}

#[test]
fn test_escrowed_vs_spot_american_option() {
    let today = Date::new(27, Month::February, 2021).unwrap();
    let maturity = today + Period::new(12, TimeUnit::Months);
    let dividends = dividend_vector(&[today + Period::new(10, TimeUnit::Months)], &[10.0]).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(CALL, 100.0),
        american(today, maturity),
    );
    let spot = price(
        &FdBlackScholesVanillaEngine::new(process(today, 100.0, 0.08, 0.04, 0.3, &a360()))
            .with_dividends(dividends.clone())
            .with_t_grid(100)
            .with_x_grid(400),
        &option,
    );
    let escrowed = price(
        &FdBlackScholesVanillaEngine::new(process(
            today,
            100.0,
            0.08,
            0.04,
            100.0 / 90.0 * 0.3,
            &a360(),
        ))
        .with_dividends(dividends)
        .with_t_grid(100)
        .with_x_grid(400)
        .with_cash_dividend_model(CashDividendModel::Escrowed),
        &option,
    );
    assert!(
        (escrowed.value - spot.value).abs() <= 1e-2,
        "escrowed {} vs spot {}",
        escrowed.value,
        spot.value
    );
    let (escrowed_delta, spot_delta) = (escrowed.delta().unwrap(), spot.delta().unwrap());
    assert!(
        (escrowed_delta - spot_delta).abs() <= 1e-2,
        "escrowed delta {escrowed_delta} vs spot delta {spot_delta}"
    );
}

#[test]
fn test_today_is_dividend_date() {
    let today = Date::new(27, Month::February, 2021).unwrap();
    let maturity = today + Period::new(12, TimeUnit::Months);
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(PUT, 90.0),
        american(today, maturity),
    );
    let tolerance = 5e-2;
    let engine = |first_dividend: Date, v: Real, model: CashDividendModel| {
        FdBlackScholesVanillaEngine::new(process(today, 100.0, 0.05, 0.07, v, &a360()))
            .with_t_grid(100)
            .with_x_grid(400)
            .with_dividends(
                dividend_vector(
                    &[first_dividend, today + Period::new(11, TimeUnit::Months)],
                    &[5.0, 5.0],
                )
                .unwrap(),
            )
            .with_cash_dividend_model(model)
    };
    let escrowed_vol = 100.0 / 95.0 * 0.3;

    let spot = price(&engine(today, 0.3, CashDividendModel::Spot), &option);
    assert!(spot.theta().is_err(), "spot theta with a dividend today");
    let escrowed = price(
        &engine(today, escrowed_vol, CashDividendModel::Escrowed),
        &option,
    );
    assert!(
        escrowed.theta().is_err(),
        "escrowed theta with a dividend today"
    );
    assert!(
        (escrowed.value - spot.value).abs() <= tolerance,
        "escrowed {} vs spot {}",
        escrowed.value,
        spot.value
    );
    let (escrowed_delta, spot_delta) = (escrowed.delta().unwrap(), spot.delta().unwrap());
    assert!(
        (escrowed_delta - spot_delta).abs() <= tolerance,
        "escrowed delta {escrowed_delta} vs spot delta {spot_delta}"
    );

    let tomorrow = today + 1;
    let spot = price(&engine(tomorrow, 0.3, CashDividendModel::Spot), &option);
    let escrowed = price(
        &engine(tomorrow, escrowed_vol, CashDividendModel::Escrowed),
        &option,
    );
    assert!(
        escrowed.theta().is_ok(),
        "escrowed theta with a dividend tomorrow"
    );
    assert!(
        (escrowed.value - spot.value).abs() <= tolerance,
        "escrowed {} vs spot {}",
        escrowed.value,
        spot.value
    );
}

#[test]
fn test_call_put_parity() {
    // McDonald and Schroder, "A parity result for American options": an American
    // put equals the call with spot and strike, r and q exchanged
    let today = Date::new(8, Month::April, 2022).unwrap();
    let specs = [
        (100.0, 100.0, 365, 0.5, 0.15, 0.02),
        (100.0, 90.0, 365, 0.5, 0.15, 0.02),
        (100.0, 125.0, 730, 0.4, 0.15, 0.05),
        (100.0, 125.0, 730, 0.4, 0.06, 0.05),
    ];
    for (s, k, days, v, r, q) in specs {
        let maturity = today + days;
        let t_grid = (a365().year_fraction(today, maturity) * 50.0) as usize;
        let exercise = american(today, maturity);
        let npv = |option_type: OptionType, s: Real, k: Real, r: Real, q: Real| {
            price(
                &FdBlackScholesVanillaEngine::new(process(today, s, q, r, v, &a365()))
                    .with_t_grid(t_grid)
                    .with_x_grid(400),
                &VanillaOption::new(PlainVanillaPayoff::new(option_type, k), exercise.clone()),
            )
            .value
        };
        let put = npv(PUT, s, k, r, q);
        let call = npv(CALL, k, s, q, r);
        assert!((put - call).abs() <= 0.001, "put {put} vs call {call}");
    }
}

#[test]
fn test_fd_earliest_exercise_date() {
    // restricting the exercise window of a deep in-the-money put must move its
    // price toward the European value
    let today = Date::new(15, Month::January, 2025).unwrap();
    let maturity = today + years(1);
    let p = process(today, 80.0, 0.0, 0.05, 0.25, &a365());
    let payoff = PlainVanillaPayoff::new(PUT, 100.0);
    let engine = FdBlackScholesVanillaEngine::new(p.clone())
        .with_t_grid(200)
        .with_x_grid(200)
        .with_damping_steps(0);
    let window = |start: Date| {
        price(
            &engine,
            &VanillaOption::new(payoff, american(start, maturity)),
        )
        .value
    };
    let full = window(today);
    let european = price(
        &AnalyticEuropeanEngine::new(p),
        &VanillaOption::new(payoff, Exercise::european(maturity)),
    )
    .value;
    assert!(
        full - european > 1.0,
        "early-exercise premium {}",
        full - european
    );

    let late = window(maturity - Period::new(3, TimeUnit::Months));
    assert!(full - late > 0.01, "full {full} vs last-3-months {late}");
    assert!(
        late > european + 0.01,
        "last-3-months {late} vs European {european}"
    );

    let mid = window(maturity - Period::new(6, TimeUnit::Months));
    assert!(mid >= late - 1e-8, "6M {mid} vs 3M {late}");
    assert!(full >= mid - 1e-8, "full {full} vs 6M {mid}");
}

#[test]
fn test_barone_adesi_whaley_negative_rates() {
    // QuantLib issue #1291: a clear error instead of a cryptic failure
    let today = today();
    let ex_date = today + years(1);
    let put = PlainVanillaPayoff::new(PUT, 40.0);
    let p = process(today, 36.0, 0.0, -0.012, 0.20, &a360());

    // with r <= 0 and q >= r the put is European, in both engines
    let european = price(
        &AnalyticEuropeanEngine::new(p.clone()),
        &VanillaOption::new(put, Exercise::european(ex_date)),
    )
    .value;
    let option = VanillaOption::new(put, american(today, ex_date));
    let baw = price(
        &BaroneAdesiWhaleyApproximationEngine::new(p.clone()),
        &option,
    )
    .value;
    assert!(
        (baw - european).abs() <= 1e-6,
        "BAW {baw} vs European {european}"
    );
    let ju = price(&JuQuadraticApproximationEngine::new(p), &option).value;
    assert!(
        (ju - european).abs() <= 1e-6,
        "Ju {ju} vs European {european}"
    );

    let assert_negative_rates_error = |result: rustingale_core::Result<OptionResults>| {
        let message = result
            .expect_err("negative rates must be rejected")
            .to_string();
        assert!(message.contains("negative interest rates"), "{message}");
    };
    // a call with positive dividends
    let call = VanillaOption::new(
        PlainVanillaPayoff::new(CALL, 40.0),
        american(today, ex_date),
    );
    assert_negative_rates_error(
        BaroneAdesiWhaleyApproximationEngine::new(process(
            today,
            36.0,
            0.06,
            -0.012,
            0.20,
            &a360(),
        ))
        .calculate(&call),
    );

    // with r < q <= 0 early exercise is optimal: no European shortcut
    let p = process(today, 100.0, 0.0, -0.05, 0.03, &a360());
    let itm_call = VanillaOption::new(
        PlainVanillaPayoff::new(CALL, 80.0),
        american(today, today + years(3)),
    );
    assert_negative_rates_error(
        BaroneAdesiWhaleyApproximationEngine::new(p.clone()).calculate(&itm_call),
    );
    assert_negative_rates_error(JuQuadraticApproximationEngine::new(p).calculate(&itm_call));
}

#[test]
fn test_fd_shout_greeks() {
    check_fd_greeks(|p| FdBlackScholesShoutEngine::new(p).with_t_grid(50));
}

#[test]
fn test_fd_shout_npv() {
    let today = Date::new(4, Month::February, 2021).unwrap();
    let p = process(today, 100.0, 0.03, 0.06, 0.25, &a365());
    let maturity = today + years(5);
    let engine = FdBlackScholesShoutEngine::new(p)
        .with_t_grid(400)
        .with_x_grid(200);
    for (strike, option_type, expected) in [
        (105.0, PUT, 19.136),
        (105.0, CALL, 28.211),
        (120.0, PUT, 28.02),
        (80.0, CALL, 40.785),
    ] {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::american_until(maturity, false),
        );
        let calculated = price(&engine, &option).value;
        assert!(
            (calculated - expected).abs() <= 2e-2,
            "{option_type:?} K={strike}: expected {expected}, calculated {calculated}"
        );
    }
}

#[test]
fn test_zero_vol_fd_shout_npv() {
    // with no volatility the shout is exercised when the American option would
    // be, but pays at maturity instead of at once
    let today = Date::new(14, Month::February, 2021).unwrap();
    let r = 0.07;
    let p = process(today, 100.0, 0.03, r, 1e-6, &a365());
    let maturity = today + years(1);
    let dividend_date = today + Period::new(3, TimeUnit::Months);
    let dividends = dividend_vector(&[dividend_date], &[10.0]).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(PUT, 100.0),
        american(today, maturity),
    );

    let american_npv = price(
        &FdBlackScholesVanillaEngine::new(p.clone())
            .with_dividends(dividends.clone())
            .with_t_grid(50)
            .with_x_grid(50),
        &option,
    )
    .value;
    let shout_npv = price(
        &FdBlackScholesShoutEngine::new(p)
            .with_dividends(dividends)
            .with_t_grid(50)
            .with_x_grid(50),
        &option,
    )
    .value;
    let df = (-r * a365().year_fraction(dividend_date, maturity)).exp();
    assert!(
        (american_npv - shout_npv / df).abs() <= 1e-3,
        "American {american_npv} vs shout {}",
        shout_npv / df
    );
}

#[test]
fn test_large_dividend_shout_npv() {
    // a dividend of 30 on a spot of 100 makes shouting before it optimal
    let today = Date::new(21, Month::February, 2021).unwrap();
    let p = process(today, 100.0, 0.0, 0.0, 0.25, &a365());
    let maturity = today + Period::new(6, TimeUnit::Months);
    let dividend_date = today + Period::new(3, TimeUnit::Months);
    let payoff = PlainVanillaPayoff::new(CALL, 80.0);

    let calculated = price(
        &FdBlackScholesShoutEngine::new(p.clone())
            .with_dividends(dividend_vector(&[dividend_date], &[30.0]).unwrap())
            .with_t_grid(100)
            .with_x_grid(400),
        &VanillaOption::new(payoff, american(today, maturity)),
    )
    .value;
    // zero rates: no discounting between the dividend date and maturity
    let expected = price(
        &FdBlackScholesShoutEngine::new(p)
            .with_t_grid(100)
            .with_x_grid(400),
        &VanillaOption::new(payoff, american(today, dividend_date)),
    )
    .value;
    assert!(
        (expected - calculated).abs() <= 5e-2,
        "expected {expected}, calculated {calculated}"
    );
}

#[test]
fn test_qd_plus_boundary_values() {
    let boundary = QdPlusBoundary::default().with_interpolation_points(10);
    for (tau, expected) in [
        (4.9, 87.769_609_499_653_87),
        (4.0, 88.390_530_036_146_12),
        (2.5, 90.143_273_157_622_56),
        (1.0, 94.497_938_030_959_84),
        (0.1, 106.258_896_444_233_8),
    ] {
        let (evaluations, calculated) = boundary
            .put_exercise_boundary_at_tau(100.0, 120.0, 0.1, 0.03, 0.25, 5.0, tau)
            .unwrap();
        assert!(
            (calculated - expected).abs() <= 1e-12,
            "tau={tau}: expected {expected}, calculated {calculated}"
        );
        assert!(evaluations <= 10, "tau={tau}: {evaluations} evaluations");
    }
}

#[test]
fn test_qd_plus_boundary_convergence() {
    let cases = [
        (0.10, 0.03, 120.0, 2000),
        (0.0001, 0.03, 120.0, 2000),
        (0.0001, 0.000_002, 120.0, 2000),
        (0.01, 0.75, 120.0, 2000),
        (0.03, 0.0, 30.0, 2000),
        (0.03, 0.0, 1e7, 2500),
        (0.075, 0.0, 1e-8, 2000),
    ];
    let solvers = [
        QdPlusSolverType::Brent,
        QdPlusSolverType::Newton,
        QdPlusSolverType::Ridder,
        QdPlusSolverType::Halley,
        QdPlusSolverType::SuperHalley,
    ];
    for (r, q, strike, max_evaluations) in cases {
        for solver in solvers {
            let boundary = QdPlusBoundary::default().with_solver(solver).with_eps(1e-8);
            let mut evaluations = 0;
            // C++ steps t by 0.1 in floating point
            let mut t = 0.0;
            while t < 10.0 {
                evaluations += boundary
                    .put_exercise_boundary_at_tau(100.0, strike, r, q, 0.25, 10.0, t)
                    .unwrap()
                    .0;
                t += 0.1;
            }
            let max_evaluations = match solver {
                QdPlusSolverType::Halley | QdPlusSolverType::SuperHalley => 750,
                _ => max_evaluations,
            };
            assert!(
                evaluations <= max_evaluations,
                "{solver:?} r={r} q={q} K={strike}: {evaluations} evaluations"
            );
        }
    }
}

/// C++ `testQdAmericanEngines` option spec: type, spot, strike, days, vol, r, q,
/// expected value, precision (negative: relative check against PDE values).
type QdSpec = (OptionType, Real, Real, i32, Real, Real, Real, Real, Real);

const QD_EDGE_CASES: &[QdSpec] = &[
    // standard put, and the call by put-call parity
    (
        PUT,
        100.0,
        120.0,
        3650,
        0.25,
        0.10,
        0.03,
        22.973_832_560_035_85,
        1e-8,
    ),
    (
        CALL,
        120.0,
        100.0,
        3650,
        0.25,
        0.03,
        0.10,
        22.973_832_560_035_85,
        1e-8,
    ),
    // zero strike put
    (PUT, 100.0, 0.0, 365, 0.25, 0.02, 0.02, 0.0, 1e-14),
    (PUT, 100.0, 1e-8, 365, 0.25, 0.02, 0.02, 0.0, 1e-14),
    // zero strike call
    (CALL, 100.0, 0.0, 365, 0.25, 0.05, 0.01, 100.0, 1e-11),
    (CALL, 100.0, 1e-7, 365, 0.25, 0.05, 0.01, 100.0 - 1e-7, 1e-9),
    // zero vol call
    (
        CALL,
        100.0,
        50.0,
        365,
        0.0,
        0.05,
        0.01,
        51.443_512_149_881_11,
        1e-10,
    ),
    (
        CALL,
        100.0,
        50.0,
        365,
        1e-8,
        0.05,
        0.01,
        51.443_512_149_881_116,
        1e-8,
    ),
    // zero vol put 1
    (
        PUT,
        100.0,
        120.0,
        4 * 3650,
        1e-6,
        0.01,
        0.50,
        108.980_920_365_700_44,
        1e-4,
    ),
    (
        PUT,
        100.0,
        120.0,
        4 * 3650,
        0.0,
        0.01,
        0.50,
        108.980_904_561_184_6,
        1e-10,
    ),
    // zero vol put 2
    (PUT, 100.0, 120.0, 365, 1e-7, 0.05, 0.01, 20.0, 1e-9),
    (PUT, 100.0, 120.0, 365, 0.0, 0.05, 0.01, 20.0, 1e-12),
    // zero vol put 3
    (
        PUT,
        100.0,
        120.0,
        365,
        1e-7,
        0.00,
        0.05,
        24.877_057_549_928_608,
        1e-8,
    ),
    (
        PUT,
        100.0,
        120.0,
        365,
        0.0,
        0.00,
        0.05,
        24.877_057_549_928_608,
        1e-10,
    ),
    // zero spot put
    (
        PUT,
        1e-6,
        120.0,
        365,
        0.25,
        -0.075,
        0.05,
        129.346_097_154_926_36,
        1e-9,
    ),
    (
        PUT,
        0.0,
        120.0,
        365,
        0.25,
        -0.075,
        0.05,
        129.346_098_106_155_78,
        1e-10,
    ),
    // zero spot call
    (CALL, 1e-6, 120.0, 365, 0.25, 0.075, 0.05, 0.0, 1e-14),
    (CALL, 0.0, 120.0, 365, 0.25, 0.075, 0.05, 0.0, 1e-14),
    // put option with one day left
    (PUT, 100.0, 120.0, 1, 0.25, 0.05, 0.0, 20.0, 1e-10),
    // put option at maturity: C++ treats it as expired (value 0); Rust prices an
    // option expiring today at its exercise value
    (PUT, 100.0, 120.0, 0, 0.25, 0.05, 0.0, 20.0, 1e-14),
    // zero everything
    (PUT, 0.0, 0.0, 365, 0.0, 0.0, 0.0, 0.0, 1e-14),
    // zero strike call with zero vol
    (
        CALL,
        100.0,
        1e-7,
        365,
        1e-8,
        0.05,
        0.025,
        100.0 - 1e-7,
        1e-8,
    ),
    (CALL, 100.0, 0.0, 365, 1e-8, 0.05, 0.025, 100.0, 1e-8),
    (CALL, 100.0, 1e-7, 365, 0.0, 0.05, 0.025, 100.0 - 1e-7, 1e-8),
    (CALL, 100.0, 0.0, 365, 0.0, 0.05, 0.025, 100.0, 1e-8),
    // zero spot call with zero vol
    (CALL, 1e-8, 100.0, 365, 1e-8, 0.05, 0.025, 0.0, 1e-10),
    (CALL, 0.0, 100.0, 365, 0.0, 0.05, 0.025, 0.0, 1e-14),
    // zero interest rate call
    (
        CALL,
        100.0,
        100.0,
        365,
        0.25,
        0.0,
        0.025,
        8.871_505_915_120_776,
        1e-8,
    ),
    // zero dividend rate call
    (
        CALL,
        100.0,
        100.0,
        365,
        0.25,
        0.05,
        0.0,
        12.335_998_930_368_724,
        1e-8,
    ),
    // extreme spot call
    (CALL, 1e10, 100.0, 365, 0.25, 0.01, 0.05, 1e10 - 100.0, -1.0),
    // extreme strike call
    (CALL, 100.0, 1e10, 365, 0.25, 0.01, 0.05, 0.0, 1e-14),
    // extreme vol call
    (
        CALL,
        100.0,
        100.0,
        365,
        100.0,
        0.01,
        0.05,
        99.987_494_226_612_7,
        1e-8,
    ),
    // extreme dividend yield call
    (
        CALL,
        100.0,
        100.0,
        365,
        0.25,
        0.10,
        10.0,
        0.115_962_720_210_798_9,
        1e-8,
    ),
    // extreme maturity call
    (
        CALL,
        100.0,
        100.0,
        170 * 365,
        0.25,
        0.01,
        0.002,
        80.374_683_924_297_41,
        1e-8,
    ),
];

/// PDE reference values for C++'s random cases (`pde_values`).
const QD_PDE_VALUES: [Real; 482] = [
    581.46895,
    113.78442,
    581.44547,
    1408.579,
    49.19448,
    1060.27367,
    834.83366,
    176.48305,
    120.38008,
    307.11264,
    602.7006,
    233.80171,
    204.74596,
    0.30987,
    0.0,
    0.0,
    5.36215,
    0.01711,
    0.0,
    84.51193,
    0.67131,
    0.06414,
    152.67188,
    54.75257,
    90.31861,
    168.50289,
    18.38926,
    0.0,
    282.4995,
    0.0,
    0.08428,
    12.30929,
    42.26359,
    139.87748,
    0.28724,
    0.00421,
    0.0,
    0.00206,
    0.0,
    658.60427,
    140.51139,
    23.17387,
    0.35612,
    0.0,
    909.14828,
    0.0,
    0.11549,
    5.46749,
    144.25428,
    2576.6754,
    562.16484,
    0.0,
    122.725,
    383.48463,
    278.7447,
    3.52566,
    82.34348,
    81.06139,
    0.0,
    10.42824,
    4.95917,
    25.28602,
    31.38869,
    3.53697,
    0.0,
    0.012,
    0.0,
    0.4263,
    162.16184,
    0.4618,
    97.714,
    283.03442,
    0.38176,
    70.25367,
    134.94142,
    2.19293,
    226.4746,
    76.74309,
    46.03123,
    15.76214,
    0.01666,
    1806.26208,
    0.0,
    103.93726,
    6.82956,
    337.81301,
    0.64236,
    677.63248,
    25.01763,
    443.79052,
    1793.78327,
    118.6293,
    185.79849,
    11.59313,
    679.01736,
    17.99005,
    403.57554,
    1.67418,
    0.0,
    0.03795,
    3326.09089,
    71.1996,
    0.0,
    485.10353,
    0.0,
    1681.25166,
    0.0,
    43.15432,
    0.75825,
    0.05895,
    34.71493,
    0.00015,
    5.58671,
    115.98793,
    37.7713,
    399.24494,
    0.00766,
    445.42207,
    152.65397,
    0.0,
    47.05874,
    0.96921,
    14.21875,
    257.84754,
    109.62533,
    2553.99295,
    138.46663,
    192.33614,
    81.41877,
    18.21403,
    113.926,
    27.28409,
    174.77093,
    42.70527,
    0.90326,
    0.0,
    967.9901,
    616.0143,
    253.56442,
    0.00397,
    2493.82098,
    9.29406,
    11.00023,
    0.0,
    0.0,
    234.12481,
    0.0,
    72.46356,
    0.0,
    9.00932,
    48.67934,
    29.42756,
    13.4271,
    0.0,
    0.0,
    0.0,
    0.0,
    20.71417,
    48.57474,
    2.26452,
    0.0,
    109.0243,
    0.0,
    21.26801,
    1.21164,
    0.0,
    86.25232,
    36.00437,
    4.53844,
    7.40503,
    313.53602,
    379.76105,
    165.84347,
    77.19665,
    9.02466,
    0.10634,
    214.84982,
    6.13387,
    133.44645,
    303.25953,
    0.0,
    134.26724,
    246.89804,
    0.0,
    123.32975,
    32.83429,
    9.56819,
    7.42582,
    0.0,
    73.82832,
    196.84831,
    0.00001,
    72.70391,
    2173.8649,
    123.00513,
    153.83539,
    21.63003,
    209.84752,
    30.12425,
    0.0,
    197.6502,
    0.0,
    164.02863,
    7.65143,
    56.57631,
    2392.70018,
    0.0,
    0.0,
    34.23457,
    171.08459,
    0.49387,
    31.13395,
    237.68801,
    0.01262,
    0.0,
    0.0,
    0.0,
    0.0,
    41.56635,
    0.0,
    8.41535,
    55.01775,
    310.50094,
    0.0,
    14.85456,
    174.34018,
    7.19772,
    0.00001,
    0.0,
    91.70874,
    0.00001,
    17.51724,
    0.00587,
    0.0,
    532.24902,
    2.05553,
    36.80843,
    0.0,
    33.39288,
    0.00006,
    0.04439,
    1.3434,
    0.0,
    0.41816,
    926.37642,
    0.0,
    247.61559,
    151.98965,
    0.35243,
    4.33198,
    23294.47744,
    0.00791,
    12.51996,
    53.47727,
    167.95572,
    0.0062,
    6.8482,
    0.0,
    347.83408,
    852.85742,
    558.21422,
    0.0,
    53.89293,
    78.61011,
    187.3978,
    9.18927,
    0.00553,
    113.48101,
    1467.30556,
    74.82251,
    94.84476,
    0.0,
    101.3649,
    59.27007,
    0.0,
    773.81251,
    0.0,
    542.7889,
    0.0,
    68.96209,
    96.0435,
    0.00004,
    0.10738,
    0.00187,
    324.97758,
    245.68455,
    30.52818,
    129.84472,
    0.0,
    46.86288,
    368.41675,
    139.29763,
    4.4393,
    16.29594,
    25.7554,
    64.02621,
    89.41363,
    0.62751,
    219.65237,
    0.26039,
    0.0,
    12.02172,
    101.97733,
    69.37456,
    45.81122,
    1263.33603,
    164.31607,
    15.88788,
    0.0,
    48.77797,
    0.13233,
    147.16808,
    10.31217,
    7.50634,
    7.48611,
    177.95409,
    225.77562,
    3.56947,
    0.02531,
    4.88869,
    8.76632,
    0.0,
    0.0,
    0.02214,
    305.08468,
    44.52185,
    182.17332,
    538.31458,
    0.0,
    46.97229,
    0.0,
    31.94202,
    410.43038,
    0.0,
    70.35432,
    15.58346,
    74.14177,
    953.67663,
    11.79128,
    59.83061,
    0.0,
    37.86557,
    1184.22731,
    2411.37823,
    0.0,
    0.0,
    0.0,
    0.0,
    49.3179,
    236.38654,
    21.36225,
    218.048,
    517.57006,
    0.0,
    0.0,
    12.52933,
    256.71967,
    0.00025,
    1.47981,
    158.19166,
    0.0,
    1923.70709,
    4.94441,
    1199.81196,
    45.92353,
    85.73255,
    14.91338,
    88.81459,
    21.42459,
    3456.9466,
    31.97838,
    233.26863,
    49.34801,
    2684.07758,
    0.0,
    0.0,
    32.24149,
    0.0,
    111.79552,
    0.00506,
    8.77602,
    0.0,
    406.54213,
    0.32974,
    365.53998,
    1.49714,
    19.65603,
    37.33877,
    205.06928,
    0.01805,
    589.23478,
    9.58273,
    0.02946,
    286.48706,
    463.34512,
    528.21392,
    0.0,
    47.71294,
    21.0864,
    114.81771,
    80.489,
    21.30905,
    41.95873,
    19.03598,
    156.09295,
    0.0,
    73.6509,
    0.0,
    0.0,
    168.17576,
    0.0,
    32.71243,
    36.75044,
    177.64583,
    0.05618,
    156.38616,
    1370.4754,
    24.5976,
    59.83173,
    0.0,
    354.93074,
    34.96889,
    0.00532,
    16.95287,
    1259.72993,
    241.05777,
    18.9778,
    0.57635,
    43.98093,
    25.2678,
    369.39896,
    0.31549,
    0.0,
    31.95512,
    101.60559,
    11.22079,
    970.16273,
    0.0,
    0.0,
    1.55445,
    0.0,
    18.6067,
    0.0,
    1124.20117,
    52.67762,
    10.38273,
    0.0,
    10.22588,
    251.27813,
    0.0,
    431.82244,
    0.0,
    1.31252,
    0.0,
    84.72154,
    100.98411,
    160.95557,
    129.51372,
    0.00026,
    103.81663,
    421.64767,
    0.00031,
    0.0,
    104.48529,
    162.59225,
    0.0,
    1504.0869,
    88.11253,
    4.14052,
    0.07195,
    203.78754,
    0.00002,
    42.5395,
    0.0,
    17.05087,
    26.89157,
    64.64923,
    0.0,
    390.87453,
    124.55406,
    0.01018,
    94.23963,
];

#[test]
fn test_qd_american_engines() {
    let today = Date::new(1, Month::June, 2022).unwrap();
    // C++ PseudoRandom::rng_type: Mersenne twister through the inverse normal
    let mut rng = InverseCumulativeRng::<MersenneTwisterUniformRng, InverseCumulativeNormal>::new(
        MersenneTwisterUniformRng::new(12345),
    );
    let mut specs: Vec<QdSpec> = QD_PDE_VALUES
        .iter()
        .map(|&pde_value| {
            let option_type = if rng.next().value > 0.0 { CALL } else { PUT };
            let spot = 100.0 * (1.5 * rng.next().value).exp();
            let strike = 100.0 * (1.5 * rng.next().value).exp();
            let days = (1.0 + 365.0 * (2.0 * rng.next().value).exp()) as i32;
            let vol = 0.5 * rng.next().value.exp();
            let r = 0.10 * rng.next().value.exp();
            let q = 0.10 * rng.next().value.exp();
            (option_type, spot, strike, days, vol, r, q, pde_value, -1.0)
        })
        .collect();
    specs.extend_from_slice(QD_EDGE_CASES);

    let boundary = QdPlusBoundary::default()
        .with_interpolation_points(8)
        .with_solver(QdPlusSolverType::Halley)
        .with_eps(1e-10);
    for (option_type, spot, strike, days, vol, r, q, expected, precision) in specs {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            american(today, today + days),
        );
        let engine = QdPlusAmericanEngine::new(process(today, spot, q, r, vol, &a365()))
            .with_boundary(boundary);
        let calculated = price(&engine, &option).value;
        let failed = if precision > 0.0 {
            (expected - calculated).abs() > precision
        } else if expected > 0.1 {
            (calculated - expected).abs() / expected > 0.005
        } else {
            (expected - calculated).abs() > 5e-4
        };
        assert!(
            !failed,
            "{option_type:?} S={spot} K={strike} days={days} r={r} q={q} v={vol}: \
             expected {expected}, calculated {calculated}"
        );
    }
}

const FP_EQUATIONS: [QdFpFixedPointEquation; 2] =
    [QdFpFixedPointEquation::FpA, QdFpFixedPointEquation::FpB];

/// The test suite's `QdFpGaussLobattoScheme`: Gauss-Lobatto everywhere.
fn gauss_lobatto_scheme(m: usize, n: usize, eps: Real) -> QdFpIterationScheme {
    let integrator: Arc<dyn Integrator> = Arc::new(qd_gauss_lobatto_integrator(eps).unwrap());
    QdFpIterationScheme::custom(m, n, Arc::clone(&integrator), integrator).unwrap()
}

#[test]
fn test_qd_fp_iteration_scheme() {
    let tol = 1e-8;
    let (l, m, n, p) = (32, 6, 18, 36);
    let schemes = [
        QdFpIterationScheme::legendre(l, m, n, p).unwrap(),
        QdFpIterationScheme::legendre_tanh_sinh(l, m, n, tol).unwrap(),
        QdFpIterationScheme::tanh_sinh(m, n, tol).unwrap(),
    ];
    let nd = NormalDistribution::default();
    for scheme in schemes {
        assert_eq!(scheme.number_of_chebyshev_interpolation_nodes(), n);
        assert_eq!(scheme.number_of_jacobi_newton_fixed_point_steps(), 1);
        assert_eq!(scheme.number_of_naive_fixed_point_steps(), m - 1);
        for integrator in [
            scheme.fixed_point_integrator(),
            scheme.exercise_boundary_to_price_integrator(),
        ] {
            let integral = integrator.integrate(&|x| nd.value(x), -10.0, 10.0).unwrap();
            assert!((integral - 1.0).abs() <= tol, "{scheme:?}: {integral}");
        }
    }
}

#[test]
fn test_andersen_lake_high_precision_example() {
    // Andersen, Lake and Offengenden (2015), "High Performance American Option
    // Pricing": early-exercise premium of an at-the-money put
    let cases = [
        (
            24,
            3,
            9,
            0.05,
            [0.106_952_812_589_847_6, 0.106_952_435_936_085_2],
            1e-6,
        ),
        (
            5,
            1,
            4,
            0.05,
            [0.107_023_778_762_529_9, 0.107_004_274_017_123_5],
            1e-3,
        ),
        (
            11,
            2,
            5,
            0.05,
            [0.106_938_750_864_602, 0.106_947_905_753_164_8],
            1e-4,
        ),
        (
            35,
            8,
            16,
            0.05,
            [0.106_952_703_238_171_4, 0.106_952_558_361_499],
            1e-9,
        ),
        (
            65,
            8,
            32,
            0.05,
            [0.106_952_702_824_754_6, 0.106_952_677_997_195_9],
            1e-11,
        ),
        (
            5,
            1,
            4,
            0.075,
            [0.367_442_029_919_610_4, 0.367_476_644_432_558_8],
            1e-3,
        ),
        (
            11,
            2,
            5,
            0.075,
            [0.367_105_676_678_747_3, 0.367_102_400_553_271_5],
            1e-4,
        ),
        (
            35,
            8,
            16,
            0.075,
            [0.367_111_675_842_041_4, 0.367_111_105_567_786_9],
            1e-9,
        ),
        (
            65,
            8,
            32,
            0.075,
            [0.367_111_230_906_257_2, 0.367_111_126_781_368_9],
            1e-11,
        ),
    ];
    let today = Date::new(25, Month::July, 2022).unwrap();
    let maturity = today + years(1);
    let payoff = PlainVanillaPayoff::new(PUT, 100.0);
    for (l, m, n, r, expected, tol) in cases {
        let p = process(today, 100.0, 0.05, r, 0.25, &a365());
        let european = price(
            &AnalyticEuropeanEngine::new(p.clone()),
            &VanillaOption::new(payoff, Exercise::european(maturity)),
        )
        .value;
        let option = VanillaOption::new(payoff, american(today, maturity));
        for (equation, expected) in FP_EQUATIONS.into_iter().zip(expected) {
            let engine = QdFpAmericanEngine::new(p.clone())
                .unwrap()
                .with_scheme(QdFpIterationScheme::legendre_tanh_sinh(l, m, n, tol).unwrap())
                .with_equation(equation);
            let premium = price(&engine, &option).value - european;
            assert!(
                (premium - expected).abs() <= tol,
                "{equation:?} r={r} (l,m,n)=({l},{m},{n}): expected {expected}, calculated {premium}"
            );
        }
    }
}

#[test]
fn test_qd_engine_standard_example() {
    let today = Date::new(1, Month::June, 2022).unwrap();
    let maturity = today + years(1);
    let p = process(today, 100.0, 0.05, 0.075, 0.25, &a365());
    let payoff = PlainVanillaPayoff::new(PUT, 95.0);
    let european = price(
        &AnalyticEuropeanEngine::new(p.clone()),
        &VanillaOption::new(payoff, Exercise::european(maturity)),
    )
    .value;
    let option = VanillaOption::new(payoff, american(today, maturity));
    let expected = [0.238_647_528_336_932_7, 0.238_659_696_273_760_6];
    for (equation, expected) in FP_EQUATIONS.into_iter().zip(expected) {
        let engine = QdFpAmericanEngine::new(p.clone())
            .unwrap()
            .with_scheme(QdFpIterationScheme::legendre(32, 2, 15, 48).unwrap())
            .with_equation(equation);
        let premium = price(&engine, &option).value - european;
        assert!(
            (premium - expected).abs() <= 7e-15,
            "{equation:?}: expected {expected}, calculated {premium}, diff {}",
            (premium - expected).abs()
        );
    }
}

#[test]
fn test_bulk_qd_fp_american_engine() {
    // a subset of the Andersen, Lake and Offengenden test set (C++ trims it too)
    let today = Date::new(1, Month::June, 2022).unwrap();
    let payoff = PlainVanillaPayoff::new(PUT, 100.0);
    let fast_scheme = QdFpIterationScheme::fast().unwrap();
    let accurate_scheme = QdFpIterationScheme::accurate().unwrap();
    let lobatto_scheme = gauss_lobatto_scheme(3, 7, 1e-5);
    let mut stats_accurate = IncrementalStatistics::new();
    let mut stats_lobatto = IncrementalStatistics::new();
    for t in [30, 182, 365] {
        let option = VanillaOption::new(payoff, american(today, today + t));
        for r in [0.02, 0.04, 0.06, 0.1] {
            for q in [0.0, 0.04, 0.08, 0.12] {
                for v in [0.1, 0.25, 0.6] {
                    for s in [25.0, 75.0, 100.0, 125.0, 200.0] {
                        let npv = |scheme: &QdFpIterationScheme| {
                            let engine =
                                QdFpAmericanEngine::new(process(today, s, q, r, v, &a365()))
                                    .unwrap()
                                    .with_scheme(scheme.clone());
                            price(&engine, &option).value
                        };
                        let fast = npv(&fast_scheme);
                        let accurate = npv(&accurate_scheme);
                        let lobatto = npv(&lobatto_scheme);
                        stats_accurate.add((fast - accurate).abs());
                        stats_lobatto.add((accurate - lobatto).abs());
                    }
                }
            }
        }
    }
    for (name, stats) in [("fast", &stats_accurate), ("Lobatto", &stats_lobatto)] {
        let std_dev = stats.standard_deviation().unwrap();
        assert!(std_dev <= 1e-4, "{name}: RMSE {std_dev}");
        let max = stats.max().unwrap();
        assert!(max <= 2.5e-3, "{name}: max deviation {max}");
    }
}

#[test]
fn test_qd_engine_with_lobatto_integral() {
    let today = Date::new(5, Month::November, 2022).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(PUT, 40.0),
        american(today, today + years(2)),
    );
    let lobatto_scheme = gauss_lobatto_scheme(10, 30, 1e-10);
    let high_precision_scheme = QdFpIterationScheme::high_precision().unwrap();
    for equation in FP_EQUATIONS {
        for s in [36.0, 40.0 - 1e-8, 40.0, 40.0 + 1e-8, 50.0] {
            let npv = |scheme: &QdFpIterationScheme| {
                let engine = QdFpAmericanEngine::new(process(today, s, 0.01, 0.075, 0.40, &a365()))
                    .unwrap()
                    .with_scheme(scheme.clone())
                    .with_equation(equation);
                price(&engine, &option).value
            };
            let high_precision = npv(&high_precision_scheme);
            let lobatto = npv(&lobatto_scheme);
            assert!(
                (lobatto - high_precision).abs() <= 1e-11,
                "{equation:?} S={s}: tanh-sinh {high_precision}, Lobatto {lobatto}"
            );
        }
    }
}

#[test]
fn test_qd_engines_not_below_exercise_value() {
    let today = Date::new(15, Month::August, 2026).unwrap();
    let cases = [
        (CALL, 60.0, -0.10, 0.06, 0.40, 10),
        (CALL, 80.0, -0.05, 0.06, 0.20, 10),
        (PUT, 140.0, 0.06, 0.00, 0.20, 10),
    ];
    for (option_type, strike, r, q, v, n) in cases {
        let p = process(today, 100.0, q, r, v, &a365());
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let intrinsic = payoff.value(100.0);
        let option = VanillaOption::new(payoff, american(today, today + years(n)));
        let qd_plus = price(&QdPlusAmericanEngine::new(p.clone()), &option).value;
        let qd_fp = price(&QdFpAmericanEngine::new(p).unwrap(), &option).value;
        for (name, calculated) in [("QD+", qd_plus), ("QD-FP", qd_fp)] {
            assert!(
                calculated >= intrinsic,
                "{name} {option_type:?} K={strike}: intrinsic {intrinsic}, calculated {calculated}"
            );
        }
    }
}

#[test]
fn test_qd_negative_dividend_yield() {
    let today = Date::new(5, Month::December, 2022).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(PUT, 90.0),
        american(today, today + Period::new(18, TimeUnit::Months)),
    );
    let tol = 1.5e-2;
    for r in [0.025, 0.5, 0.0, 1e-6] {
        for q in [-0.05, -0.1, -0.5, 0.0] {
            let p = process(today, 100.0, q, r, 0.4, &a365());
            let qd_fp = price(&QdFpAmericanEngine::new(p.clone()).unwrap(), &option).value;
            let qd_plus = price(&QdPlusAmericanEngine::new(p.clone()), &option).value;
            let fdm = price(
                &FdBlackScholesVanillaEngine::new(p)
                    .with_t_grid(800)
                    .with_x_grid(200),
                &option,
            )
            .value;
            let diff = (fdm - qd_fp).abs();
            assert!(diff <= tol, "QD-FP r={r} q={q}: FD {fdm}, QD-FP {qd_fp}");
            let diff = (fdm - qd_plus).abs();
            assert!(
                diff <= 5.0 * tol,
                "QD+ r={r} q={q}: FD {fdm}, QD+ {qd_plus}"
            );
        }
    }
}
