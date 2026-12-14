//! Port of QuantLib `test-suite/margrabeoption.cpp`: the analytic European
//! and American exchange-option engines against the published values, and
//! the European engine's Greeks against finite differences.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its
//! own immutable market. C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::{Real, SimpleQuote};
use rustingale_engines::{AnalyticAmericanMargrabeEngine, AnalyticEuropeanMargrabeEngine};
use rustingale_instruments::{
    Instrument, InstrumentResults, MargrabeOption, MargrabeOptionResults, PricingEngine,
};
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
    #[expect(clippy::cast_possible_truncation, reason = "a day count")]
    let days = (t * 360.0).round() as i32;
    today() + days
}

/// Flat Black-Scholes-Merton market on `reference`, all curves Actual/360.
fn process_on(
    reference: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(reference, q, dc()).unwrap()),
            Arc::new(FlatForward::continuous(reference, r, dc()).unwrap()),
            Arc::new(BlackConstantVol::new(
                reference,
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process_on(today(), s, q, r, v)
}

/// The two assets' market: `(s, q, v)` each, a shared risk-free rate `r`.
fn european(
    reference: Date,
    asset1: (Real, Real, Real),
    asset2: (Real, Real, Real),
    r: Real,
    rho: Real,
    option: &MargrabeOption,
) -> MargrabeOptionResults {
    AnalyticEuropeanMargrabeEngine::new(
        process_on(reference, asset1.0, asset1.1, r, asset1.2),
        process_on(reference, asset2.0, asset2.1, r, asset2.2),
        rho,
    )
    .calculate(option)
    .unwrap()
}

/// "Exchange one asset for another" values from the article C++ cites
/// (p. 52) and quantities from C++'s Excel calculations: `(s1, s2, q1, q2,
/// div1, div2, r, t, v1, v2, rho, [value, delta1, delta2, gamma1, gamma2,
/// theta])`, all to 1e-3, and a rho of zero.
#[test]
fn test_euro_exchange_two_assets() {
    #[rustfmt::skip]
    let values = [
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, -0.50, [2.125, 0.841, -0.818, 0.112, 0.135, -2.043]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, -0.50, [2.199, 0.813, -0.784, 0.109, 0.132, -2.723]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, -0.50, [2.283, 0.788, -0.753, 0.105, 0.126, -3.419]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.00, [2.045, 0.883, -0.870, 0.108, 0.131, -1.168]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.00, [2.091, 0.857, -0.838, 0.112, 0.135, -1.698]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.00, [2.152, 0.830, -0.805, 0.111, 0.134, -2.302]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.50, [1.974, 0.946, -0.942, 0.079, 0.096, -0.126]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.50, [1.989, 0.929, -0.922, 0.092, 0.111, -0.398]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.50, [2.019, 0.902, -0.891, 0.104, 0.125, -0.838]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, -0.50, [2.762, 0.672, -0.602, 0.072, 0.087, -1.207]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, -0.50, [2.989, 0.661, -0.578, 0.064, 0.078, -1.457]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, -0.50, [3.228, 0.653, -0.557, 0.058, 0.070, -1.712]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.00, [2.479, 0.695, -0.640, 0.085, 0.102, -0.874]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.00, [2.650, 0.680, -0.616, 0.077, 0.093, -1.078]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.00, [2.847, 0.668, -0.592, 0.069, 0.083, -1.302]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, [2.138, 0.746, -0.713, 0.106, 0.128, -0.416]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, [2.231, 0.728, -0.689, 0.099, 0.120, -0.550]),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, [2.374, 0.707, -0.659, 0.090, 0.109, -0.741]),
        (22.0, 10.0, 1, 2, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, [2.138, 0.746, -1.426, 0.106, 0.255, -0.987]),
        (11.0, 20.0, 2, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, [2.231, 1.455, -0.689, 0.198, 0.120, 0.410]),
        (11.0, 10.0, 2, 2, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, [2.374, 1.413, -1.317, 0.181, 0.219, -0.336]),
    ];
    for (s1, s2, q1, q2, div1, div2, r, t, v1, v2, rho, expected) in values {
        let option = MargrabeOption::new(q1, q2, Exercise::european(time_to_days(t))).unwrap();
        let results = european(today(), (s1, div1, v1), (s2, div2, v2), r, rho, &option);
        let calculated = [
            results.results.value,
            results.delta1().unwrap(),
            results.delta2().unwrap(),
            results.gamma1().unwrap(),
            results.gamma2().unwrap(),
            results.results.theta.unwrap(),
        ];
        for ((name, calculated), expected) in
            ["value", "delta1", "delta2", "gamma1", "gamma2", "theta"]
                .iter()
                .zip(calculated)
                .zip(expected)
        {
            assert!(
                (calculated - expected).abs() <= 1e-3,
                "{name} s1 {s1} s2 {s2} t {t} v2 {v2} rho {rho}: {calculated} vs {expected}"
            );
        }
        assert_eq!(results.results.rho, Some(0.0));
    }
}

/// The European engine's Greeks against central differences: spot 22 and
/// 20, three dividend and rate scenarios, vols 20% and 15%, correlation
/// -0.5, 0.1 and 0.5 years; relative to the first spot, within 1e-5. Theta
/// reprices the whole market a day earlier and later, as C++ moves its
/// evaluation date.
#[test]
fn test_greeks() {
    let (u1, u2, v1, v2, correlation) = (22.0, 20.0, 0.20, 0.15, -0.5);
    let tolerance = 1.0e-5;
    for residual_time in [0.1, 0.5] {
        let option =
            MargrabeOption::new(1, 1, Exercise::european(time_to_days(residual_time))).unwrap();
        for ((q1, q2), r) in [(0.06, 0.04), (0.16, 0.14), (0.04, 0.02)]
            .into_iter()
            .flat_map(|q| [0.1, 0.2, 0.08].map(|r| (q, r)))
        {
            let price = |reference: Date, s1: Real, s2: Real, r: Real| {
                european(
                    reference,
                    (s1, q1, v1),
                    (s2, q2, v2),
                    r,
                    correlation,
                    &option,
                )
            };
            let results = price(today(), u1, u2, r);
            let value = results.results.value;
            if value <= u1 * 1.0e-5 {
                continue;
            }
            let du = u1 * 1.0e-4;
            let up1 = price(today(), u1 + du, u2, r);
            let down1 = price(today(), u1 - du, u2, r);
            let du2 = du;
            let up2 = price(today(), u1, u2 + du2, r);
            let down2 = price(today(), u1, u2 - du2, r);
            let dr = r * 1.0e-4;
            let dt = dc().year_fraction(today() - 1, today() + 1);
            let expected = [
                (
                    "delta1",
                    (up1.results.value - down1.results.value) / (2.0 * du),
                ),
                (
                    "gamma1",
                    (up1.delta1().unwrap() - down1.delta1().unwrap()) / (2.0 * du),
                ),
                (
                    "delta2",
                    (up2.results.value - down2.results.value) / (2.0 * du2),
                ),
                (
                    "gamma2",
                    (up2.delta2().unwrap() - down2.delta2().unwrap()) / (2.0 * du2),
                ),
                (
                    "rho",
                    (price(today(), u1, u2, r + dr).results.value
                        - price(today(), u1, u2, r - dr).results.value)
                        / (2.0 * dr),
                ),
                (
                    "theta",
                    (price(today() + 1, u1, u2, r).results.value
                        - price(today() - 1, u1, u2, r).results.value)
                        / dt,
                ),
            ];
            let calculated = [
                results.delta1().unwrap(),
                results.gamma1().unwrap(),
                results.delta2().unwrap(),
                results.gamma2().unwrap(),
                results.results.rho.unwrap(),
                results.results.theta.unwrap(),
            ];
            for ((greek, expected), calculated) in expected.into_iter().zip(calculated) {
                let error = (expected - calculated).abs() / u1;
                assert!(
                    error <= tolerance,
                    "{greek} t {residual_time} q1 {q1} r {r}: {calculated} vs {expected}"
                );
            }
        }
    }
}

/// Haug's American exchange-option values: `(s1, s2, q1, q2, div1, div2, r,
/// t, v1, v2, rho, value)`, to 1e-3.
#[test]
fn test_american_exchange_two_assets() {
    #[rustfmt::skip]
    let values = [
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, -0.50, 2.1357),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, -0.50, 2.2074),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, -0.50, 2.2902),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.00, 2.0592),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.00, 2.1032),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.00, 2.1618),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.50, 2.0001),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.50, 2.0110),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.50, 2.0359),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, -0.50, 2.8051),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, -0.50, 3.0288),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, -0.50, 3.2664),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.00, 2.5282),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.00, 2.6945),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.00, 2.8893),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, 2.2053),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, 2.2906),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, 2.4261),
    ];
    for (s1, s2, q1, q2, div1, div2, r, t, v1, v2, rho, expected) in values {
        let exercise = Exercise::american(today(), time_to_days(t), false).unwrap();
        let option = MargrabeOption::new(q1, q2, exercise).unwrap();
        let calculated = AnalyticAmericanMargrabeEngine::new(
            process(s1, div1, r, v1),
            process(s2, div2, r, v2),
            rho,
        )
        .calculate(&option)
        .unwrap()
        .results
        .value;
        assert!(
            (calculated - expected).abs() <= 1e-3,
            "t {t} v2 {v2} rho {rho}: {calculated} vs {expected}"
        );
    }
}

/// Inputs for the QuantLib 1.44 references: `(s1, s2, q1, q2, div1, div2, r1,
/// r2, days, v1, v2, rho)`. The second asset's risk-free rate differs from
/// the first's in two cases: the engines read only the first process's.
type Case = (
    Real,
    Real,
    u32,
    u32,
    Real,
    Real,
    Real,
    Real,
    i32,
    Real,
    Real,
    Real,
);

#[rustfmt::skip]
const CASES: [Case; 4] = [
    (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 36, 0.20, 0.15, -0.5),
    (22.0, 10.0, 1, 2, 0.06, 0.04, 0.10, 0.10, 180, 0.20, 0.15, 0.5),
    (100.0, 95.0, 3, 2, 0.01, 0.03, 0.05, 0.02, 400, 0.3, 0.25, 0.3),
    (50.0, 60.0, 2, 1, 0.0, 0.02, 0.03, 0.07, 250, 0.25, 0.4, -0.2),
];

/// Both engines against QuantLib 1.44 to 1e-12: European value, deltas,
/// gammas and theta, and the American value.
#[test]
fn margrabe_against_cpp() {
    #[rustfmt::skip]
    let european_expected = [
        [2.125061998711741, 0.84066872926486413, -0.81848250225576336, 0.11159670646964687, 0.13503201482827271, -2.0431955534980148],
        [2.1378097435208261, 0.74550632441566966, -1.4263329393623905, 0.10552902208955742, 0.25538023345672889, -0.9869837619955929],
        [115.93421302452995, 2.7902282754447554, -1.7167222581046901, 0.0033878433492549758, 0.0056307645693988518, -6.8775294455361786],
        [42.536695574938634, 1.8508227216414697, -0.83340734178558062, 0.0066031424265826843, 0.0091710311480315051, -5.3334010275875805],
    ];
    let american_expected = [
        2.1356707609402625,
        2.2052884575726859,
        115.93467096260116,
        42.536695574938626,
    ];
    for ((case, european), american) in CASES
        .into_iter()
        .zip(european_expected)
        .zip(american_expected)
    {
        let (s1, s2, q1, q2, div1, div2, r1, r2, days, v1, v2, rho) = case;
        let p1 = process(s1, div1, r1, v1);
        let p2 = process(s2, div2, r2, v2);
        let option = MargrabeOption::new(q1, q2, Exercise::european(today() + days)).unwrap();
        let results = AnalyticEuropeanMargrabeEngine::new(Arc::clone(&p1), Arc::clone(&p2), rho)
            .calculate(&option)
            .unwrap();
        let calculated = [
            results.results.value,
            results.delta1().unwrap(),
            results.delta2().unwrap(),
            results.gamma1().unwrap(),
            results.gamma2().unwrap(),
            results.results.theta.unwrap(),
        ];
        for (calculated, expected) in calculated.into_iter().zip(european) {
            assert!(
                (calculated - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "european {s1}/{s2}: {calculated} vs {expected}"
            );
        }
        let exercise = Exercise::american(today(), today() + days, false).unwrap();
        let option = MargrabeOption::new(q1, q2, exercise).unwrap();
        let calculated = AnalyticAmericanMargrabeEngine::new(p1, p2, rho)
            .calculate(&option)
            .unwrap()
            .results
            .value;
        assert!(
            (calculated - american).abs() <= 1e-12 * american.abs().max(1.0),
            "american {s1}/{s2}: {calculated} vs {american}"
        );
    }
}

fn err<T: std::fmt::Debug>(result: rustingale_core::Result<T>) -> String {
    result.unwrap_err().to_string()
}

/// Quantities must be positive; expiry follows the last exercise date.
#[test]
fn construction_errors() {
    let exercise = Exercise::european(today() + 90);
    assert!(
        err(MargrabeOption::new(0, 1, exercise.clone()))
            .contains("quantity of asset 1 must be positive")
    );
    assert!(
        err(MargrabeOption::new(1, 0, exercise.clone()))
            .contains("quantity of asset 2 must be positive")
    );
    let option = MargrabeOption::new(2, 3, exercise).unwrap();
    assert_eq!((option.q1(), option.q2()), (2, 3));
    assert_eq!(option.exercise().last_date().unwrap(), today() + 90);
    assert!(!option.is_expired(today() + 90).unwrap());
    assert!(option.is_expired(today() + 91).unwrap());
}

/// Options past expiry are worth nothing, with zero Greeks; options
/// expiring today are not expired.
#[test]
fn expired_options() {
    let p1 = process(22.0, 0.06, 0.1, 0.2);
    let p2 = process(20.0, 0.04, 0.1, 0.15);
    let european = AnalyticEuropeanMargrabeEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.0);
    let american = AnalyticAmericanMargrabeEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.0);
    let past = MargrabeOption::new(1, 1, Exercise::european(today() - 1)).unwrap();
    let results = european.calculate(&past).unwrap();
    assert_eq!(results.results.value, 0.0);
    for greek in [
        results.delta1,
        results.delta2,
        results.gamma1,
        results.gamma2,
        results.results.theta,
    ] {
        assert_eq!(greek, Some(0.0));
    }
    let past = MargrabeOption::new(
        1,
        1,
        Exercise::american(today() - 10, today() - 1, false).unwrap(),
    )
    .unwrap();
    assert_eq!(american.calculate(&past).unwrap().results.value, 0.0);
    assert_eq!(american.calculate(&past).unwrap().delta1, Some(0.0));
}

/// Each engine prices only its own exercise; missing results are errors.
#[test]
fn engine_errors() {
    let p1 = process(22.0, 0.06, 0.1, 0.2);
    let p2 = process(20.0, 0.04, 0.1, 0.15);
    let american_option = MargrabeOption::new(
        1,
        1,
        Exercise::american(today(), today() + 90, false).unwrap(),
    )
    .unwrap();
    let european_option = MargrabeOption::new(1, 1, Exercise::european(today() + 90)).unwrap();
    assert!(
        err(
            AnalyticEuropeanMargrabeEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.0)
                .calculate(&american_option)
        )
        .contains("not an European Option")
    );
    let american = AnalyticAmericanMargrabeEngine::new(p1, p2, 0.0);
    assert!(err(american.calculate(&european_option)).contains("not an American option"));
    let results = american.calculate(&american_option).unwrap();
    assert!(results.results.value > 0.0);
    assert_eq!(results.npv(), results.results.value);
    assert!(err(results.delta1()).contains("delta1 not provided"));
    assert!(err(results.delta2()).contains("delta2 not provided"));
    assert!(err(results.gamma1()).contains("gamma1 not provided"));
    assert!(err(results.gamma2()).contains("gamma2 not provided"));
}

/// Options expiring today are not expired. The European value is the
/// intrinsic value (theta divides by the zero time and is NaN, as in C++);
/// the American engine's flat yields are 0/0, so pricing it is an error.
#[test]
fn expiring_today() {
    let p1 = process(22.0, 0.06, 0.1, 0.2);
    let p2 = process(20.0, 0.04, 0.1, 0.15);
    let option = MargrabeOption::new(1, 1, Exercise::european(today())).unwrap();
    let results = AnalyticEuropeanMargrabeEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.0)
        .calculate(&option)
        .unwrap();
    assert!((results.results.value - 2.0).abs() <= 1e-12);
    assert_eq!(results.delta1, Some(1.0));
    assert!(results.results.theta.unwrap().is_nan());
    let option =
        MargrabeOption::new(1, 1, Exercise::american(today(), today(), false).unwrap()).unwrap();
    assert!(
        AnalyticAmericanMargrabeEngine::new(p1, p2, 0.0)
            .calculate(&option)
            .is_err()
    );
}
