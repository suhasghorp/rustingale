//! Port of QuantLib `test-suite/compoundoption.cpp`: the analytic
//! compound-option engine against put-call parity and published values and
//! Greeks.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its
//! own immutable market. C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{AnalyticCompoundOptionEngine, AnalyticEuropeanEngine};
use rustingale_instruments::{CompoundOption, Instrument, PricingEngine, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, ZeroCurve};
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

/// Flat Black-Scholes-Merton market, all curves Actual/360.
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

fn compound(
    mother: OptionType,
    daughter: OptionType,
    strike_mother: Real,
    strike_daughter: Real,
    maturity_mother: Date,
    maturity_daughter: Date,
) -> CompoundOption {
    CompoundOption::new(
        PlainVanillaPayoff::new(mother, strike_mother),
        Exercise::european(maturity_mother),
        PlainVanillaPayoff::new(daughter, strike_daughter),
        Exercise::european(maturity_daughter),
    )
    .unwrap()
}

/// Wystup's put-call parity ("Foreign Exchange Risk", eq. 9.5): a call on
/// the daughter less a put on it, plus the mother strike discounted, is the
/// daughter; to 1e-8. `(daughter type, mother strike, daughter strike, s,
/// q, r, mother t, daughter t, v)`.
#[test]
fn test_put_call_parity() {
    #[rustfmt::skip]
    let values = [
        (Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11),
        (Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11),
        (Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22),
        (Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22),
        (Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08),
        (Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08),
        (Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17),
        (Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17),
    ];
    for (daughter, strike_mother, strike_daughter, s, q, r, t_mother, t_daughter, v) in values {
        let process = process(s, q, r, v);
        let (maturity_mother, maturity_daughter) =
            (time_to_days(t_mother), time_to_days(t_daughter));
        let engine = AnalyticCompoundOptionEngine::new(Arc::clone(&process));
        let price = |mother| {
            engine
                .calculate(&compound(
                    mother,
                    daughter,
                    strike_mother,
                    strike_daughter,
                    maturity_mother,
                    maturity_daughter,
                ))
                .unwrap()
                .value
        };
        let vanilla = AnalyticEuropeanEngine::new(Arc::clone(&process))
            .calculate(&VanillaOption::new(
                PlainVanillaPayoff::new(daughter, strike_daughter),
                Exercise::european(maturity_daughter),
            ))
            .unwrap()
            .value;
        let discounted_strike = strike_mother
            * process
                .risk_free_rate()
                .discount(maturity_mother, false)
                .unwrap();
        let calculated = price(Call) + discounted_strike - price(Put) - vanilla;
        assert!(
            calculated.abs() <= 1e-8,
            "{daughter:?} s {s}: parity off by {calculated}"
        );
    }
}

/// Haug's value (first row) and sitmo.com's and mathfinance's values and
/// Greeks: `(mother, daughter, mother strike, daughter strike, s, q, r,
/// mother t, daughter t, v, [value, delta, gamma, vega, theta])`, all to
/// 1e-3.
#[test]
fn test_values() {
    #[rustfmt::skip]
    let values = [
        (Put, Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, [21.1965, -0.1966, 0.0007, -32.1241, -3.3837]),
        (Call, Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, [17.5945, 0.3219, 0.0038, 106.5185, -65.1614]),
        (Call, Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, [18.7128, -0.2906, 0.0036, 103.3856, -46.6982]),
        (Put, Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, [15.2601, 0.1760, 0.0005, -35.2570, -10.1126]),
        (Call, Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, [0.0729, 0.6614, 2.5762, 0.5812, -0.0297]),
        (Call, Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, [0.0074, -0.1334, 1.9681, 0.2933, -0.0155]),
        (Put, Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, [0.0021, -0.0426, 0.7252, -0.0052, -0.0058]),
        (Put, Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, [0.0192, 0.1626, 0.1171, -0.2931, -0.0028]),
        (Call, Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, [0.4419, 0.1049, 0.0195, 11.3368, -6.2871]),
        (Call, Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, [2.6112, -0.3618, 0.0337, 28.4843, -13.4124]),
        (Put, Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, [4.1616, -0.3174, 0.0024, -26.6403, -2.2720]),
        (Put, Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, [1.0914, 0.1748, 0.0165, -9.4928, -4.8995]),
        (Call, Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, [0.0099, 0.0285, 0.0688, 0.7764, -0.0027]),
        (Call, Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, [0.9826, -0.7224, 0.2158, 2.7279, -0.3332]),
        (Put, Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, [0.3585, -0.0720, -0.0835, -1.5633, -0.0117]),
        (Put, Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, [0.0168, 0.0378, 0.0635, 0.3882, 0.0021]),
        (Call, Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, [0.0680, 0.4937, 2.1271, 0.4418, -0.0843]),
        (Call, Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, [0.0605, -0.4169, 2.0836, 0.4330, -0.0697]),
        (Put, Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, [0.0081, -0.0417, 0.0761, -0.0045, -0.0020]),
        (Put, Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, [0.0078, 0.0413, 0.0326, -0.0133, -0.0016]),
    ];
    for (mother, daughter, km, kd, s, q, r, t_mother, t_daughter, v, expected) in values {
        let option = compound(
            mother,
            daughter,
            km,
            kd,
            time_to_days(t_mother),
            time_to_days(t_daughter),
        );
        let results = AnalyticCompoundOptionEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap();
        let calculated = [
            results.value,
            results.delta.unwrap(),
            results.gamma.unwrap(),
            results.vega.unwrap(),
            results.theta.unwrap(),
        ];
        for ((name, calculated), expected) in ["value", "delta", "gamma", "vega", "theta"]
            .iter()
            .zip(calculated)
            .zip(expected)
        {
            assert!(
                (calculated - expected).abs() <= 1e-3,
                "{name} {mother:?} on {daughter:?} s {s}: {calculated} vs {expected}"
            );
        }
    }
}

/// Sloped zero curves (r from 3% to 6%, q from 1% to 3% over two years) and
/// Black vols 20%, 25%, 22% and 30% at 90, 180, 360 and 720 days.
fn sloped_process() -> Arc<GeneralizedBlackScholesProcess> {
    let curve = |rates: [Real; 4]| {
        let dates = [0, 180, 360, 720].map(|d| today() + d).to_vec();
        Arc::new(ZeroCurve::new(dates, rates.to_vec(), dc()).unwrap())
    };
    let vols = BlackVarianceCurve::new(
        today(),
        &[90, 180, 360, 720].map(|d| today() + d),
        &[0.2, 0.25, 0.22, 0.3],
        dc(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        curve([0.01, 0.015, 0.02, 0.03]),
        curve([0.03, 0.04, 0.05, 0.06]),
        Arc::new(vols),
    ))
}

/// Against QuantLib 1.44 to 1e-12: on flat markets, and on sloped curves
/// with a term structure of volatility, where C++'s choice of the times
/// and volatilities read shows (the last value is even negative).
#[test]
fn compound_against_cpp() {
    // (mother, daughter, mother strike, daughter strike, mother days,
    // daughter days, [value, delta, gamma, vega, theta])
    #[rustfmt::skip]
    let flat = [
        ((500.0, 0.03, 0.08, 0.35), (Put, Call, 50.0, 520.0, 90, 180, [21.196483406605388, -0.19663871806338315, 0.0006527526774319617, -32.124034064243041, -3.383588749063895])),
        ((500.0, 0.03, 0.08, 0.35), (Call, Put, 50.0, 520.0, 90, 180, [18.712966841243365, -0.29056358520860126, 0.0036218207433759099, 103.38561959697188, -46.698003155429099])),
        ((1.2, 0.0, 0.01, 0.11), (Call, Call, 0.05, 1.14, 180, 720, [0.072851674387481746, 0.6614022941308757, 2.5762138255074243, 0.58118371077081632, -0.029652285633516361])),
        ((1.2, 0.0, 0.01, 0.11), (Put, Put, 0.05, 1.14, 180, 720, [0.01918150988558015, 0.16257141796314845, 0.11709236125989156, -0.29314864054651085, -0.0027791505679981522])),
    ];
    #[rustfmt::skip]
    let sloped = [
        (Call, Call, 5.0, 105.0, 120, 400, [4.8708074770045364, 0.42465528503032784, 0.021305842945263078, 36.623415612077537, -7.0673505322095815]),
        (Put, Call, 5.0, 105.0, 120, 400, [0.71900797500224445, -0.088656911906051683, 0.0058145382886479521, -4.3699519519833308, -1.3462830264422903]),
        (Call, Put, 8.0, 95.0, 250, 600, [2.8704580183286903, -0.16685856389984122, 0.0088431563233223251, 25.665705439016815, -2.948310063040021]),
        (Put, Put, 3.0, 95.0, 250, 600, [-0.12630647071390566, 0.042957055687064288, 0.0012390588965489125, -4.8662979289308437, -0.64206018708555657]),
    ];
    let cases = flat
        .into_iter()
        .map(|((s, q, r, v), case)| (process(s, q, r, v), case))
        .chain(sloped.into_iter().map(|case| (sloped_process(), case)));
    for (process, (mother, daughter, km, kd, dm, dd, expected)) in cases {
        let option = compound(mother, daughter, km, kd, today() + dm, today() + dd);
        let results = AnalyticCompoundOptionEngine::new(process)
            .calculate(&option)
            .unwrap();
        let calculated = [
            results.value,
            results.delta.unwrap(),
            results.gamma.unwrap(),
            results.vega.unwrap(),
            results.theta.unwrap(),
        ];
        for (calculated, expected) in calculated.into_iter().zip(expected) {
            assert!(
                (calculated - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "{mother:?} on {daughter:?} {dm}/{dd}: {calculated} vs {expected}"
            );
        }
    }
}

fn err<T: std::fmt::Debug>(result: rustingale_core::Result<T>) -> String {
    result.unwrap_err().to_string()
}

/// The mother may not expire after the daughter; expiry follows the
/// mother.
#[test]
fn construction_errors() {
    let payoff = PlainVanillaPayoff::new(Call, 10.0);
    assert!(
        err(CompoundOption::new(
            payoff,
            Exercise::european(today() + 91),
            payoff,
            Exercise::european(today() + 90),
        ))
        .contains("maturity of compound option exceeds maturity of underlying option")
    );
    let option = compound(Put, Call, 5.0, 100.0, today() + 90, today() + 180);
    assert_eq!(option.mother_payoff(), PlainVanillaPayoff::new(Put, 5.0));
    assert_eq!(
        option.daughter_payoff(),
        PlainVanillaPayoff::new(Call, 100.0)
    );
    assert_eq!(option.mother_exercise().last_date().unwrap(), today() + 90);
    assert_eq!(
        option.daughter_exercise().last_date().unwrap(),
        today() + 180
    );
    assert!(!option.is_expired(today() + 90).unwrap());
    assert!(option.is_expired(today() + 91).unwrap());
    // same expiries are allowed, as in C++
    let _ = compound(Put, Call, 5.0, 100.0, today() + 90, today() + 90);
}

/// Past the mother's expiry the option is worth nothing, with zero Greeks.
#[test]
fn expired_options() {
    let option = compound(Call, Call, 5.0, 100.0, today() - 1, today() + 90);
    let results = AnalyticCompoundOptionEngine::new(process(100.0, 0.0, 0.05, 0.2))
        .calculate(&option)
        .unwrap();
    assert_eq!(results.value, 0.0);
    for greek in [results.delta, results.gamma, results.vega, results.theta] {
        assert_eq!(greek, Some(0.0));
    }
}

/// The engine's checks: positive strikes and spot, a mother expiring after
/// today and before the daughter.
#[test]
fn engine_errors() {
    let engine = AnalyticCompoundOptionEngine::new(process(100.0, 0.0, 0.05, 0.2));
    let price = |km, kd, dm, dd| {
        err(engine.calculate(&compound(Call, Call, km, kd, today() + dm, today() + dd)))
    };
    assert!(price(5.0, 0.0, 90, 180).contains("Daughter strike must be positive"));
    assert!(price(0.0, 100.0, 90, 180).contains("Mother strike must be positive"));
    assert!(price(5.0, 100.0, 0, 180).contains("the compound option expires today"));
    assert!(price(5.0, 100.0, 90, 90).contains("expires with the compound option"));
    let option = compound(Call, Call, 5.0, 100.0, today() + 90, today() + 180);
    assert!(
        err(AnalyticCompoundOptionEngine::new(process(0.0, 0.0, 0.05, 0.2)).calculate(&option))
            .contains("negative or null underlying given")
    );
}
