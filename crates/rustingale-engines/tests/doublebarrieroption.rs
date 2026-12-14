//! Port of QuantLib `test-suite/doublebarrieroption.cpp`: European double
//! knock-in and knock-out options with the analytic (Ikeda-Kunitomo) engine
//! and the FD Heston double-barrier engine.
//!
//! The C++ tests check Haug's values to 1e-4 and the FD Heston engine to
//! 0.025; here the values are also checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44.
//!
//! In `rustingale-experimental`, with `ql/experimental/barrieroption`: the Suo-Wang and
//! the two binomial checks of `testEuropeanHaugValues`,
//! `testVannaVolgaDoubleBarrierValues` (`VannaVolgaDoubleBarrierEngine`) and
//! `testMonteCarloDoubleBarrierWithAnalytical` (`MCDoubleBarrierEngine`);
//! the latter's analytic values are checked here against QuantLib's.

use std::sync::{Arc, RwLock};

use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticBarrierEngine, AnalyticDoubleBarrierEngine, AnalyticEuropeanEngine,
    FdHestonDoubleBarrierEngine, double_barrier_implied_volatility,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, DoubleBarrierOption, DoubleBarrierType, PricingEngine,
    VanillaOption,
};
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use DoubleBarrierType::{Kiko, KnockIn, KnockOut, Koki};
use OptionType::{Call, Put};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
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

/// European exercise on `today + round(360 t)`.
fn expiry(t: Real) -> Date {
    today() + (t * 360.0).round() as i32
}

fn option(
    barrier_type: DoubleBarrierType,
    lo: Real,
    hi: Real,
    option_type: OptionType,
    strike: Real,
    t: Real,
) -> DoubleBarrierOption {
    DoubleBarrierOption::new(
        barrier_type,
        lo,
        hi,
        0.0,
        PlainVanillaPayoff::new(option_type, strike),
        Exercise::european(expiry(t)),
    )
}

fn assert_close(what: &str, calculated: Real, expected: Real, tol: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tol,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tol:e}"
    );
}

/// C++ `NewBarrierOptionData` plus C++'s own value: `(barrier type, lo, hi,
/// type, strike, spot, q, r, t, vol, Haug's value, tol, QuantLib 1.44's
/// value)`.
type NewBarrierOptionData = (
    DoubleBarrierType,
    Real,
    Real,
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

#[rustfmt::skip]
const HAUG_VALUES: [NewBarrierOptionData; 11] = [
    // Haug, "Option pricing formulas", 2nd ed., p. 156 (the book uses b
    // instead of q = r - b)
    // type,  lo,   hi,    type, strike, s,     q,   r,   t,    v,    result,  tol,    QuantLib 1.44
    (KnockOut, 50.0, 150.0, Call, 100.0, 100.0, 0.0, 0.1, 0.25, 0.15,  4.3515, 1.0e-4,  4.351_472_431_964_509_7),
    (KnockIn,  80.0, 120.0, Call, 100.0, 100.0, 0.0, 0.1, 0.25, 0.35,  6.7007, 1.0e-4,  6.700_707_987_763_006_9),
    (KnockIn,  80.0, 120.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.15,  3.4340, 1.0e-4,  3.434_015_953_900_823_7),
    (KnockIn,  80.0, 120.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.25,  8.0724, 1.0e-4,  8.072_426_225_882_020_7),
    (KnockIn,  80.0, 120.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.35, 11.6774, 1.0e-4, 11.677_395_716_027_219),

    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.25, 0.15,  3.1460, 1.0e-4,  3.146_022_581_134_578_1),
    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.25, 0.25,  5.9447, 1.0e-4,  5.944_671_741_696_468_3),
    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.25, 0.35,  8.1432, 1.0e-4,  8.143_245_083_781_693),
    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.15,  6.4608, 1.0e-4,  6.460_805_176_656_297_3),
    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.25,  9.5382, 1.0e-4,  9.538_153_775_659_642_6),
    (KnockIn,  90.0, 110.0, Call, 100.0, 100.0, 0.0, 0.1, 0.50, 0.35, 12.2398, 1.0e-4, 12.239_837_915_247_108),
];

/// QuantLib 1.44's FD Heston value, delta, gamma and theta for the knock-out
/// row.
const HAUG_FD_QUANTLIB: (Real, Real, Real, Real) = (
    4.351_277_038_581_946_1,
    0.644_322_365_989_845_6,
    0.049_805_234_380_264_948,
    -11.609_677_599_603_286,
);

#[test]
fn test_european_haug_values() {
    for &(barrier_type, lo, hi, option_type, strike, s, q, r, t, v, expected, tol, quantlib) in
        &HAUG_VALUES
    {
        let process = process(s, q, r, v);
        let option = option(barrier_type, lo, hi, option_type, strike, t);
        let case = format!("{barrier_type} [{lo}, {hi}], t {t}, vol {v}");

        // Ikeda/Kunitomo engine
        let calculated = AnalyticDoubleBarrierEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .value;
        assert_close(&case, calculated, expected, tol);
        assert_close(&format!("{case} vs QuantLib"), calculated, quantlib, 1e-13);

        if barrier_type == KnockOut {
            let heston = HestonProcess::new(
                Arc::clone(process.risk_free_rate()),
                Arc::clone(process.dividend_yield()),
                Arc::clone(process.state_variable()),
                v * v,
                1.0,
                v * v,
                0.001,
                0.0,
            );
            let model = Arc::new(RwLock::new(HestonModel::new(Arc::new(heston)).unwrap()));
            let results = FdHestonDoubleBarrierEngine::new(model)
                .with_t_grid(251)
                .with_x_grid(76)
                .with_v_grid(3)
                .calculate(&option)
                .unwrap();
            assert_close(&format!("{case} Heston"), results.value, expected, 0.025);

            let (value, delta, gamma, theta) = HAUG_FD_QUANTLIB;
            assert_close("FD value", results.value, value, 1e-10);
            assert_close("FD delta", results.delta.unwrap(), delta, 1e-10);
            assert_close("FD gamma", results.gamma.unwrap(), gamma, 1e-10);
            assert_close("FD theta", results.theta.unwrap(), theta, 1e-8);
        }
    }
}

/// Puts, dividends, times other than a year and the series length, against
/// QuantLib 1.44: `(type, lo, hi, option type, strike, spot, q, r, t, vol,
/// values with 5, 0, 1 and 10 terms on each side)`.
type SeriesData = (
    DoubleBarrierType,
    Real,
    Real,
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    [Real; 4],
);

#[rustfmt::skip]
const SERIES_VALUES: [SeriesData; 6] = [
    (KnockOut, 80.0, 130.0, Put,  105.0, 100.0, 0.03, 0.06, 0.7, 0.25,
     [2.910_204_775_394_653_6, 2.979_636_269_227_338_4, 2.910_204_775_401_215_5, 2.910_204_775_394_653_6]),
    (KnockIn,  80.0, 130.0, Put,  105.0, 100.0, 0.03, 0.06, 0.7, 0.25,
     [6.813_254_003_429_195_3, 6.743_822_509_596_510_5, 6.813_254_003_422_633_4, 6.813_254_003_429_195_3]),
    (KnockOut, 80.0, 130.0, Call,  95.0, 110.0, 0.03, 0.06, 1.3, 0.2,
     [3.312_512_745_698_850_1, 7.694_500_138_313_664_2, 3.312_521_263_787_95,    3.312_512_745_698_850_1]),
    (KnockIn,  80.0, 130.0, Call,  95.0, 110.0, 0.03, 0.06, 1.3, 0.2,
     [17.177_196_722_489_533,  12.795_209_329_874_719,  17.177_188_204_400_434,  17.177_196_722_489_533]),
    (KnockOut, 70.0, 140.0, Put,   90.0,  85.0, 0.05, 0.02, 2.1, 0.3,
     [0.290_519_540_986_871_49, 0.346_944_884_196_021_43, 0.290_519_743_447_214_65, 0.290_519_540_986_871_49]),
    (KnockIn,  70.0, 140.0, Put,   90.0,  85.0, 0.05, 0.02, 2.1, 0.3,
     [19.127_026_453_192_528,  19.070_601_109_983_379,  19.127_026_250_732_186,  19.127_026_453_192_528]),
];

#[test]
fn test_series_length_and_puts_match_quantlib() {
    for &(barrier_type, lo, hi, option_type, strike, s, q, r, t, v, values) in &SERIES_VALUES {
        let process = process(s, q, r, v);
        let option = option(barrier_type, lo, hi, option_type, strike, t);
        let default = AnalyticDoubleBarrierEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .value;
        let case = format!("{barrier_type} {option_type} [{lo}, {hi}], t {t}");
        assert_close(&case, default, values[0], 1e-13);
        for (series, expected) in [5, 0, 1, 10].into_iter().zip(values) {
            let calculated = AnalyticDoubleBarrierEngine::new(Arc::clone(&process))
                .with_series(series)
                .calculate(&option)
                .unwrap()
                .value;
            assert_close(
                &format!("{case}, {series} terms"),
                calculated,
                expected,
                1e-13,
            );
        }
    }
}

/// Far barriers are never touched: the knock-out is the vanilla option and
/// the knock-in is worth nothing. One far barrier leaves a single-barrier
/// option. Checked against [`AnalyticEuropeanEngine`] and
/// [`AnalyticBarrierEngine`].
#[test]
fn test_far_barrier_limits() {
    let (s, q, r, v, t) = (100.0, 0.03, 0.06, 0.25, 0.7);
    let process = process(s, q, r, v);
    let engine = AnalyticDoubleBarrierEngine::new(Arc::clone(&process));
    let price = |barrier_type, lo, hi, option_type| {
        engine
            .calculate(&option(barrier_type, lo, hi, option_type, 105.0, t))
            .unwrap()
            .value
    };
    let exercise = Exercise::european(expiry(t));
    for option_type in [Call, Put] {
        let payoff = PlainVanillaPayoff::new(option_type, 105.0);
        let vanilla = AnalyticEuropeanEngine::new(Arc::clone(&process))
            .calculate(&VanillaOption::new(payoff, exercise.clone()))
            .unwrap()
            .value;
        assert_close(
            "knock-out, far",
            price(KnockOut, 5.0, 2000.0, option_type),
            vanilla,
            1e-10,
        );
        assert_close(
            "knock-in, far",
            price(KnockIn, 5.0, 2000.0, option_type),
            0.0,
            1e-10,
        );

        let single = |barrier_type, barrier| {
            AnalyticBarrierEngine::new(Arc::clone(&process))
                .calculate(&BarrierOption::new(
                    barrier_type,
                    barrier,
                    0.0,
                    payoff,
                    exercise.clone(),
                ))
                .unwrap()
                .value
        };
        let what = format!("{option_type}");
        assert_close(
            &format!("{what} down-and-out"),
            price(KnockOut, 85.0, 2000.0, option_type),
            single(BarrierType::DownOut, 85.0),
            1e-10,
        );
        assert_close(
            &format!("{what} up-and-out"),
            price(KnockOut, 5.0, 125.0, option_type),
            single(BarrierType::UpOut, 125.0),
            1e-10,
        );
        assert_close(
            &format!("{what} down-and-in"),
            price(KnockIn, 85.0, 2000.0, option_type),
            single(BarrierType::DownIn, 85.0),
            1e-10,
        );
        assert_close(
            &format!("{what} up-and-in"),
            price(KnockIn, 5.0, 125.0, option_type),
            single(BarrierType::UpIn, 125.0),
            1e-10,
        );
    }
}

/// The analytic values of C++'s `testMonteCarloDoubleBarrierWithAnalytical`
/// (its Monte Carlo half is in `rustingale-experimental`): a put on curves starting two days
/// after the evaluation date, Actual/365 Fixed.
#[test]
fn test_monte_carlo_case_analytic_values() {
    let settlement = Date::new(17, Month::May, 1998).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(36.0).into_arc(),
            Arc::new(FlatForward::continuous(settlement, 0.0, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(settlement, 0.06, dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                settlement,
                Calendar::new(Target::new()),
                0.20,
                dc,
            )),
        )
        .unwrap(),
    );
    let engine = AnalyticDoubleBarrierEngine::new(process);
    let exercise = Exercise::european(Date::new(17, Month::May, 1999).unwrap());
    for (barrier_type, expected) in [
        (KnockIn, 3.808_945_754_895_327_6),
        (KnockOut, 0.035_362_036_701_512_223),
    ] {
        let option = DoubleBarrierOption::new(
            barrier_type,
            36.0 * 0.9,
            36.0 * 1.1,
            0.0,
            PlainVanillaPayoff::new(Put, 40.0),
            exercise.clone(),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close(&format!("{barrier_type}"), calculated, expected, 1e-13);
    }
}

#[test]
fn test_implied_volatility() {
    // (row of SERIES_VALUES, QuantLib 1.44's implied volatility at 1e-10)
    for (row, quantlib) in [(1, 0.249_999_999_996_410_93), (5, 0.300_000_000_000_000_21)] {
        let (barrier_type, lo, hi, option_type, strike, s, q, r, t, v, values) = SERIES_VALUES[row];
        let process = process(s, q, r, v);
        let option = option(barrier_type, lo, hi, option_type, strike, t);
        let implied =
            double_barrier_implied_volatility(&option, values[0], &process, 1e-10, 200, 1e-7, 4.0)
                .unwrap();
        assert_close("implied volatility", implied, v, 1e-9);
        assert_close("implied volatility vs QuantLib", implied, quantlib, 1e-12);
    }

    // a knock-out put is not monotonic in the volatility: QuantLib fails too
    let (barrier_type, lo, hi, option_type, strike, s, q, r, t, v, values) = SERIES_VALUES[0];
    let process = process(s, q, r, v);
    let option = option(barrier_type, lo, hi, option_type, strike, t);
    let error =
        double_barrier_implied_volatility(&option, values[0], &process, 1e-10, 200, 1e-7, 4.0)
            .unwrap_err()
            .to_string();
    assert!(error.contains("root not bracketed"), "{error}");

    let american = DoubleBarrierOption::new(
        KnockIn,
        80.0,
        130.0,
        0.0,
        PlainVanillaPayoff::new(Put, 105.0),
        Exercise::american(today(), expiry(0.7), false).unwrap(),
    );
    assert!(
        double_barrier_implied_volatility(&american, 5.0, &process, 1e-4, 100, 1e-7, 4.0)
            .unwrap_err()
            .to_string()
            .contains("engine not available for non-European barrier option")
    );
    let expired = DoubleBarrierOption::new(
        KnockIn,
        80.0,
        130.0,
        0.0,
        PlainVanillaPayoff::new(Put, 105.0),
        Exercise::european(today() - 1),
    );
    assert!(
        double_barrier_implied_volatility(&expired, 5.0, &process, 1e-4, 100, 1e-7, 4.0)
            .unwrap_err()
            .to_string()
            .contains("option expired")
    );
}

#[test]
fn test_analytic_engine_errors() {
    let engine = AnalyticDoubleBarrierEngine::new(process(100.0, 0.0, 0.1, 0.2));
    let error = |option: DoubleBarrierOption| engine.calculate(&option).unwrap_err().to_string();
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let european = Exercise::european(expiry(0.5));

    assert!(
        error(DoubleBarrierOption::new(
            KnockOut,
            80.0,
            120.0,
            0.0,
            call,
            Exercise::american(today(), expiry(0.5), false).unwrap(),
        ))
        .contains("this engine handles only european options")
    );
    assert!(
        error(DoubleBarrierOption::new(
            KnockOut,
            80.0,
            120.0,
            0.0,
            CashOrNothingPayoff::new(Call, 100.0, 10.0),
            european.clone(),
        ))
        .contains("non-plain payoff given")
    );
    assert!(
        error(DoubleBarrierOption::new(
            KnockOut,
            80.0,
            120.0,
            0.0,
            PlainVanillaPayoff::new(Call, 0.0),
            european.clone(),
        ))
        .contains("strike must be positive")
    );
    for (lo, hi) in [(100.0, 120.0), (80.0, 100.0), (110.0, 120.0)] {
        assert!(
            error(DoubleBarrierOption::new(
                KnockIn,
                lo,
                hi,
                0.0,
                call,
                european.clone()
            ))
            .contains("barrier(s) already touched"),
            "[{lo}, {hi}]"
        );
    }
    for barrier_type in [Kiko, Koki] {
        assert!(
            error(DoubleBarrierOption::new(
                barrier_type,
                80.0,
                120.0,
                0.0,
                call,
                european.clone()
            ))
            .contains(&format!("unsupported double-barrier type: {barrier_type}")),
        );
    }
    let zero_spot = AnalyticDoubleBarrierEngine::new(process(0.0, 0.0, 0.1, 0.2));
    assert!(
        zero_spot
            .calculate(&DoubleBarrierOption::new(
                KnockOut, 80.0, 120.0, 0.0, call, european
            ))
            .unwrap_err()
            .to_string()
            .contains("negative or null underlying given")
    );
}

/// Expired options are worth nothing. One expiring today is not expired (as
/// in the other analytic engines here; C++ counts it as expired and returns
/// 0), and the formulas need a positive time.
#[test]
fn test_expired_and_expiring_options() {
    let engine = AnalyticDoubleBarrierEngine::new(process(100.0, 0.0, 0.1, 0.2));
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let expired = DoubleBarrierOption::new(
        KnockIn,
        80.0,
        120.0,
        0.0,
        call,
        Exercise::european(today() - 1),
    );
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    let expiring =
        DoubleBarrierOption::new(KnockIn, 80.0, 120.0, 0.0, call, Exercise::european(today()));
    assert!(
        engine
            .calculate(&expiring)
            .unwrap_err()
            .to_string()
            .contains("positive time to expiry")
    );
}
