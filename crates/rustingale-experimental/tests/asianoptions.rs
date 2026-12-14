//! Port of the cases QuantLib `test-suite/asianoptions.cpp` runs on the Vecer
//! engine and the continuous geometric Heston one of `ql/experimental`; the
//! others are in `rustingale-engines`.
//!
//! Values labelled "QuantLib 1.44" were printed by a reference program built
//! on it.

use std::sync::Arc;

use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine, AnalyticEuropeanEngine, McAccuracy,
    McDiscreteArithmeticAPEngine,
};
use rustingale_experimental::{
    AnalyticContinuousGeometricAveragePriceAsianHestonEngine, ContinuousArithmeticAsianVecerEngine,
};
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, DiscreteAveragingAsianOption, OptionResults,
    PricingEngine, VanillaOption,
};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use AverageType::{Arithmetic, Geometric};
use OptionType::{Call, Put};

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn flat_rate(r: Real, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), r, dc).unwrap())
}

/// Flat Actual/360 market: spot, dividend yield, rate and volatility.
fn black_scholes([s, q, r, v]: [Real; 4]) -> Arc<GeneralizedBlackScholesProcess> {
    let dc = || DayCounter::from(Actual360::new());
    let vol = BlackConstantVol::new(today(), Calendar::new(NullCalendar::new()), v, dc());
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            flat_rate(q, dc()),
            flat_rate(r, dc()),
            Arc::new(vol),
        )
        .unwrap(),
    )
}

/// Flat Actual/365 market at a rate of 5% and a spot of 100, with `[v0, kappa,
/// theta, sigma, rho]`.
fn heston(q: Real, [v0, kappa, theta, sigma, rho]: [Real; 5]) -> Arc<HestonProcess> {
    let dc = || DayCounter::from(Actual365Fixed::new());
    Arc::new(HestonProcess::new(
        flat_rate(0.05, dc()),
        flat_rate(q, dc()),
        SimpleQuote::new(100.0).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ))
}

/// Kim and Wee's Table 1, which obeys the Feller condition.
const TABLE_1: [Real; 5] = [0.09, 1.15, 0.348, 0.39, -0.64];
/// Their Table 4, which doesn't.
const TABLE_4: [Real; 5] = [0.09, 2.0, 0.09, 1.0, -0.3];
/// Kim, Kim, Kim and Wee's Tables 1 to 3.
const DISCRETE_TABLES: [Real; 5] = [0.09, 1.15, 0.0348, 0.39, -0.64];

fn option(
    average_type: AverageType,
    option_type: OptionType,
    strike: Real,
    days: i32,
) -> ContinuousAveragingAsianOption {
    ContinuousAveragingAsianOption::new(
        average_type,
        PlainVanillaPayoff::new(option_type, strike),
        Exercise::european(today() + days),
    )
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}"
    );
}

/// `testVecerEngine`, and QuantLib 1.44's own values to 1e-10.
#[test]
fn test_vecer_engine() {
    // spot, rate, volatility, years, expected, tolerance, QuantLib 1.44
    #[rustfmt::skip]
    let cases = [
        (1.9, 0.05,   0.5,  1, 0.193174, 1.0e-5, 0.193_173_071_734_338_01),
        (2.0, 0.05,   0.5,  1, 0.246416, 1.0e-5, 0.246_417_603_275_065_34),
        (2.1, 0.05,   0.5,  1, 0.306220, 1.0e-4, 0.306_193_895_957_594_16),
        (2.0, 0.02,   0.1,  1, 0.055986, 2.0e-4, 0.055_823_999_208_437_787),
        (2.0, 0.18,   0.3,  1, 0.218388, 1.0e-4, 0.218_339_422_594_182_29),
        (2.0, 0.0125, 0.25, 2, 0.172269, 1.0e-4, 0.172_256_459_729_192_48),
        (2.0, 0.05,   0.5,  2, 0.350095, 2.0e-4, 0.349_985_809_668_744_49),
    ];
    for (spot, rate, volatility, years, expected, tolerance, quantlib) in cases {
        let engine =
            ContinuousArithmeticAsianVecerEngine::new(black_scholes([spot, 0.0, rate, volatility]))
                .with_grid(200, 200)
                .unwrap();
        let option = option(Arithmetic, Call, 2.0, 360 * years);
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close("published", calculated, expected, tolerance);
        assert_close("QuantLib", calculated, quantlib, 1e-10);
    }
}

/// QuantLib 1.44's values with dividends (also equal to the rate), a later
/// start and puts, and daily fixings by Monte Carlo (not in QuantLib's
/// suite).
#[test]
fn vecer_with_dividends_and_a_later_start() {
    #[rustfmt::skip]
    let cases = [
        (0.00, 60, 0.183_875_900_794_505_58, 0.127_428_691_034_567_55),
        (0.03,  0, 0.141_784_345_869_031_69, 0.122_632_290_091_045_72),
        (0.03, 60, 0.163_889_616_223_910_6,  0.141_542_007_441_945_73),
        (0.05, 60, 0.151_416_607_416_273_11, 0.151_416_607_416_273_11),
        (0.08,  0, 0.116_271_115_537_380_84, 0.144_524_756_933_592_24),
    ];
    for (dividend, start, call, put) in cases {
        let process = black_scholes([2.0, dividend, 0.05, 0.3]);
        let engine = ContinuousArithmeticAsianVecerEngine::new(Arc::clone(&process))
            .with_grid(200, 200)
            .unwrap()
            .with_start_date(today() + start);
        let monte_carlo =
            McDiscreteArithmeticAPEngine::<PseudoRandom>::new(process, McAccuracy::Samples(10_000))
                .unwrap()
                .with_seed(1)
                .with_control_variate(true);
        for (option_type, expected) in [(Call, call), (Put, put)] {
            let case = format!("{option_type:?}, dividends {dividend}, start {start}");
            let continuous = option(Arithmetic, option_type, 2.0, 360);
            let calculated = engine.calculate(&continuous).unwrap().value;
            assert_close(&case, calculated, expected, 1e-10);
            let daily = DiscreteAveragingAsianOption::new(
                Arithmetic,
                (start..=360).map(|day| today() + day).collect(),
                PlainVanillaPayoff::new(option_type, 2.0),
                Exercise::european(today() + 360),
            );
            let simulated = monte_carlo.calculate(&daily).unwrap();
            assert_close(&case, simulated.value, calculated, 5e-4);
        }
        // the option's own start date comes first
        let own = ContinuousAveragingAsianOption::seasoned(
            Arithmetic,
            today() + start,
            PlainVanillaPayoff::new(Call, 2.0),
            Exercise::european(today() + 360),
        );
        let calculated = engine
            .clone()
            .with_start_date(today() + 1)
            .calculate(&own)
            .unwrap()
            .value;
        assert_close("own start", calculated, call, 1e-10);
    }
}

/// `testAnalyticContinuousGeometricAveragePriceHeston`.
#[test]
fn test_analytic_continuous_geometric_average_price_heston() {
    let strikes = [90.0, 95.0, 100.0, 105.0, 110.0];
    // 548 days stand for 1.5 years, for some 5e-3 of the tolerance
    let tables = [
        (
            TABLE_1,
            [
                (73, [10.6571, 6.5871, 3.4478, 1.4552, 0.4724]),
                (548, [16.5030, 13.7625, 11.3374, 9.2245, 7.4122]),
                (1095, [20.5102, 18.3060, 16.2895, 14.4531, 12.7882]),
            ],
        ),
        (
            TABLE_4,
            [
                (73, [10.6425, 6.4362, 3.1578, 1.1936, 0.3609]),
                (548, [14.9955, 11.6707, 8.7767, 6.3818, 4.5118]),
                (1095, [18.1219, 15.2009, 12.5707, 10.2539, 8.2611]),
            ],
        ),
    ];
    for (parameters, rows) in tables {
        let engine =
            AnalyticContinuousGeometricAveragePriceAsianHestonEngine::new(heston(0.0, parameters));
        for (days, prices) in rows {
            for (strike, expected) in strikes.into_iter().zip(prices) {
                let option = option(Geometric, Call, strike, days);
                let calculated = engine.calculate(&option).unwrap().value;
                assert_close(
                    &format!("{days} days, K={strike}"),
                    calculated,
                    expected,
                    1.0e-2,
                );
            }
        }
    }

    // the continuous prices of the later paper; its 30 days are a month
    let rows = [
        (30, [10.1513, 2.0472, 0.0350]),
        (91, [10.8175, 3.5735, 0.4869]),
        (182, [11.8664, 5.0588, 1.3376]),
        (365, [13.5931, 7.1132, 2.8569]),
        (730, [16.0988, 9.9139, 5.2804]),
        (1095, [17.9475, 11.9959, 7.2682]),
    ];
    let engine =
        AnalyticContinuousGeometricAveragePriceAsianHestonEngine::new(heston(0.0, DISCRETE_TABLES));
    for (days, prices) in rows {
        let tolerance = if days == 30 { 2.0e-2 } else { 1.0e-2 };
        for (strike, expected) in [90.0, 100.0, 110.0].into_iter().zip(prices) {
            let option = option(Geometric, Call, strike, days);
            let calculated = engine.calculate(&option).unwrap().value;
            assert_close(
                &format!("{days} days, K={strike}"),
                calculated,
                expected,
                tolerance,
            );
        }
    }
}

/// QuantLib 1.44's values struck at 95 with a dividend yield of 2%, where it
/// is right (not in QuantLib's suite). Its shifted Fourier integral is
/// off by up to some 1e-5.
#[test]
fn continuous_geometric_heston_against_cpp() {
    #[rustfmt::skip]
    let cases = [
        (TABLE_1,           30, 5.485_038_782_560_381_2, 0.451_771_561_088_620_32),
        (TABLE_1,         1095, 16.610_826_599_466_776,  14.083_579_528_692_297),
        (TABLE_4,           73, 6.278_638_199_175_814_4, 1.176_988_284_377_328_7),
        (TABLE_4,          548, 10.634_483_086_442_049,  4.870_019_164_005_324_1),
        (DISCRETE_TABLES,   73, 6.263_698_264_401_013_7, 1.152_707_193_527_243_3),
        (DISCRETE_TABLES, 1095, 12.767_230_208_345_195,  5.444_787_187_987_183),
    ];
    for (parameters, days, call, put) in cases {
        let engine =
            AnalyticContinuousGeometricAveragePriceAsianHestonEngine::new(heston(0.02, parameters));
        for (option_type, expected) in [(Call, call), (Put, put)] {
            let option = option(Geometric, option_type, 95.0, days);
            let calculated = engine.calculate(&option).unwrap().value;
            assert_close(&format!("{days} days"), calculated, expected, 2e-5);
        }
    }
}

/// The continuous average is the limit of frequent fixings, whose price has
/// an error in proportion to their spacing (not in QuantLib's suite). C++'s
/// prices at 10 and 20 years are off by up to 2.
#[test]
fn continuous_geometric_heston_is_the_limit_of_discrete_averages() {
    for parameters in [TABLE_1, TABLE_4, DISCRETE_TABLES] {
        let process = heston(0.02, parameters);
        let discrete =
            AnalyticDiscreteGeometricAveragePriceAsianHestonEngine::new(Arc::clone(&process));
        let continuous = AnalyticContinuousGeometricAveragePriceAsianHestonEngine::new(process);
        for years in [1, 5, 10, 20] {
            let days = 365 * years;
            let limit = continuous
                .calculate(&option(Geometric, Call, 95.0, days))
                .unwrap()
                .value;
            let frequent = [73, 365].map(|per_year| {
                let fixings = per_year * years;
                // every five days and every day
                let dates = (0..=fixings)
                    .map(|i| today() + days * i / fixings)
                    .collect();
                let option = DiscreteAveragingAsianOption::new(
                    Geometric,
                    dates,
                    PlainVanillaPayoff::new(Call, 95.0),
                    Exercise::european(today() + days),
                );
                discrete.calculate(&option).unwrap().value
            });
            let errors = frequent.map(|value| (value - limit).abs());
            assert!(errors[0] < 0.04, "{years} years: {frequent:?} {limit}");
            assert!(
                errors[1] < 0.25 * errors[0],
                "{years} years: {frequent:?} {limit}"
            );
        }
    }
}

/// Expiry and the input the engines refuse (not in QuantLib's suite).
#[test]
fn expiry_and_errors() {
    let check = |result: rustingale_core::Result<OptionResults>, message: &str| {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    };
    let process = black_scholes([2.0, 0.0, 0.05, 0.3]);
    let vecer = ContinuousArithmeticAsianVecerEngine::new(Arc::clone(&process));
    let geometric =
        AnalyticContinuousGeometricAveragePriceAsianHestonEngine::new(heston(0.0, TABLE_1));

    let value = |option| vecer.calculate(&option).unwrap().value;
    assert_close(
        "expired",
        value(option(Arithmetic, Call, 1.5, -1)),
        0.0,
        0.0,
    );
    assert_close("today", value(option(Arithmetic, Call, 1.5, 0)), 0.5, 1e-12);
    let value = |option| geometric.calculate(&option).unwrap().value;
    assert_close(
        "expired",
        value(option(Geometric, Call, 90.0, -1)),
        0.0,
        0.0,
    );
    assert_close(
        "today",
        value(option(Geometric, Put, 110.0, 0)),
        10.0,
        1e-12,
    );

    // averaging on the last day only is all but a vanilla option
    let vanilla = AnalyticEuropeanEngine::new(process)
        .calculate(&VanillaOption::new(
            PlainVanillaPayoff::new(Call, 2.0),
            Exercise::european(today() + 360),
        ))
        .unwrap()
        .value;
    let last_day = vecer
        .clone()
        .with_start_date(today() + 360)
        .calculate(&option(Arithmetic, Call, 2.0, 360))
        .unwrap()
        .value;
    assert_close("vanilla", last_day, vanilla, 1e-15);

    let year = |average_type| option(average_type, Call, 2.0, 360);
    check(vecer.calculate(&year(Geometric)), "not an Arithmetic");
    check(geometric.calculate(&year(Arithmetic)), "not a geometric");
    let early = vecer.clone().with_start_date(today() - 1);
    check(early.calculate(&year(Arithmetic)), "Seasoned");
    let late = vecer.clone().with_start_date(today() + 361);
    check(late.calculate(&year(Arithmetic)), "before Average End");
    let far = option(Arithmetic, Call, 10.0, 360);
    check(vecer.calculate(&far), "spot not on grid");
    assert!(vecer.clone().with_grid(0, 100).is_err());
    assert!(vecer.clone().with_grid(100, 1).is_err());
    assert!(vecer.clone().with_range(0.1, 1.0).is_err());
    assert!(vecer.clone().with_range(0.0, 0.0).is_err());
    let wide = vecer.clone().with_range(-5.0, 1.0).unwrap();
    let worthless = wide.calculate(&far).unwrap().value;
    assert_close("worthless", worthless, 0.0, 1e-3);

    for average_type in [Arithmetic, Geometric] {
        let price = |option: &ContinuousAveragingAsianOption| match average_type {
            Arithmetic => vecer.calculate(option),
            Geometric => geometric.calculate(option),
        };
        let expiry = today() + 360;
        let payoff = PlainVanillaPayoff::new(Call, 2.0);
        let american = Exercise::american(today(), expiry, false).unwrap();
        let option = ContinuousAveragingAsianOption::new(average_type, payoff, american);
        check(price(&option), "not an European Option");
        let digital = CashOrNothingPayoff::new(Call, 2.0, 1.0);
        let option =
            ContinuousAveragingAsianOption::new(average_type, digital, Exercise::european(expiry));
        check(price(&option), "non-plain payoff");
    }
    let seasoned = ContinuousAveragingAsianOption::seasoned(
        Geometric,
        today() - 10,
        PlainVanillaPayoff::new(Call, 90.0),
        Exercise::european(today() + 360),
    );
    check(geometric.calculate(&seasoned), "seasoned");
    let no_strike = option(Geometric, Call, 0.0, 360);
    check(geometric.calculate(&no_strike), "strike must be positive");
}
