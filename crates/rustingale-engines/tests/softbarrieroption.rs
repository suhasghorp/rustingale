//! Port of QuantLib `test-suite/softbarrieroption.cpp`.
//!
//! C++ prices on today's date; here on 8 December 2026. Values "of QuantLib
//! 1.44" were computed with the reference C++ build.

use std::sync::Arc;

use rustingale_core::{
    OptionType::{self, Call, Put},
    PlainVanillaPayoff, Real, Result, SimpleQuote,
};
use rustingale_engines::{
    AnalyticBarrierEngine, AnalyticEuropeanEngine, AnalyticSoftBarrierEngine,
    soft_barrier_implied_volatility,
};
use rustingale_instruments::{
    BarrierOption,
    BarrierType::{self, DownIn, DownOut, UpIn, UpOut},
    OptionResults, PricingEngine, SoftBarrierOption, VanillaOption,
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

fn european(days: i32) -> Exercise {
    Exercise::european(today() + days)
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

#[track_caller]
fn assert_near(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}, tolerance {tolerance}"
    );
}

fn vanilla(payoff: PlainVanillaPayoff, days: i32, p: &Arc<GeneralizedBlackScholesProcess>) -> Real {
    AnalyticEuropeanEngine::new(Arc::clone(p))
        .calculate(&VanillaOption::new(payoff, european(days)))
        .unwrap()
        .value
}

type Terms = (BarrierType, OptionType, Real, (Real, Real));

/// Soft-barrier option: types, strike and barrier range.
fn price(
    (barrier_type, option_type, strike, (lo, hi)): Terms,
    days: i32,
    p: &Arc<GeneralizedBlackScholesProcess>,
) -> Result<OptionResults> {
    let payoff = PlainVanillaPayoff::new(option_type, strike);
    let option = SoftBarrierOption::new(barrier_type, lo, hi, payoff, european(days))?;
    AnalyticSoftBarrierEngine::new(Arc::clone(p)).calculate(&option)
}

/// The average of the hard-barrier options over the range.
fn average_hard_barrier(
    (barrier_type, option_type, strike, (lo, hi)): Terms,
    days: i32,
    p: &Arc<GeneralizedBlackScholesProcess>,
) -> Real {
    const N: i32 = 2000;
    let engine = AnalyticBarrierEngine::new(Arc::clone(p));
    let payoff = PlainVanillaPayoff::new(option_type, strike);
    let sum: Real = (0..N)
        .map(|i| {
            let barrier = lo + (hi - lo) * (Real::from(i) + 0.5) / Real::from(N);
            let option = BarrierOption::new(barrier_type, barrier, 0.0, payoff, european(days));
            engine.calculate(&option).unwrap().value
        })
        .sum();
    sum / Real::from(N)
}

/// Values from Haug, "The complete guide to option pricing formulas", 2nd
/// ed., p. 166: `(low barrier, time, volatility, value)`, for down-and-out
/// calls with spot and strike at 100 and the high barrier at 95. C++ leaves
/// out the row at 90, 1.0 and 0.3 (Haug's 7.2046), which it misses by 3e-4.
#[test]
fn test_soft_barrier_haug() {
    #[rustfmt::skip]
    let cases = [
        (95.0, 0.5, 0.1, 3.8075),
        (90.0, 0.5, 0.1, 4.0175),
        (85.0, 0.5, 0.1, 4.0529),
        (80.0, 0.5, 0.1, 4.0648),
        (75.0, 0.5, 0.1, 4.0708),
        (70.0, 0.5, 0.1, 4.0744),
        (65.0, 0.5, 0.1, 4.0768),
        (60.0, 0.5, 0.1, 4.0785),
        (55.0, 0.5, 0.1, 4.0798),
        (50.0, 0.5, 0.1, 4.0808),
        (95.0, 0.5, 0.2, 4.5263),
        (90.0, 0.5, 0.2, 5.5615),
        (85.0, 0.5, 0.2, 6.0394),
        (80.0, 0.5, 0.2, 6.2594),
        (75.0, 0.5, 0.2, 6.3740),
        (70.0, 0.5, 0.2, 6.4429),
        (65.0, 0.5, 0.2, 6.4889),
        (60.0, 0.5, 0.2, 6.5217),
        (55.0, 0.5, 0.2, 6.5463),
        (50.0, 0.5, 0.2, 6.5654),
        (95.0, 0.5, 0.3, 4.7297),
        (90.0, 0.5, 0.3, 6.2595),
        (85.0, 0.5, 0.3, 7.2496),
        (80.0, 0.5, 0.3, 7.8567),
        (75.0, 0.5, 0.3, 8.2253),
        (70.0, 0.5, 0.3, 8.4578),
        (65.0, 0.5, 0.3, 8.6142),
        (60.0, 0.5, 0.3, 8.7260),
        (55.0, 0.5, 0.3, 8.8099),
        (50.0, 0.5, 0.3, 8.8751),
        (95.0, 1.0, 0.1, 5.4187),
        (90.0, 1.0, 0.1, 6.0758),
        (85.0, 1.0, 0.1, 6.2641),
        (80.0, 1.0, 0.1, 6.3336),
        (75.0, 1.0, 0.1, 6.3685),
        (70.0, 1.0, 0.1, 6.3894),
        (65.0, 1.0, 0.1, 6.4034),
        (60.0, 1.0, 0.1, 6.4133),
        (55.0, 1.0, 0.1, 6.4208),
        (50.0, 1.0, 0.1, 6.4266),
        (95.0, 1.0, 0.2, 5.3614),
        (90.0, 1.0, 0.2, 6.9776),
        (85.0, 1.0, 0.2, 7.9662),
        (80.0, 1.0, 0.2, 8.5432),
        (75.0, 1.0, 0.2, 8.8822),
        (70.0, 1.0, 0.2, 9.0931),
        (65.0, 1.0, 0.2, 9.2343),
        (60.0, 1.0, 0.2, 9.3353),
        (55.0, 1.0, 0.2, 9.4110),
        (50.0, 1.0, 0.2, 9.4698),
        (95.0, 1.0, 0.3, 5.2300),
        (85.0, 1.0, 0.3, 8.7092),
        (80.0, 1.0, 0.3, 9.8118),
        (75.0, 1.0, 0.3, 10.5964),
        (70.0, 1.0, 0.3, 11.1476),
        (65.0, 1.0, 0.3, 11.5384),
        (60.0, 1.0, 0.3, 11.8228),
        (55.0, 1.0, 0.3, 12.0369),
        (50.0, 1.0, 0.3, 12.2036),
    ];
    for (lo, t, vol, expected) in cases {
        let days = if t < 0.75 { 180 } else { 360 };
        let p = process(100.0, 0.05, 0.1, vol);
        let value = price((DownOut, Call, 100.0, (lo, 95.0)), days, &p)
            .unwrap()
            .value;
        assert_near(value, expected, 1e-4);
    }
}

/// The definition of a soft barrier, checked over knock-ins and knock-outs,
/// calls and puts, dividends, the two singular costs of carry (0 and `-σ²`)
/// and a volatility of 1%, at which C++ gives NaN.
#[test]
fn test_soft_barrier_is_the_average_of_hard_barriers() {
    for (q, vol) in [
        (0.03, 0.25),
        (0.08, 0.25),
        (0.1425, 0.25),
        (0.03, 0.05),
        (0.03, 0.01),
    ] {
        let p = process(100.0, q, 0.08, vol);
        for terms in [
            (DownIn, Call, 100.0, (85.0, 95.0)),
            (DownOut, Call, 100.0, (85.0, 95.0)),
            (DownIn, Call, 95.0, (85.0, 95.0)),
            (UpIn, Put, 100.0, (105.0, 115.0)),
            (UpOut, Put, 100.0, (105.0, 115.0)),
        ] {
            let value = price(terms, 200, &p).unwrap().value;
            assert_near(value, average_hard_barrier(terms, 200, &p), 2e-5);
        }
    }
}

/// QuantLib 1.44's own values.
#[test]
fn test_soft_barrier_against_quantlib() {
    for (terms, expected, at_zero_carry) in [
        (
            (DownIn, Call, 100.0, (85.0, 95.0)),
            1.566_744_574_342_278,
            1.355_271_948_719_44,
        ),
        (
            (DownOut, Call, 100.0, (85.0, 95.0)),
            7.060_427_680_935_564,
            5.745_145_603_735_111,
        ),
        (
            (UpIn, Put, 100.0, (105.0, 115.0)),
            1.394_417_035_982_315,
            1.595_596_912_625_032,
        ),
        (
            (UpOut, Put, 100.0, (105.0, 115.0)),
            4.538_483_747_436_694,
            5.504_820_639_829_518,
        ),
    ] {
        let value = |q| {
            price(terms, 200, &process(100.0, q, 0.08, 0.25))
                .unwrap()
                .value
        };
        assert_near(value(0.03), expected, 1e-11);
        // next to the singularity rounding errors are magnified
        assert_near(value(0.08), at_zero_carry, 1e-7);
    }
}

#[test]
fn test_spot_beyond_the_whole_range() {
    let p = process(100.0, 0.03, 0.08, 0.25);
    for (knock_in, knock_out, range) in [
        (DownIn, DownOut, (100.0, 110.0)),
        (UpIn, UpOut, (90.0, 100.0)),
    ] {
        for option_type in [Call, Put] {
            let expected = vanilla(PlainVanillaPayoff::new(option_type, 100.0), 200, &p);
            let value = |barrier_type| {
                price((barrier_type, option_type, 100.0, range), 200, &p)
                    .unwrap()
                    .value
            };
            assert_near(value(knock_in), expected, 1e-12);
            assert_eq!(value(knock_out), 0.0);
        }
    }
}

/// A range without width is a hard barrier, for all types and strikes.
#[test]
fn test_range_without_width_is_a_hard_barrier() {
    let p = process(100.0, 0.03, 0.08, 0.25);
    for (barrier_type, barrier) in [
        (DownIn, 95.0),
        (DownOut, 95.0),
        (UpIn, 105.0),
        (UpOut, 105.0),
    ] {
        for option_type in [Call, Put] {
            let payoff = PlainVanillaPayoff::new(option_type, 102.0);
            let hard = BarrierOption::new(barrier_type, barrier, 0.0, payoff, european(200));
            let expected = AnalyticBarrierEngine::new(Arc::clone(&p))
                .calculate(&hard)
                .unwrap();
            let terms = (barrier_type, option_type, 102.0, (barrier, barrier));
            assert_near(price(terms, 200, &p).unwrap().value, expected.value, 1e-13);
        }
    }
}

#[test]
fn test_options_outside_the_formula_are_rejected() {
    let p = process(100.0, 0.03, 0.08, 0.25);
    for terms in [
        (UpIn, Call, 100.0, (105.0, 115.0)),
        (DownIn, Put, 100.0, (85.0, 95.0)),
        (DownIn, Call, 90.0, (85.0, 95.0)),
        (UpIn, Put, 110.0, (105.0, 115.0)),
        // the spot is inside the range
        (DownIn, Call, 120.0, (95.0, 105.0)),
        // not a range
        (DownIn, Call, 100.0, (95.0, 85.0)),
        (DownIn, Call, 100.0, (0.0, 95.0)),
    ] {
        assert!(price(terms, 200, &p).is_err());
    }
    let expired = price((DownIn, Call, 100.0, (85.0, 95.0)), -1, &p).unwrap();
    assert_eq!(expired.value, 0.0);
}

#[test]
fn test_implied_volatility_round_trip() {
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let option = SoftBarrierOption::new(DownOut, 85.0, 95.0, payoff, european(200)).unwrap();
    let value = AnalyticSoftBarrierEngine::new(process(100.0, 0.03, 0.08, 0.2))
        .calculate(&option)
        .unwrap()
        .value;
    let market = process(100.0, 0.03, 0.08, 0.35);
    let implied =
        soft_barrier_implied_volatility(&option, value, &market, 1e-8, 100, 1e-6, 4.0).unwrap();
    assert_near(implied, 0.2, 1e-6);

    let expired = SoftBarrierOption::new(DownOut, 85.0, 95.0, payoff, european(-1)).unwrap();
    assert!(
        soft_barrier_implied_volatility(&expired, value, &market, 1e-8, 100, 1e-6, 4.0).is_err()
    );
}
