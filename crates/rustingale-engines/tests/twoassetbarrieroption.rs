//! Port of QuantLib `test-suite/twoassetbarrieroption.cpp`.
//!
//! C++ prices on today's date; here on 8 December 2026. Values "of QuantLib
//! 1.44" were computed with the reference C++ build.

use std::sync::Arc;

use rustingale_core::{
    OptionType::{self, Call, Put},
    PlainVanillaPayoff, Real, SimpleQuote,
};
use rustingale_engines::{
    AnalyticBarrierEngine, AnalyticEuropeanEngine, AnalyticTwoAssetBarrierEngine,
};
use rustingale_instruments::{
    BarrierOption,
    BarrierType::{self, DownIn, DownOut, UpIn, UpOut},
    PricingEngine, TwoAssetBarrierOption, VanillaOption,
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

fn option(
    barrier_type: BarrierType,
    option_type: OptionType,
    barrier: Real,
    strike: Real,
    days: i32,
) -> TwoAssetBarrierOption {
    let payoff = PlainVanillaPayoff::new(option_type, strike);
    TwoAssetBarrierOption::new(barrier_type, barrier, payoff, european(days)).unwrap()
}

/// Values from Haug, "Option pricing formulas", 1998.
#[test]
fn test_haug_values() {
    for (barrier_type, option_type, barrier, strike, correlation, expected) in [
        (DownOut, Call, 95.0, 90.0, 0.5, 6.6592),
        (UpOut, Call, 105.0, 90.0, -0.5, 4.6670),
        (DownOut, Put, 95.0, 90.0, -0.5, 0.6184),
        (UpOut, Put, 105.0, 100.0, 0.0, 0.8246),
    ] {
        let p = process(100.0, 0.0, 0.08, 0.2);
        let engine = AnalyticTwoAssetBarrierEngine::new(Arc::clone(&p), p, correlation);
        let calculated = engine
            .calculate(&option(barrier_type, option_type, barrier, strike, 180))
            .unwrap()
            .value;
        assert_near(calculated, expected, 4.0e-3);
    }
}

/// QuantLib 1.44's values without and with dividends (on the knock-outs
/// only: C++ leaves them out of its knock-ins' vanilla option), and
/// knock-ins and knock-outs that add up to the vanilla option.
#[test]
fn test_knock_outs_against_quantlib_and_in_out_parity() {
    #[rustfmt::skip]
    let cases = [
        (Call, DownIn, DownOut, 95.0, 6.085_065_719_221_717, 3.332_303_040_345_082, 2.890_564_665_701_515),
        (Call, UpIn, UpOut, 105.0, 8.489_218_333_366_942, 0.928_150_426_199_855_4, 0.842_957_571_066_278_9),
        (Put, DownIn, DownOut, 95.0, 2.756_090_453_982_041, 0.401_094_737_681_627_4, 0.459_986_332_877_047_5),
        (Put, UpIn, UpOut, 105.0, 2.206_528_211_520_559, 0.950_656_980_143_109_3, 1.127_664_883_069_553),
    ];
    for (option_type, knock_in, knock_out, barrier, in_value, out_value, out_with_dividends) in
        cases
    {
        for q in [0.0, 0.03] {
            let p1 = process(100.0, q, 0.08, 0.2);
            let p2 = process(100.0, q / 2.0, 0.08, 0.25);
            let engine = AnalyticTwoAssetBarrierEngine::new(Arc::clone(&p1), p2, 0.4);
            let value = |barrier_type| {
                engine
                    .calculate(&option(barrier_type, option_type, barrier, 98.0, 200))
                    .unwrap()
                    .value
            };
            if q == 0.0 {
                assert_near(value(knock_in), in_value, 1e-12);
                assert_near(value(knock_out), out_value, 1e-12);
            } else {
                assert_near(value(knock_out), out_with_dividends, 1e-12);
            }
            let expected = vanilla(PlainVanillaPayoff::new(option_type, 98.0), 200, &p1);
            assert_near(value(knock_in) + value(knock_out), expected, 1e-12);
        }
    }
}

/// Two assets that always move together: the single-asset barrier option.
#[test]
fn test_perfectly_correlated_assets_give_a_barrier_option() {
    let p = process(100.0, 0.03, 0.08, 0.2);
    let near_one = 1.0 - 1e-12;
    for (barrier_type, option_type, barrier) in [(DownOut, Call, 95.0), (UpOut, Put, 105.0)] {
        let engine = AnalyticTwoAssetBarrierEngine::new(Arc::clone(&p), Arc::clone(&p), near_one);
        let calculated = engine
            .calculate(&option(barrier_type, option_type, barrier, 100.0, 200))
            .unwrap()
            .value;
        let payoff = PlainVanillaPayoff::new(option_type, 100.0);
        let single = BarrierOption::new(barrier_type, barrier, 0.0, payoff, european(200));
        let expected = AnalyticBarrierEngine::new(Arc::clone(&p))
            .calculate(&single)
            .unwrap()
            .value;
        assert_near(calculated, expected, 1e-3);
    }
}

#[test]
fn test_touched_barriers_and_expired_options() {
    let p = process(100.0, 0.0, 0.08, 0.2);
    let engine = AnalyticTwoAssetBarrierEngine::new(Arc::clone(&p), p, 0.5);
    assert!(
        engine
            .calculate(&option(DownOut, Call, 101.0, 90.0, 180))
            .is_err()
    );
    assert!(
        engine
            .calculate(&option(UpOut, Call, 99.0, 90.0, 180))
            .is_err()
    );
    let expired = engine
        .calculate(&option(DownOut, Call, 95.0, 90.0, -1))
        .unwrap();
    assert_eq!(expired.value, 0.0);
}
