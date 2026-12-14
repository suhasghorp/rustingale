//! Port of QuantLib `test-suite/partialtimebarrieroption.cpp`.
//!
//! C++ prices on today's date; here on 8 December 2026. Values "of QuantLib
//! 1.44" were computed with the reference C++ build.

use std::sync::Arc;

use rustingale_core::{
    OptionType::{Call, Put},
    PlainVanillaPayoff, Real, Result, SimpleQuote,
};
use rustingale_engines::{AnalyticEuropeanEngine, AnalyticPartialTimeBarrierOptionEngine};
use rustingale_instruments::{
    BarrierType::{self, DownIn, DownOut, UpIn, UpOut},
    OptionResults,
    PartialBarrierRange::{self, EndB1, EndB2, Start},
    PartialTimeBarrierOption, PricingEngine, VanillaOption,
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

fn price(
    (barrier_type, range, barrier): (BarrierType, PartialBarrierRange, Real),
    payoff: PlainVanillaPayoff,
    (cover_days, days): (i32, i32),
    p: &Arc<GeneralizedBlackScholesProcess>,
) -> Result<OptionResults> {
    let option = PartialTimeBarrierOption::new(
        barrier_type,
        range,
        barrier,
        0.0,
        today() + cover_days,
        payoff,
        european(days),
    )?;
    AnalyticPartialTimeBarrierOptionEngine::new(Arc::clone(p)).calculate(&option)
}

/// Haug's down-and-out B1 calls: `(spot, strike, cover days, value)`.
#[test]
fn test_analytic_engine() {
    let cases = [
        (95.0, 90.0, 1, 0.0393),
        (95.0, 110.0, 1, 0.0000),
        (105.0, 90.0, 1, 9.8751),
        (105.0, 110.0, 1, 6.2303),
        (95.0, 90.0, 90, 6.2747),
        (95.0, 110.0, 90, 3.7352),
        (105.0, 90.0, 90, 15.6324),
        (105.0, 110.0, 90, 9.6812),
        (95.0, 90.0, 180, 10.3345),
        (95.0, 110.0, 180, 5.8712),
        (105.0, 90.0, 180, 19.2896),
        (105.0, 110.0, 180, 11.6055),
        (95.0, 90.0, 270, 13.4342),
        (95.0, 110.0, 270, 7.1270),
        (105.0, 90.0, 270, 22.0753),
        (105.0, 110.0, 270, 12.7342),
        (95.0, 90.0, 359, 16.8576),
        (95.0, 110.0, 359, 7.5763),
        (105.0, 90.0, 359, 25.1488),
        (105.0, 110.0, 359, 13.1376),
    ];
    for (spot, strike, days, expected) in cases {
        let p = process(spot, 0.0, 0.1, 0.25);
        let payoff = PlainVanillaPayoff::new(Call, strike);
        let value = price((DownOut, EndB1, 100.0), payoff, (days, 360), &p)
            .unwrap()
            .value;
        assert_near(value, expected, 1e-4);
    }
}

/// Up-and-out B1 puts: `(spot, strike, cover days, value)`.
#[test]
fn test_analytic_engine_put_option() {
    let cases = [
        (95.0, 90.0, 1, 1.5551),
        (95.0, 95.0, 1, 2.0589),
        (90.0, 95.0, 1, 4.4512),
        (99.0, 90.0, 1, 0.3404),
        (95.0, 90.0, 90, 2.4181),
        (95.0, 95.0, 90, 3.2257),
        (90.0, 95.0, 90, 5.0624),
        (99.0, 90.0, 90, 1.5992),
        (95.0, 90.0, 180, 3.0021),
        (95.0, 95.0, 180, 4.0617),
        (90.0, 95.0, 180, 5.7960),
        (99.0, 90.0, 180, 2.1903),
        (95.0, 90.0, 270, 3.4194),
        (95.0, 95.0, 270, 4.7362),
        (90.0, 95.0, 270, 6.4370),
        (99.0, 90.0, 270, 2.6025),
        (95.0, 90.0, 359, 3.5965),
        (95.0, 95.0, 359, 5.1865),
        (90.0, 95.0, 359, 6.8782),
        (99.0, 90.0, 359, 2.7759),
    ];
    for (spot, strike, days, expected) in cases {
        let p = process(spot, 0.0, 0.1, 0.25);
        let payoff = PlainVanillaPayoff::new(Put, strike);
        let value = price((UpOut, EndB1, 100.0), payoff, (days, 360), &p)
            .unwrap()
            .value;
        assert_near(value, expected, 1e-4);
    }
}

#[test]
fn test_put_call_symmetry() {
    let call_process = process(100.0, 0.0, 0.01, 0.25);
    let put_process = process(100.0, 0.01, 0.0, 0.25);
    for (call_strike, call_barrier, call_type, put_strike, put_barrier, put_type) in [
        (105.2631, 95.2380, DownOut, 95.0, 105.0, UpOut),
        (110.0, 120.0, UpOut, 90.9090, 83.3333, DownOut),
    ] {
        for days in [1, 90, 180, 270, 359] {
            let put = price(
                (put_type, EndB1, put_barrier),
                PlainVanillaPayoff::new(Put, put_strike),
                (days, 360),
                &put_process,
            );
            let call = price(
                (call_type, EndB1, call_barrier),
                PlainVanillaPayoff::new(Call, call_strike),
                (days, 360),
                &call_process,
            );
            let expected = put_strike / 100.0 * call.unwrap().value;
            assert_near(put.unwrap().value, expected, 1e-4);
        }
    }
}

/// QuantLib 1.44's own values for every knock-out it prices: spot 100,
/// yields 2% and 7%, volatility 25%, cover event at 120 days of 300, strikes
/// 90, 97 and 110, down barriers at 95 and up barriers at 105.
#[test]
fn test_knock_outs_against_quantlib() {
    #[rustfmt::skip]
    let cases = [
        (Call, DownOut, Start, [Some(7.870_964_557_573_924), Some(6.242_800_493_754_913), Some(3.746_319_322_880_666)]),
        (Call, DownOut, EndB1, [Some(11.868_693_584_081_58), Some(9.630_506_297_707_488), Some(5.816_063_558_313_463)]),
        (Call, DownOut, EndB2, [Some(11.861_302_934_227_55), None, None]),
        (Call, UpOut, Start, [Some(1.742_556_806_965_373), Some(1.080_364_631_713_361), Some(0.389_418_432_787_588_9)]),
        (Call, UpOut, EndB1, [Some(7.339_503_519_332_606), Some(6.034_591_918_765_463), Some(4.083_624_431_599_265)]),
        (Call, UpOut, EndB2, [Some(0.328_815_207_573_335), Some(0.050_462_743_012_694_49), None]),
        (Put, DownOut, Start, [Some(0.222_433_048_907_373_7), Some(0.501_838_936_165_014_7), Some(1.547_987_674_433_052)]),
        (Put, DownOut, EndB1, [Some(1.845_254_477_129_002), Some(2.672_662_531_305_998), Some(4.551_468_281_506_891)]),
        (Put, DownOut, EndB2, [None, Some(0.000_895_235_220_156_820_3), Some(0.331_023_114_772_293_1)]),
        (Put, UpOut, Start, [Some(1.698_913_850_332_197), Some(2.713_826_919_426_36), Some(5.137_504_745_714_942)]),
        (Put, UpOut, EndB1, [Some(2.755_789_728_172_465), Some(4.396_533_969_471_563), Some(7.916_070_188_628_412)]),
        (Put, UpOut, EndB2, [None, None, Some(7.910_107_965_912_699)]),
    ];
    let p = process(100.0, 0.02, 0.07, 0.25);
    for (option_type, barrier_type, range, values) in cases {
        let barrier = if barrier_type.is_down() { 95.0 } else { 105.0 };
        for (strike, expected) in [90.0, 97.0, 110.0].into_iter().zip(values) {
            let payoff = PlainVanillaPayoff::new(option_type, strike);
            let result = price((barrier_type, range, barrier), payoff, (120, 300), &p);
            match expected {
                Some(expected) => assert_near(result.unwrap().value, expected, 1e-12),
                None => assert!(result.is_err()),
            }
        }
    }
}

/// Knock-ins add up to the vanilla option with the knock-outs; C++'s puts
/// do not. The call's values are also QuantLib 1.44's.
#[test]
fn test_knock_in_knock_out_parity() {
    let p = process(100.0, 0.02, 0.07, 0.25);
    for (knock_in, knock_out, barrier) in [(DownIn, DownOut, 95.0), (UpIn, UpOut, 105.0)] {
        for option_type in [Call, Put] {
            for strike in [90.0, 97.0, 110.0] {
                let payoff = PlainVanillaPayoff::new(option_type, strike);
                let value = |barrier_type| {
                    price((barrier_type, Start, barrier), payoff, (120, 300), &p)
                        .unwrap()
                        .value
                };
                let sum = value(knock_in) + value(knock_out);
                assert_near(sum, vanilla(payoff, 300, &p), 1e-12);
            }
        }
    }
    let payoff = PlainVanillaPayoff::new(Call, 97.0);
    let down_in = price((DownIn, Start, 95.0), payoff, (120, 300), &p).unwrap();
    assert_near(down_in.value, 6.227_877_082_501_825, 1e-12);
}

#[test]
fn test_options_without_a_formula_are_rejected() {
    let p = process(100.0, 0.02, 0.07, 0.25);
    let payoff = PlainVanillaPayoff::new(Call, 97.0);
    let fails = |terms, days| price(terms, payoff, days, &p).is_err();
    assert!(fails((DownIn, EndB1, 95.0), (120, 300)));
    assert!(fails((UpIn, EndB2, 105.0), (120, 300)));
    // the barrier is already touched
    assert!(fails((DownOut, Start, 101.0), (120, 300)));
    // the cover event is not in the future, or not before the expiry
    assert!(fails((DownOut, EndB1, 95.0), (0, 300)));
    assert!(fails((DownOut, EndB1, 95.0), (300, 300)));
    let with_rebate = PartialTimeBarrierOption::new(
        DownOut,
        Start,
        95.0,
        1.0,
        today() + 120,
        payoff,
        european(300),
    )
    .unwrap();
    let engine = AnalyticPartialTimeBarrierOptionEngine::new(Arc::clone(&p));
    assert!(engine.calculate(&with_rebate).is_err());
    let expired = price((DownOut, Start, 95.0), payoff, (-10, -1), &p).unwrap();
    assert_eq!(expired.value, 0.0);
}
