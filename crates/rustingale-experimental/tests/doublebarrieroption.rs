//! Port of the cases QuantLib `test-suite/doublebarrieroption.cpp`,
//! `test-suite/doublebinaryoption.cpp` and `test-suite/quantooption.cpp` run
//! on the engines of `ql/experimental/barrieroption`; the others are in
//! `rustingale-engines`.
//!
//! Values labelled "QuantLib 1.44" were printed by a reference program built
//! on it.

use std::sync::Arc;

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Quote, Real, SimpleQuote,
};
use rustingale_engines::vanilla::BinomialTreeType;
use rustingale_engines::{
    AnalyticDoubleBarrierBinaryEngine, AnalyticDoubleBarrierEngine, AnalyticEuropeanEngine,
    BarrierDiscretization, McAccuracy, McTimeSteps, QuantoEngine,
};
use rustingale_experimental::{
    BinomialDoubleBarrierEngine, McDoubleBarrierEngine, SuoWangDoubleBarrierEngine,
    VannaVolgaBarrierEngine, VannaVolgaDoubleBarrierEngine, VannaVolgaMarket,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, DoubleBarrierOption, DoubleBarrierType, OptionResults,
    PricingEngine, VanillaOption,
};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula;
use rustingale_termstructures::volatility::{AtmType, BlackConstantVol, DeltaType};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use DoubleBarrierType::{Kiko, KnockIn, KnockOut, Koki};
use OptionType::{Call, Put};

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn flat_rate(date: Date, r: Real, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(date, r, dc).unwrap())
}

fn flat_vol(date: Date, v: Real, dc: DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        date,
        Calendar::new(NullCalendar::new()),
        v,
        dc,
    ))
}

fn process_on(
    date: Date,
    dc: &DayCounter,
    [s, q, r, v]: [Real; 4],
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            flat_rate(date, q, dc.clone()),
            flat_rate(date, r, dc.clone()),
            flat_vol(date, v, dc.clone()),
        )
        .unwrap(),
    )
}

/// Flat market on [`today`], Actual/360: spot, dividend yield, rate and
/// volatility.
fn process(market: [Real; 4]) -> Arc<GeneralizedBlackScholesProcess> {
    process_on(today(), &Actual360::new().into(), market)
}

fn european(days: i32) -> Exercise {
    Exercise::european(today() + days)
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}"
    );
}

/// Barrier type, barriers, time to expiry, volatility, Haug's value. All are
/// calls struck at the spot of 100 with a rate of 10% and no dividends.
type Haug = (DoubleBarrierType, Real, Real, Real, Real, Real);

/// Haug, *Option Pricing Formulas*, 2nd ed., p. 156.
#[rustfmt::skip]
const HAUG: [Haug; 11] = [
    (KnockOut, 50.0, 150.0, 0.25, 0.15,  4.3515),
    (KnockIn,  80.0, 120.0, 0.25, 0.35,  6.7007),
    (KnockIn,  80.0, 120.0, 0.50, 0.15,  3.4340),
    (KnockIn,  80.0, 120.0, 0.50, 0.25,  8.0724),
    (KnockIn,  80.0, 120.0, 0.50, 0.35, 11.6774),
    (KnockIn,  90.0, 110.0, 0.25, 0.15,  3.1460),
    (KnockIn,  90.0, 110.0, 0.25, 0.25,  5.9447),
    (KnockIn,  90.0, 110.0, 0.25, 0.35,  8.1432),
    (KnockIn,  90.0, 110.0, 0.50, 0.15,  6.4608),
    (KnockIn,  90.0, 110.0, 0.50, 0.25,  9.5382),
    (KnockIn,  90.0, 110.0, 0.50, 0.35, 12.2398),
];

/// `testEuropeanHaugValues`, the Suo-Wang and the two binomial checks.
#[test]
fn test_european_haug_values() {
    for (barrier_type, lo, hi, t, v, expected) in HAUG {
        let process = process([100.0, 0.0, 0.1, v]);
        let option = DoubleBarrierOption::new(
            barrier_type,
            lo,
            hi,
            0.0,
            PlainVanillaPayoff::new(Call, 100.0),
            european((t * 360.0).round() as i32),
        );
        let case = format!("{barrier_type} [{lo}, {hi}], t {t}, vol {v}");

        let suo_wang = SuoWangDoubleBarrierEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .value;
        assert_close(&format!("Suo-Wang {case}"), suo_wang, expected, 1e-4);
        // not in QuantLib's suite: the same series as Ikeda and Kunitomo's
        let ikeda_kunitomo = AnalyticDoubleBarrierEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .value;
        assert_close(&case, suo_wang, ikeda_kunitomo, 1e-11);

        let tree = BinomialDoubleBarrierEngine::new(
            Arc::clone(&process),
            BinomialTreeType::CoxRossRubinstein,
            300,
        )
        .unwrap();
        let plain = tree.calculate(&option).unwrap().value;
        assert_close(&format!("binomial {case}"), plain, expected, 0.28);
        let derman_kani = tree
            .with_discretization(BarrierDiscretization::DermanKani)
            .calculate(&option)
            .unwrap()
            .value;
        assert_close(&format!("Derman-Kani {case}"), derman_kani, expected, 0.033);
    }
}

/// QuantLib 1.44's Suo-Wang values (not in QuantLib's suite): puts,
/// dividends, and what it makes of rebates, which don't move the value.
#[test]
fn suo_wang_against_cpp() {
    let cases = [
        (
            KnockOut,
            80.0,
            120.0,
            0.0,
            Call,
            100.0,
            90,
            [100.0, 0.0, 0.1, 0.25],
            2.638_712_882_539_676_8,
        ),
        (
            KnockOut,
            90.0,
            115.0,
            2.0,
            Put,
            105.0,
            180,
            [100.0, 0.03, 0.05, 0.15],
            2.029_548_219_971_109_5,
        ),
        (
            KnockIn,
            90.0,
            115.0,
            2.0,
            Put,
            105.0,
            180,
            [100.0, 0.03, 0.05, 0.15],
            4.448_201_704_181_800_1,
        ),
        (
            KnockIn,
            80.0,
            120.0,
            5.0,
            Call,
            95.0,
            360,
            [104.0, 0.07, 0.01, 0.3],
            12.528_543_236_265_831,
        ),
    ];
    for (barrier_type, lo, hi, rebate, option_type, strike, days, market, expected) in cases {
        let option = |barrier_type| {
            DoubleBarrierOption::new(
                barrier_type,
                lo,
                hi,
                rebate,
                PlainVanillaPayoff::new(option_type, strike),
                european(days),
            )
        };
        let process = process(market);
        let engine = SuoWangDoubleBarrierEngine::new(Arc::clone(&process));
        let results = engine.calculate(&option(barrier_type)).unwrap();
        assert_close("value", results.value, expected, 1e-12);

        let additional = &results.additional_results;
        assert_close(
            "in and out",
            additional["barrierIn"] + additional["barrierOut"],
            additional["vanilla"],
            1e-14,
        );
        // the rebate against a binary knock-in, where C++ gives -9.57 and 877
        let binary = DoubleBarrierOption::new(
            KnockIn,
            lo,
            hi,
            0.0,
            CashOrNothingPayoff::new(Call, 0.0, rebate.max(1.0)),
            european(days),
        );
        let binary = AnalyticDoubleBarrierBinaryEngine::new(process)
            .calculate(&binary)
            .unwrap()
            .value;
        assert_close(
            "rebate",
            additional["rebateIn"],
            if rebate == 0.0 { 0.0 } else { binary },
            1e-6,
        );
    }
}

/// Strikes beyond the barriers, where C++ gives -0.339 and -0.375 (not in
/// QuantLib's suite).
#[test]
fn suo_wang_strikes_outside_the_barriers() {
    let process = process([100.0, 0.0, 0.1, 0.25]);
    let engine = SuoWangDoubleBarrierEngine::new(Arc::clone(&process));
    let value = |barrier_type, option_type, strike| {
        let option = DoubleBarrierOption::new(
            barrier_type,
            80.0,
            120.0,
            0.0,
            PlainVanillaPayoff::new(option_type, strike),
            european(90),
        );
        engine.calculate(&option).unwrap().value
    };
    assert_close("call over", value(KnockOut, Call, 130.0), 0.0, 0.0);
    assert_close("put under", value(KnockOut, Put, 70.0), 0.0, 0.0);
    let vanilla = AnalyticEuropeanEngine::new(Arc::clone(&process))
        .calculate(&VanillaOption::new(
            PlainVanillaPayoff::new(Call, 130.0),
            european(90),
        ))
        .unwrap()
        .value;
    assert_close("knock-in", value(KnockIn, Call, 130.0), vanilla, 1e-15);

    // a strike under both barriers is always in the money: linear in it
    let calls = [60.0, 70.0, 80.0].map(|k| value(KnockOut, Call, k));
    assert_close("linear", calls[0] - calls[1], calls[1] - calls[2], 1e-12);
    // and call-put parity holds against that line
    let puts = [60.0, 70.0, 80.0, 100.0].map(|k| value(KnockOut, Put, k));
    let slope = (calls[0] - calls[1]) / 10.0;
    assert_close("put at the barrier", puts[2], 0.0, 1e-12);
    assert_close(
        "parity",
        value(KnockOut, Call, 100.0) - puts[3],
        calls[2] - 20.0 * slope,
        1e-12,
    );
}

/// QuantLib 1.44's value, delta, gamma and theta for puts struck at 102 with
/// barriers 85 and 120, a rebate of 3 and 101 steps, for European, American
/// and Bermudan exercise (not in QuantLib's suite).
#[test]
fn binomial_against_cpp() {
    use BarrierDiscretization::{DermanKani, Plain};
    use BinomialTreeType::{CoxRossRubinstein, LeisenReimer};
    let american = || Exercise::american(today(), today() + 180, false).unwrap();
    let bermudan =
        || Exercise::bermudan(vec![today() + 60, today() + 120, today() + 180], false).unwrap();
    #[rustfmt::skip]
    let cases = [
        (CoxRossRubinstein, Plain, KnockIn, european(180), [6.881_409_016_553_829_1, -0.462_409_041_938_436_18, 0.025_074_391_593_849_107, -6.104_945_636_127_601_1]),
        (CoxRossRubinstein, Plain, KnockIn, american(), [7.038_990_713_146_678_7, -0.479_230_133_425_048_89, 0.026_736_188_288_808_468, -6.565_959_512_415_980_2]),
        (CoxRossRubinstein, Plain, KnockIn, bermudan(), [6.980_953_660_305_655, -0.475_477_281_761_774_4, 0.026_613_415_308_382_47, -6.541_752_121_509_602_2]),
        (CoxRossRubinstein, Plain, KnockOut, european(180), [3.285_930_001_776_804_5, -0.009_022_842_050_701_973_5, -0.002_347_325_314_313_572_1, 0.925_030_326_143_638_34]),
        (CoxRossRubinstein, Plain, KnockOut, american(), [8.044_400_968_918_834_5, -0.421_005_517_321_004_5, 0.023_793_700_500_011_38, -5.770_757_138_574_846_4]),
        (CoxRossRubinstein, Plain, KnockOut, bermudan(), [5.568_082_548_099_369, -0.135_570_772_825_195_06, -0.014_364_085_857_517_667, 5.174_532_921_978_623_4]),
        (CoxRossRubinstein, Plain, Kiko, european(180), [7.577_998_540_979_295_2, -0.404_727_410_090_788_05, 0.026_580_122_322_205_527, -6.713_778_933_774_285_9]),
        (CoxRossRubinstein, Plain, Kiko, american(), [7.734_291_029_025_168_7, -0.421_763_130_053_285_64, 0.028_211_191_732_779_57, -7.164_609_948_552_538_3]),
        (CoxRossRubinstein, Plain, Kiko, bermudan(), [7.677_472_676_766_202_9, -0.417_814_192_106_964_97, 0.028_114_703_880_885_685, -7.149_144_982_536_397_7]),
        (CoxRossRubinstein, Plain, Koki, european(180), [2.249_400_362_798_865_7, -0.057_931_855_372_543_48, -0.001_225_942_233_114_735, 0.669_476_624_614_968_15]),
        (CoxRossRubinstein, Plain, Koki, american(), [2.250_689_571_345_839_5, -0.057_717_226_896_659_729, -0.001_195_214_948_729_003_3, 0.659_293_763_104_662_03]),
        (CoxRossRubinstein, Plain, Koki, bermudan(), [2.249_470_870_763_786_9, -0.057_913_313_179_705_085, -0.001_221_500_077_261_450_2, 0.668_036_187_995_078_91]),
        (CoxRossRubinstein, DermanKani, KnockIn, european(180), [6.995_289_240_670_403_3, -0.465_448_772_225_332_26, 0.024_242_047_143_769_058, -5.829_993_173_362_725_9]),
        (CoxRossRubinstein, DermanKani, KnockIn, american(), [7.158_958_598_019_499_9, -0.482_359_301_715_761_69, 0.025_870_320_442_093_701, -6.279_957_018_644_477_5]),
        (CoxRossRubinstein, DermanKani, KnockIn, bermudan(), [7.098_507_939_838_581_7, -0.478_635_839_570_425_44, 0.025_756_917_332_736_322, -6.258_710_556_337_310_2]),
        (CoxRossRubinstein, DermanKani, KnockOut, european(180), [3.175_792_063_997_586_7, -0.006_038_951_591_910_247_2, -0.001_487_469_183_965_920_3, 0.641_834_237_718_671_65]),
        (CoxRossRubinstein, DermanKani, KnockOut, american(), [7.845_205_437_880_510_5, -0.394_968_632_650_302_8, 0.020_206_171_958_592_648, -4.737_620_402_932_553_7]),
        (CoxRossRubinstein, DermanKani, KnockOut, bermudan(), [5.191_695_399_723_289_3, -0.101_430_406_026_533_17, -0.015_581_129_643_044_764, 5.433_635_241_571_836_1]),
        (LeisenReimer, Plain, KnockOut, european(180), [3.234_034_589_562_926_3, -0.006_935_918_933_405_097_3, -0.002_036_887_022_450_819_2, 0.789_103_290_130_878_32]),
    ];
    for (tree, discretization, barrier_type, exercise, expected) in cases {
        let case = format!("{tree:?} {discretization:?} {barrier_type} {exercise:?}");
        let option = DoubleBarrierOption::new(
            barrier_type,
            85.0,
            120.0,
            3.0,
            PlainVanillaPayoff::new(Put, 102.0),
            exercise,
        );
        let OptionResults {
            value,
            delta,
            gamma,
            theta,
            ..
        } = BinomialDoubleBarrierEngine::new(process([100.0, 0.02, 0.05, 0.25]), tree, 101)
            .unwrap()
            .with_discretization(discretization)
            .calculate(&option)
            .unwrap();
        let calculated = [value, delta.unwrap(), gamma.unwrap(), theta.unwrap()];
        for (c, e) in calculated.into_iter().zip(expected) {
            assert_close(&case, c, e, 1e-9);
        }
    }
}

/// `doublebinaryoption.cpp` `testHaugValues`, the binomial check: options
/// paying 10 in cash with a spot of 100, a dividend yield of 2%, a rate of 5%
/// and three months to expiry.
#[test]
fn test_double_binary_haug_values() {
    const VOLATILITIES: [Real; 4] = [0.1, 0.2, 0.3, 0.5];
    // Haug, "Option Pricing Formulas", 2nd ed., p. 181, and his VBA code
    #[rustfmt::skip]
    let values = [
        (KnockOut, 80.0, 120.0, [9.8716, 8.9307, 6.3272, 1.9094]),
        (KnockOut, 85.0, 115.0, [9.7961, 7.2300, 3.7100, 0.4271]),
        (KnockOut, 90.0, 110.0, [8.9054, 3.6752, 0.7960, 0.0059]),
        (KnockOut, 95.0, 105.0, [3.6323, 0.0911, 0.0002, 0.0000]),
        (Kiko, 80.0, 120.0, [0.0000, 0.2402, 1.4076, 3.8160]),
        (Kiko, 85.0, 115.0, [0.0075, 0.9910, 2.8098, 4.6612]),
        (Kiko, 90.0, 110.0, [0.2656, 2.7954, 4.4024, 4.9266]),
        (Kiko, 95.0, 105.0, [2.6285, 4.7523, 4.9096, 4.9675]),
        (KnockIn, 80.0, 120.0, [0.0042, 0.9450, 3.5486, 7.9663]),
        (KnockIn, 85.0, 115.0, [0.0797, 2.6458, 6.1658, 9.4486]),
        (KnockIn, 90.0, 110.0, [0.9704, 6.2006, 9.0798, 9.8699]),
        (KnockIn, 95.0, 105.0, [6.2434, 9.7847, 9.8756, 9.8758]),
        (Koki, 80.0, 120.0, [0.0041, 0.7080, 2.1581, 4.2061]),
        (Koki, 85.0, 115.0, [0.0723, 1.6663, 3.3930, 4.8679]),
        (Koki, 90.0, 110.0, [0.7080, 3.4424, 4.7496, 5.0475]),
        (Koki, 95.0, 105.0, [3.6524, 5.1256, 5.0763, 5.0275]),
    ];
    let price = |barrier_type, lo, hi, spot, v| {
        let exercise = match barrier_type {
            Kiko | Koki => Exercise::american(today(), today() + 90, false).unwrap(),
            KnockIn | KnockOut => european(90),
        };
        let option = DoubleBarrierOption::new(
            barrier_type,
            lo,
            hi,
            0.0,
            CashOrNothingPayoff::new(Call, 0.0, 10.0),
            exercise,
        );
        BinomialDoubleBarrierEngine::new(
            process([spot, 0.02, 0.05, v]),
            BinomialTreeType::CoxRossRubinstein,
            500,
        )
        .unwrap()
        .calculate(&option)
        .map(|r| r.value)
    };
    for (barrier_type, lo, hi, expected) in values {
        for (v, expected) in VOLATILITIES.into_iter().zip(expected) {
            let calculated = price(barrier_type, lo, hi, 100.0, v).unwrap();
            let case = format!("{barrier_type} [{lo}, {hi}], vol {v}");
            assert_close(&case, calculated, expected, 0.22);
        }
    }
    // degenerate cases, starting beyond a barrier
    for (barrier_type, low, high) in [
        (KnockOut, 0.0, 0.0),
        (KnockIn, 10.0, 10.0),
        (Kiko, 10.0, 0.0),
        (Koki, 0.0, 10.0),
    ] {
        for (spot, expected) in [(80.0, low), (110.0, high)] {
            let calculated = price(barrier_type, 95.0, 105.0, spot, 0.1).unwrap();
            let case = format!("{barrier_type}, spot {spot}");
            assert_close(&case, calculated, expected, 0.22);
        }
    }
}

/// `quantooption.cpp` `testDoubleBarrierValues`.
#[test]
#[expect(clippy::approx_constant, reason = "0.5236 is a price")]
fn test_quanto_double_barrier_values() {
    let dc = || DayCounter::from(Actual360::new());
    // barrier type, barriers, option type, strike, time, volatility, value;
    // spot 100, rate 10%, foreign rate 5%, exchange rate volatility 20%,
    // correlation 30%
    let values = [
        (KnockOut, 50.0, 150.0, Call, 100.0, 0.25, 0.15, 3.4623),
        (KnockOut, 90.0, 110.0, Call, 100.0, 0.50, 0.15, 0.5236),
        (KnockOut, 90.0, 110.0, Put, 100.0, 0.25, 0.15, 1.1320),
        (KnockIn, 80.0, 120.0, Call, 102.0, 0.25, 0.25, 2.6313),
        (KnockIn, 80.0, 120.0, Call, 102.0, 0.50, 0.15, 1.9305),
    ];
    for (barrier_type, lo, hi, option_type, strike, t, v, expected) in values {
        let option = DoubleBarrierOption::new(
            barrier_type,
            lo,
            hi,
            0.0,
            PlainVanillaPayoff::new(option_type, strike),
            european((t * 360.0_f64).round() as i32),
        );
        let process = process([100.0, 0.0, 0.1, v]);
        let calculated = QuantoEngine::new(
            process,
            flat_rate(today(), 0.05, dc()),
            flat_vol(today(), 0.2, dc()),
            SimpleQuote::new(0.3).into_arc(),
            |p| Ok(AnalyticDoubleBarrierEngine::new(p)),
        )
        .calculate(&option)
        .unwrap()
        .results
        .value;
        let case = format!("{barrier_type} {option_type:?} [{lo}, {hi}], t {t}");
        assert_close(&case, calculated, expected, 1e-4);
    }
}

/// `testMonteCarloDoubleBarrierWithAnalytical`.
#[test]
fn test_monte_carlo_double_barrier_with_analytical() {
    let settlement = Date::new(17, Month::May, 1998).unwrap();
    let maturity = Date::new(17, Month::May, 1999).unwrap();
    let underlying = 36.0;
    let process = process_on(
        settlement,
        &Actual365Fixed::new().into(),
        [underlying, 0.0, 0.06, 0.2],
    );
    let option = |barrier_type| {
        DoubleBarrierOption::new(
            barrier_type,
            underlying * 0.9,
            underlying * 1.1,
            0.0,
            PlainVanillaPayoff::new(Put, 40.0),
            Exercise::european(maturity),
        )
    };
    let both = |barrier_type, tolerance, seed| {
        let option = option(barrier_type);
        let analytic = AnalyticDoubleBarrierEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .value;
        let simulated = McDoubleBarrierEngine::<PseudoRandom>::new(
            Arc::clone(&process),
            McTimeSteps::Total(5000),
            McAccuracy::Tolerance {
                tolerance,
                max_samples: None,
            },
        )
        .unwrap()
        .with_antithetic_variate(true)
        .with_seed(seed)
        .calculate(&option)
        .unwrap()
        .value;
        (analytic, simulated)
    };
    let (analytic, simulated) = both(KnockIn, 0.5, 1);
    assert_close("knock-in", simulated / analytic, 1.0, 0.01);
    let (analytic, simulated) = both(KnockOut, 0.01, 10);
    assert_close("knock-out", simulated, analytic, 0.01);
}

/// QuantLib 1.44's values and errors with 2000 samples from seed 42, 40 steps
/// a year and a rebate of 3 (not in QuantLib's suite).
#[test]
fn monte_carlo_against_cpp() {
    let cases = [
        (
            KnockIn,
            false,
            6.846_397_976_275_536_5,
            0.195_231_401_830_746_64,
        ),
        (
            KnockIn,
            true,
            6.817_847_419_047_491_4,
            0.100_286_621_201_344_81,
        ),
        (
            KnockOut,
            false,
            3.263_363_560_573_283_4,
            0.070_607_582_533_040_503,
        ),
        (
            KnockOut,
            true,
            3.365_949_992_978_041_2,
            0.032_408_953_582_123_944,
        ),
    ];
    for (barrier_type, variates, value, error) in cases {
        let option = DoubleBarrierOption::new(
            barrier_type,
            85.0,
            120.0,
            3.0,
            PlainVanillaPayoff::new(Put, 102.0),
            european(180),
        );
        let results = McDoubleBarrierEngine::<PseudoRandom>::new(
            process([100.0, 0.02, 0.05, 0.25]),
            McTimeSteps::PerYear(40),
            McAccuracy::Samples(2000),
        )
        .unwrap()
        .with_antithetic_variate(variates)
        .with_brownian_bridge(variates)
        .with_seed(42)
        .calculate(&option)
        .unwrap();
        assert_close("value", results.value, value, 1e-9);
        assert_close("error", results.error_estimate.unwrap(), error, 1e-9);
    }
}

/// Maturity, dividend yield, rate and the three volatilities (25-delta put,
/// at the money, 25-delta call) of the vanna-volga cases, whose spot is
/// 1.30265.
struct Smile {
    maturity: Real,
    q: Real,
    r: Real,
    put_25: Real,
    atm: Real,
    call_25: Real,
}

const ONE_YEAR: Smile = Smile {
    maturity: 1.0,
    q: 0.000_354_1,
    r: 0.003_387_1,
    put_25: 0.10087,
    atm: 0.08925,
    call_25: 0.08463,
};

const TWO_YEARS: Smile = Smile {
    maturity: 2.0,
    q: 0.000_941_8,
    r: 0.003_978_8,
    put_25: 0.10891,
    atm: 0.09525,
    call_25: 0.09197,
};

fn fx_today() -> Date {
    Date::new(5, Month::March, 2013).unwrap()
}

fn fx_market(smile: &Smile, dc: &DayCounter, delta_type: DeltaType) -> VannaVolgaMarket {
    let quote = |v: Real| -> Arc<dyn Quote> { SimpleQuote::new(v).into_arc() };
    VannaVolgaMarket {
        spot: quote(1.30265),
        domestic_curve: flat_rate(fx_today(), smile.r, dc.clone()),
        foreign_curve: flat_rate(fx_today(), smile.q, dc.clone()),
        maturity: smile.maturity,
        put_25_volatility: quote(smile.put_25),
        atm_volatility: quote(smile.atm),
        call_25_volatility: quote(smile.call_25),
        delta_type,
        atm_type: AtmType::AtmDeltaNeutral,
    }
}

/// `testVannaVolgaDoubleBarrierValues`.
#[test]
fn test_vanna_volga_double_barrier_values() {
    // smile, barriers, option type, strike, volatility at the strike,
    // knock-out value
    #[rustfmt::skip]
    let values: [(&Smile, Real, Real, OptionType, Real, Real, Real); 20] = [
    (&ONE_YEAR, 1.1, 1.5, Call, 1.13321, 0.11638, 0.14413),
    (&ONE_YEAR, 1.1, 1.5, Call, 1.22687, 0.10088, 0.07456),
    (&ONE_YEAR, 1.1, 1.5, Call, 1.31179, 0.08925, 0.0271),
    (&ONE_YEAR, 1.1, 1.5, Call, 1.38843, 0.08463, 0.00569),
    (&ONE_YEAR, 1.1, 1.5, Call, 1.46047, 0.08412, 0.00013),
    (&ONE_YEAR, 1.1, 1.5, Put, 1.13321, 0.11638, 0.00017),
    (&ONE_YEAR, 1.1, 1.5, Put, 1.22687, 0.10088, 0.00353),
    (&ONE_YEAR, 1.1, 1.5, Put, 1.31179, 0.08925, 0.02221),
    (&ONE_YEAR, 1.1, 1.5, Put, 1.38843, 0.08463, 0.06049),
    (&ONE_YEAR, 1.1, 1.5, Put, 1.46047, 0.08412, 0.11103),
    (&TWO_YEARS, 1.0, 1.6, Call, 1.06145, 0.12511, 0.19981),
    (&TWO_YEARS, 1.0, 1.6, Call, 1.19545, 0.1089, 0.10389),
    (&TWO_YEARS, 1.0, 1.6, Call, 1.32238, 0.09444, 0.03555),
    (&TWO_YEARS, 1.0, 1.6, Call, 1.44298, 0.09197, 0.00634),
    (&TWO_YEARS, 1.0, 1.6, Call, 1.56345, 0.09261, 0.0),
    (&TWO_YEARS, 1.0, 1.6, Put, 1.06145, 0.12511, 0.0),
    (&TWO_YEARS, 1.0, 1.6, Put, 1.19545, 0.1089, 0.00436),
    (&TWO_YEARS, 1.0, 1.6, Put, 1.32238, 0.09444, 0.03173),
    (&TWO_YEARS, 1.0, 1.6, Put, 1.44298, 0.09197, 0.09346),
    (&TWO_YEARS, 1.0, 1.6, Put, 1.56345, 0.09261, 0.17704),
    ];
    let dc = DayCounter::from(Actual360::new());
    for (smile, lo, hi, option_type, strike, v, expected) in values {
        let market = fx_market(smile, &dc, DeltaType::Fwd);
        let t = smile.maturity;
        let domestic = market.domestic_curve.discount_time(t, false).unwrap();
        let foreign = market.foreign_curve.discount_time(t, false).unwrap();
        let forward = 1.30265 * foreign / domestic;
        let vanilla =
            black_formula(option_type, strike, forward, v * t.sqrt(), domestic, 0.0).unwrap();
        for barrier_type in [KnockIn, KnockOut] {
            let expected = if barrier_type == KnockOut {
                expected
            } else {
                vanilla - expected
            };
            let option = DoubleBarrierOption::new(
                barrier_type,
                lo,
                hi,
                0.0,
                PlainVanillaPayoff::new(option_type, strike),
                Exercise::european(fx_today() + (t * 365.0).round() as i32),
            );
            let case = format!("{barrier_type} {option_type:?} [{lo}, {hi}], strike {strike}");
            let calculated =
                VannaVolgaDoubleBarrierEngine::new(market.clone(), SuoWangDoubleBarrierEngine::new)
                    .with_vanilla_price(vanilla)
                    .calculate(&option)
                    .unwrap()
                    .value;
            // C++'s tolerance is 1e-4. Its smile discounts with the foreign
            // curve twice, which is in its expected values too: with that
            // smile the engine is within 1e-5 of all of them, with the right
            // one up to 1.13e-4 away, at the lowest strike.
            assert_close(&format!("Suo-Wang {case}"), calculated, expected, 1.2e-4);
            // different engines have somewhat different results
            let calculated = VannaVolgaDoubleBarrierEngine::new(
                market.clone(),
                AnalyticDoubleBarrierEngine::new,
            )
            .with_vanilla_price(vanilla)
            .calculate(&option)
            .unwrap()
            .value;
            assert_close(&case, calculated, expected, 5e-3);
        }
    }
}

/// A double barrier with one end out of reach is a single barrier, on the
/// smile and without (not in QuantLib's suite): what C++'s forward breaks.
#[test]
fn vanna_volga_with_a_distant_barrier() {
    // a higher domestic rate makes the forward matter
    let smile = Smile {
        q: 0.001,
        r: 0.04,
        ..ONE_YEAR
    };
    let dc = DayCounter::from(Actual365Fixed::new());
    let market = fx_market(&smile, &dc, DeltaType::Fwd);
    let payoff = || PlainVanillaPayoff::new(Call, 1.2);
    let expiry = || Exercise::european(fx_today() + 365);
    for (double, single) in [(KnockOut, BarrierType::UpOut), (KnockIn, BarrierType::UpIn)] {
        let double = DoubleBarrierOption::new(double, 0.4, 1.5, 0.0, payoff(), expiry());
        let single = BarrierOption::new(single, 1.5, 0.0, payoff(), expiry());
        let double =
            VannaVolgaDoubleBarrierEngine::new(market.clone(), SuoWangDoubleBarrierEngine::new)
                .calculate(&double)
                .unwrap();
        let single = VannaVolgaBarrierEngine::new(market.clone())
            .calculate(&single)
            .unwrap();
        for name in ["Forward", "StrikeVol", "VanillaPrice", "lambda"] {
            assert_close(
                name,
                double.additional_results[name],
                single.additional_results[name],
                1e-12,
            );
        }
        // C++ takes the vega over a shift of 0.001 in the double-barrier
        // engine and 0.0001 in the other; with equal shifts they agree to
        // 5e-11
        assert_close("value", double.value, single.value, 6e-5);
    }
}

fn check(what: &str, result: rustingale_core::Result<OptionResults>, message: &str) {
    let error = result.expect_err(what).to_string();
    assert!(error.contains(message), "{what}: {error}");
}

/// Spots on or beyond a barrier, and the bad input the engines refuse (not in
/// QuantLib's suite).
#[test]
fn touched_expired_and_errors() {
    let option = |barrier_type, rebate, days| {
        DoubleBarrierOption::new(
            barrier_type,
            80.0,
            120.0,
            rebate,
            PlainVanillaPayoff::new(Call, 100.0),
            european(days),
        )
    };
    let digital = DoubleBarrierOption::new(
        KnockOut,
        80.0,
        120.0,
        0.0,
        CashOrNothingPayoff::new(Call, 100.0, 1.0),
        european(90),
    );
    let american = DoubleBarrierOption::new(
        KnockOut,
        80.0,
        120.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::american(today(), today() + 90, false).unwrap(),
    );
    let market = |spot| process([spot, 0.02, 0.05, 0.2]);
    let cox = BinomialTreeType::CoxRossRubinstein;
    let tree = |spot| BinomialDoubleBarrierEngine::new(market(spot), cox, 50).unwrap();
    let mc = |spot| {
        McDoubleBarrierEngine::<PseudoRandom>::new(
            market(spot),
            McTimeSteps::Total(10),
            McAccuracy::Samples(10),
        )
        .unwrap()
    };
    let suo_wang = |spot| SuoWangDoubleBarrierEngine::new(market(spot));
    for spot in [80.0, 120.0, 130.0] {
        let option = option(KnockOut, 0.0, 90);
        check(
            "Suo-Wang",
            suo_wang(spot).calculate(&option),
            "barrier touched",
        );
        check("MC", mc(spot).calculate(&option), "barrier touched");
    }
    // the tree prices what is left, as C++'s does: here the rebate
    for spot in [80.0, 120.0, 130.0] {
        let results = tree(spot).calculate(&option(KnockOut, 2.0, 90)).unwrap();
        assert_close("touched", results.value, 2.0, 0.0);
    }
    let expired = option(KnockOut, 0.0, -1);
    assert_close(
        "expired",
        suo_wang(100.0).calculate(&expired).unwrap().value,
        0.0,
        0.0,
    );
    assert_close(
        "expired",
        tree(100.0).calculate(&expired).unwrap().value,
        0.0,
        0.0,
    );
    assert_close(
        "expired",
        mc(100.0).calculate(&expired).unwrap().value,
        0.0,
        0.0,
    );
    let now = option(KnockOut, 0.0, 0);
    check("Suo-Wang", suo_wang(100.0).calculate(&now), "positive time");

    for barrier_type in [Kiko, Koki] {
        let option = option(barrier_type, 0.0, 90);
        check(
            "Suo-Wang",
            suo_wang(100.0).calculate(&option),
            "only KnockIn",
        );
        check("MC", mc(100.0).calculate(&option), "unknown barrier type");
        let derman_kani = tree(100.0).with_discretization(BarrierDiscretization::DermanKani);
        check(
            "tree",
            derman_kani.calculate(&option),
            "unsupported barrier type",
        );
    }
    check("Suo-Wang", suo_wang(100.0).calculate(&digital), "non-plain");
    check("MC", mc(100.0).calculate(&digital), "non-plain");
    check(
        "Suo-Wang",
        suo_wang(100.0).calculate(&american),
        "only european",
    );
    check("MC", mc(100.0).calculate(&american), "only european");
    assert!(BinomialDoubleBarrierEngine::new(market(100.0), cox, 1).is_err());
}

/// The same for the vanna-volga engine.
#[test]
fn vanna_volga_touched_expired_and_errors() {
    let dc = DayCounter::from(Actual365Fixed::new());
    let engine = VannaVolgaDoubleBarrierEngine::new(
        fx_market(&ONE_YEAR, &dc, DeltaType::Fwd),
        SuoWangDoubleBarrierEngine::new,
    )
    .with_vanilla_price(0.05);
    let fx = |barrier_type, lo, rebate, days| {
        DoubleBarrierOption::new(
            barrier_type,
            lo,
            1.5,
            rebate,
            PlainVanillaPayoff::new(Call, 1.3),
            Exercise::european(fx_today() + days),
        )
    };
    for (barrier_type, value) in [(KnockOut, 0.0), (KnockIn, 0.05)] {
        let results = engine
            .calculate(&fx(barrier_type, 1.30265, 0.0, 365))
            .unwrap();
        assert_close("touched", results.value, value, 0.0);
        assert_close(
            "in",
            results.additional_results["BarrierInPrice"],
            0.05,
            0.0,
        );
        assert_close(
            "out",
            results.additional_results["BarrierOutPrice"],
            0.0,
            0.0,
        );
        assert!(!results.additional_results.contains_key("lambda"));
    }
    check(
        "rebate",
        engine.calculate(&fx(KnockOut, 1.1, 1.0, 365)),
        "rebates",
    );
    check(
        "type",
        engine.calculate(&fx(Kiko, 1.1, 0.0, 365)),
        "same type",
    );
    let expired = engine.calculate(&fx(KnockIn, 1.1, 0.0, -1)).unwrap();
    assert_close("expired", expired.value, 0.0, 0.0);
}
