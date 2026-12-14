//! Port of QuantLib `test-suite/doublebinaryoption.cpp`: cash-or-nothing
//! double-barrier options with the analytic double-barrier binary engine and
//! the FD Heston double-barrier engine.
//!
//! The C++ tests check Haug's values to 1e-4 and the FD-analytic agreement
//! to 5e-3; here the values are also checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44. C++'s `testHaugValues` also
//! prices each case with `BinomialDoubleBarrierEngine`, which lives in
//! `ql/experimental/barrieroption`: that check is in `rustingale-experimental`.

use std::sync::{Arc, RwLock};

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, QlError, Real, SimpleQuote,
};
use rustingale_engines::{
    AnalyticDigitalAmericanEngine, AnalyticDoubleBarrierBinaryEngine, FdHestonDoubleBarrierEngine,
};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use DoubleBarrierType::{Kiko, KnockIn, KnockOut, Koki};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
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

/// C++'s exercise: American from today for KIKO and KOKI (the knock-in
/// pays at the hit), European otherwise; expiry `today + round(360 t)`.
fn exercise(barrier_type: DoubleBarrierType, t: Real) -> Exercise {
    let expiry = today() + (t * 360.0).round() as i32;
    match barrier_type {
        Kiko | Koki => Exercise::american(today(), expiry, false).unwrap(),
        KnockIn | KnockOut => Exercise::european(expiry),
    }
}

fn cash_option(
    barrier_type: DoubleBarrierType,
    barrier_lo: Real,
    barrier_hi: Real,
    cash: Real,
    t: Real,
) -> DoubleBarrierOption {
    DoubleBarrierOption::new(
        barrier_type,
        barrier_lo,
        barrier_hi,
        0.0,
        CashOrNothingPayoff::new(OptionType::Call, 0.0, cash),
        exercise(barrier_type, t),
    )
}

/// C++ `DoubleBarrierOptionData` plus C++'s own value: `(barrier type,
/// barrier_lo, barrier_hi, cash, spot, q, r, t, vol, Haug's value, tol,
/// QuantLib 1.44's value)`.
type DoubleBinaryOptionData = (
    DoubleBarrierType,
    Real,
    Real,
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
const HAUG_VALUES: [DoubleBinaryOptionData; 72] = [
    // Haug, "Option pricing formulas", 2nd ed., p. 181 (the book uses the
    // cost of carry b instead of the dividend rate q)
    // type,  lo,     hi,    cash,  spot,   q,    r,    t,    vol,  value,  tol,  QuantLib 1.44
    (KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 9.8716, 1e-4, 9.871_618_794_355_777_4),
    (KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 8.9307, 1e-4, 8.930_734_618_794_792_5),
    (KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 6.3272, 1e-4, 6.327_199_588_252_031_3),
    (KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 1.9094, 1e-4, 1.909_441_738_223_507_4),

    (KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 9.7961, 1e-4, 9.796_081_582_417_111),
    (KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 7.2300, 1e-4, 7.230_009_484_451_781_7),
    (KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.7100, 1e-4, 3.710_013_624_984_918),
    (KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.4271, 1e-4, 0.427_132_773_741_874_31),

    (KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 8.9054, 1e-4, 8.905_378_074_413_782_5),
    (KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 3.6752, 1e-4, 3.675_197_628_934_974_6),
    (KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 0.7960, 1e-4, 0.795_965_712_102_644_11),
    (KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.0059, 1e-4, 0.005_898_329_810_166_830_2),

    (KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 3.6323, 1e-4, 3.632_347_035_263_571_4),
    (KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.0911, 1e-4, 0.091_053_468_854_908_282),
    (KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 0.0002, 1e-4, 0.000_192_769_677_080_706_98),
    (KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.0000, 1e-4, 5.308_899_268_947_789e-13),

    (Kiko,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4, 4.543_714_254_124e-5),
    (Kiko,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.2402, 1e-4, 0.240_201_159_048_925_83),
    (Kiko,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 1.4076, 1e-4, 1.407_570_094_454_026_4),
    (Kiko,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 3.8160, 1e-4, 3.816_025_680_633_992_5),

    (Kiko,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0075, 1e-4, 0.007_543_223_823_017_353),
    (Kiko,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.9910, 1e-4, 0.990_957_794_946_131_23),
    (Kiko,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 2.8098, 1e-4, 2.809_786_651_155_194_1),
    (Kiko,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.6612, 1e-4, 4.661_244_044_597_515),

    (Kiko,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.2656, 1e-4, 0.265_577_738_010_713_66),
    (Kiko,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 2.7954, 1e-4, 2.795_375_031_654_288),
    (Kiko,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.4024, 1e-4, 4.402_442_701_061_092_5),
    (Kiko,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.9266, 1e-4, 4.926_586_165_252_224_7),

    (Kiko,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 2.6285, 1e-4, 2.628_523_894_472_829_5),
    (Kiko,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 4.7523, 1e-4, 4.752_336_496_936_949_9),
    (Kiko,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.9096, 1e-4, 4.909_586_545_203_986),
    (Kiko,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.9675, 1e-4, 4.967_457_581_818_215_4),

    // the following values were calculated with Haug's VBA code
    (KnockIn,  80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0042, 1e-4, 0.004_159_210_583_036_809_8),
    (KnockIn,  80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.9450, 1e-4, 0.945_043_386_144_021_72),
    (KnockIn,  80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.5486, 1e-4, 3.548_578_416_686_782_9),
    (KnockIn,  80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 7.9663, 1e-4, 7.966_336_266_715_306_8),

    (KnockIn,  85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0797, 1e-4, 0.079_696_422_521_703_17),
    (KnockIn,  85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 2.6458, 1e-4, 2.645_768_520_487_032_5),
    (KnockIn,  85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 6.1658, 1e-4, 6.165_764_379_953_896_1),
    (KnockIn,  85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.4486, 1e-4, 9.448_645_231_196_939_8),

    (KnockIn,  90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.9704, 1e-4, 0.970_399_930_525_031_71),
    (KnockIn,  90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 6.2006, 1e-4, 6.200_580_376_003_84),
    (KnockIn,  90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 9.0798, 1e-4, 9.079_812_292_836_17),
    (KnockIn,  90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.8699, 1e-4, 9.869_879_675_128_647_3),

    (KnockIn,  95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 6.2434, 1e-4, 6.243_430_969_675_243_2),
    (KnockIn,  95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 9.7847, 1e-4, 9.784_724_536_083_906_8),
    (KnockIn,  95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 9.8756, 1e-4, 9.875_585_235_261_732_8),
    (KnockIn,  95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.8758, 1e-4, 9.875_778_004_938_283_1),

    (Koki,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0041, 1e-4, 0.004_119_632_201_582_552_5),
    (Koki,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.7080, 1e-4, 0.707_994_893_296_824_63),
    (Koki,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 2.1581, 1e-4, 2.158_128_343_788_108_7),
    (Koki,     80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.2061, 1e-4, 4.206_066_908_264_795_7),

    (Koki,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0723, 1e-4, 0.072_316_292_176_663_535),
    (Koki,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 1.6663, 1e-4, 1.666_315_465_190_092_9),
    (Koki,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.3930, 1e-4, 3.392_967_846_552_255_5),
    (Koki,     85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.8679, 1e-4, 4.867_860_341_343_250_9),

    (Koki,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.7080, 1e-4, 0.707_983_124_805_538_6),
    (Koki,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 3.4424, 1e-4, 3.442_433_869_898_232),
    (Koki,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.7496, 1e-4, 4.749_627_737_487_315_9),
    (Koki,     90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 5.0475, 1e-4, 5.047_459_051_173_497_4),

    (Koki,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 3.6524, 1e-4, 3.652_444_420_440_020_2),
    (Koki,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 5.1256, 1e-4, 5.125_647_365_339_528_2),
    (Koki,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 5.0763, 1e-4, 5.076_332_012_596_547_6),
    (Koki,     95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 5.0275, 1e-4, 5.027_538_306_041_331_7),

    // degenerate cases
    (KnockOut, 95.00, 105.00, 10.00,  80.00, 0.02, 0.05, 0.25, 0.10,  0.0000, 1e-4,  0.0),
    (KnockOut, 95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10,  0.0000, 1e-4,  0.0),
    (KnockIn,  95.00, 105.00, 10.00,  80.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4, 10.0),
    (KnockIn,  95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4, 10.0),
    (Kiko,     95.00, 105.00, 10.00,  80.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4, 10.0),
    (Kiko,     95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10,  0.0000, 1e-4,  0.0),
    (Koki,     95.00, 105.00, 10.00,  80.00, 0.02, 0.05, 0.25, 0.10,  0.0000, 1e-4,  0.0),
    (Koki,     95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4, 10.0),
];

fn assert_close(what: &str, calculated: Real, expected: Real, tol: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tol,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tol:e}"
    );
}

#[test]
fn test_haug_values() {
    for &(barrier_type, lo, hi, cash, s, q, r, t, v, expected, tol, quantlib) in &HAUG_VALUES {
        let option = cash_option(barrier_type, lo, hi, cash, t);
        let calculated = AnalyticDoubleBarrierBinaryEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        let case = format!("{barrier_type} [{lo}, {hi}], spot {s}, vol {v}");
        assert_close(&case, calculated, expected, tol);
        // the same summation as C++: equal to a few ulps
        assert_close(
            &format!("{case} vs QuantLib"),
            calculated,
            quantlib,
            1e-14 * quantlib.max(1.0),
        );
    }
}

/// The degenerate cases zero the Greeks C++ zeroes, and leave theta unset.
#[test]
fn test_degenerate_cases_zero_the_greeks() {
    for (barrier_type, spot, value) in [
        (KnockOut, 80.0, 0.0),
        (KnockIn, 110.0, 10.0),
        (Kiko, 80.0, 10.0),
        (Kiko, 110.0, 0.0),
        (Koki, 80.0, 0.0),
        (Koki, 110.0, 10.0),
    ] {
        let results = AnalyticDoubleBarrierBinaryEngine::new(process(spot, 0.02, 0.05, 0.1))
            .calculate(&cash_option(barrier_type, 95.0, 105.0, 10.0, 0.25))
            .unwrap();
        let zero = Some(0.0);
        assert_eq!(
            results,
            OptionResults {
                delta: zero,
                gamma: zero,
                vega: zero,
                rho: zero,
                ..OptionResults::from_value(value)
            },
            "{barrier_type} at {spot}"
        );
    }
    // the spot exactly on a barrier counts as a hit
    for (spot, barrier_type, value) in [(95.0, KnockOut, 0.0), (105.0, KnockIn, 10.0)] {
        let results = AnalyticDoubleBarrierBinaryEngine::new(process(spot, 0.02, 0.05, 0.1))
            .calculate(&cash_option(barrier_type, 95.0, 105.0, 10.0, 0.25))
            .unwrap();
        assert_eq!(results.value, value, "{barrier_type} at {spot}");
    }
}

/// Away from the far barrier, a double-barrier option is a single-barrier
/// one: checked against [`AnalyticDigitalAmericanEngine`].
///
/// Hui's series stops after a fixed number of terms, once the last is below
/// 1e-8; the tail it drops grows with the distance between the barriers
/// (2e-7 with the far barrier at 1e4), so the far barriers stay moderate.
#[test]
fn test_far_barrier_limits_match_single_barrier_digitals() {
    const SERIES_TOL: Real = 1e-7;
    let (s, q, r, v, t): (Real, Real, Real, Real, Real) = (100.0, 0.02, 0.05, 0.25, 0.5);
    let process = process(s, q, r, v);
    let engine = AnalyticDoubleBarrierBinaryEngine::new(Arc::clone(&process));
    let expiry = today() + (t * 360.0).round() as i32;
    let digital = |option_type, barrier, knock_in: bool| {
        let option = VanillaOption::new(
            CashOrNothingPayoff::new(option_type, barrier, 10.0),
            Exercise::american(today(), expiry, !knock_in).unwrap(),
        );
        let engine = if knock_in {
            AnalyticDigitalAmericanEngine::new(Arc::clone(&process))
        } else {
            AnalyticDigitalAmericanEngine::knock_out(Arc::clone(&process))
        };
        engine.calculate(&option).unwrap().value
    };
    let price = |barrier_type, lo, hi| {
        engine
            .calculate(&cash_option(barrier_type, lo, hi, 10.0, t))
            .unwrap()
            .value
    };

    // KIKO without its upper barrier: a one-touch paying at the lower hit
    assert_close(
        "KIKO",
        price(Kiko, 85.0, 1e3),
        digital(OptionType::Put, 85.0, true),
        SERIES_TOL,
    );
    // KOKI without its lower barrier: a one-touch paying at the upper hit
    assert_close(
        "KOKI",
        price(Koki, 1.0, 115.0),
        digital(OptionType::Call, 115.0, true),
        SERIES_TOL,
    );
    // a double knock-out with one barrier: a no-touch paying at expiry
    assert_close(
        "knock-out, lower",
        price(KnockOut, 85.0, 1e3),
        digital(OptionType::Put, 85.0, false),
        SERIES_TOL,
    );
    assert_close(
        "knock-out, upper",
        price(KnockOut, 1.0, 115.0),
        digital(OptionType::Call, 115.0, false),
        SERIES_TOL,
    );
    // a double knock-in with one barrier: the discounted cash minus the
    // no-touch
    let discount = (-r * 180.0 / 360.0_f64).exp();
    assert_close(
        "knock-in, lower",
        price(KnockIn, 85.0, 1e3),
        10.0 * discount - digital(OptionType::Put, 85.0, false),
        SERIES_TOL,
    );
}

#[test]
fn test_analytic_engine_errors() {
    let engine = AnalyticDoubleBarrierBinaryEngine::new(process(100.0, 0.02, 0.05, 0.2));
    let expiry = today() + 90;
    let error = |option: DoubleBarrierOption| engine.calculate(&option).unwrap_err().to_string();
    let payoff = CashOrNothingPayoff::new(OptionType::Call, 0.0, 10.0);

    let american = Exercise::american(today(), expiry, false).unwrap();
    let european = Exercise::european(expiry);
    assert!(
        error(DoubleBarrierOption::new(
            KnockOut,
            90.0,
            110.0,
            0.0,
            payoff,
            american.clone()
        ))
        .contains("non-European exercise given")
    );
    assert!(
        error(DoubleBarrierOption::new(
            Kiko,
            90.0,
            110.0,
            0.0,
            payoff,
            european.clone()
        ))
        .contains("KIKO/KOKI options must have American exercise")
    );
    let window = Exercise::american(today() + 1, expiry, false).unwrap();
    assert!(
        error(DoubleBarrierOption::new(
            Koki, 90.0, 110.0, 0.0, payoff, window
        ))
        .contains("window exercise not handled yet")
    );
    assert!(
        error(DoubleBarrierOption::new(
            KnockOut,
            90.0,
            110.0,
            0.0,
            PlainVanillaPayoff::new(OptionType::Call, 100.0),
            european.clone(),
        ))
        .contains("a cash-or-nothing payoff must be given")
    );
    for (lo, hi, message) in [
        (0.0, 110.0, "positive low barrier value required"),
        (90.0, -1.0, "positive high barrier value required"),
        (110.0, 90.0, "barrier_lo must be < barrier_hi"),
        (100.0, 100.0, "barrier_lo must be < barrier_hi"),
    ] {
        assert!(
            error(DoubleBarrierOption::new(
                KnockOut,
                lo,
                hi,
                0.0,
                payoff,
                european.clone()
            ))
            .contains(message),
            "{lo}, {hi}"
        );
    }
    let zero_spot = AnalyticDoubleBarrierBinaryEngine::new(process(0.0, 0.02, 0.05, 0.2));
    assert!(
        zero_spot
            .calculate(&DoubleBarrierOption::new(
                KnockOut, 90.0, 110.0, 0.0, payoff, european
            ))
            .unwrap_err()
            .to_string()
            .contains("negative or null underlying given")
    );
}

/// Hui's series converges slowly for large `|α|`; C++ then fails rather
/// than return an inaccurate value.
#[test]
fn test_slow_convergence_is_an_error() {
    // tiny volatility, high carry: |alpha| is huge and the variance cannot
    // damp the terms
    let engine = AnalyticDoubleBarrierBinaryEngine::new(process(100.0, 0.0, 0.10, 0.001));
    let result = engine.calculate(&cash_option(KnockOut, 99.0, 101.0, 10.0, 0.25));
    assert!(
        matches!(&result, Err(QlError::InvalidArgument(m))
            if m.contains("serie did not converge sufficiently fast")),
        "{result:?}"
    );
}

#[test]
fn test_expired_option_is_worth_nothing() {
    let engine = AnalyticDoubleBarrierBinaryEngine::new(process(100.0, 0.02, 0.05, 0.2));
    let option = DoubleBarrierOption::new(
        KnockIn,
        90.0,
        110.0,
        0.0,
        CashOrNothingPayoff::new(OptionType::Call, 0.0, 10.0),
        Exercise::european(today() - 1),
    );
    assert_eq!(engine.calculate(&option).unwrap().value, 0.0);
}

/// C++ `testPdeDoubleBarrierWithAnalytical` setup: Black-Scholes and an
/// almost deterministic Heston model with the same volatility, on
/// 30 January 2023.
fn pde_market() -> (
    Date,
    Arc<GeneralizedBlackScholesProcess>,
    Arc<RwLock<HestonModel>>,
) {
    let today = Date::new(30, Month::January, 2023).unwrap();
    let (r, q, vol) = (0.075, 0.03, 0.4);
    let bs = process_on(today, 100.0, q, r, vol);
    let (kappa, theta, rho, sigma) = (1.0, vol * vol, 0.0, 1e-4);
    let heston = HestonProcess::new(
        Arc::clone(bs.risk_free_rate()),
        Arc::clone(bs.dividend_yield()),
        Arc::clone(bs.state_variable()),
        theta,
        kappa,
        theta,
        sigma,
        rho,
    );
    let model = Arc::new(RwLock::new(HestonModel::new(Arc::new(heston)).unwrap()));
    (today, bs, model)
}

fn fd_engine(model: Arc<RwLock<HestonModel>>) -> FdHestonDoubleBarrierEngine {
    FdHestonDoubleBarrierEngine::new(model)
        .with_t_grid(201)
        .with_x_grid(101)
        .with_v_grid(3)
        .with_damping_steps(0)
        .with_scheme(FdmSchemeDesc::hundsdorfer())
}

/// QuantLib 1.44's analytic value and FD value, delta, gamma and theta for
/// the barriers `100 ∓ (10 + 5i)`, `i = 5, 7, …, 17`.
#[rustfmt::skip]
const PDE_QUANTLIB: [(Real, Real, Real, Real, Real); 7] = [
    (0.256_083_047_162_281_81, 0.257_052_440_108_914_7,   -0.002_634_588_682_277_600_9, -0.000_460_994_813_763_211_49, 0.400_720_357_201_083_29),
    (0.478_869_499_896_207_7,  0.479_872_864_966_337_96,  -0.005_027_308_515_017_236_6, -0.000_472_746_847_901_462_17, 0.437_311_506_213_614_53),
    (0.642_261_370_812_255_43, 0.643_035_508_207_502_55,  -0.006_785_023_363_986_525_2, -0.000_360_342_974_899_259_51, 0.367_265_123_769_030_31),
    (0.739_016_775_083_807_7,  0.739_548_294_615_177_13,  -0.007_219_998_899_166_216_4, -0.000_242_989_827_879_870_1,  0.282_468_331_566_616_27),
    (0.791_330_300_154_165_39, 0.791_731_429_219_130_42,  -0.006_395_459_854_980_201_3, -0.000_182_493_828_386_827_14, 0.234_265_854_799_133_34),
    (0.824_429_964_749_067_71, 0.824_746_486_195_952_92,  -0.005_199_660_325_875_126_4, -0.000_159_637_419_231_296_94, 0.213_040_954_933_244_63),
    (0.849_068_863_166_108_52, 0.849_242_890_719_419_5,   -0.004_160_655_552_846_500_4, -0.000_140_890_343_654_899_28, 0.195_151_476_784_955_54),
];

#[test]
fn test_pde_double_barrier_with_analytical() {
    let (today, bs, model) = pde_market();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let analytic = AnalyticDoubleBarrierBinaryEngine::new(bs);
    let fd = fd_engine(model);

    let tol = 5e-3;
    for (n, i) in (5..18).step_by(2).enumerate() {
        let dist = 10.0 + 5.0 * Real::from(i);
        let barrier_lo = (100.0 - dist).max(1e-2);
        let barrier_hi = 100.0 + dist;
        let option = DoubleBarrierOption::new(
            KnockOut,
            barrier_lo,
            barrier_hi,
            0.0,
            CashOrNothingPayoff::new(OptionType::Call, 0.0, 1.0),
            Exercise::european(maturity),
        );
        let bs_npv = analytic.calculate(&option).unwrap().value;
        let results = fd.calculate(&option).unwrap();
        let diff = results.value - bs_npv;
        assert!(
            diff.abs() <= tol,
            "double-no-touch [{barrier_lo}, {barrier_hi}]: Black-Scholes {bs_npv}, Heston {}, diff {diff:e}",
            results.value
        );

        let (q_analytic, q_value, q_delta, q_gamma, q_theta) = PDE_QUANTLIB[n];
        let case = format!("[{barrier_lo}, {barrier_hi}]");
        assert_close(&format!("{case} analytic"), bs_npv, q_analytic, 1e-14);
        assert_close(&format!("{case} FD value"), results.value, q_value, 1e-10);
        assert_close(
            &format!("{case} FD delta"),
            results.delta.unwrap(),
            q_delta,
            1e-10,
        );
        assert_close(
            &format!("{case} FD gamma"),
            results.gamma.unwrap(),
            q_gamma,
            1e-10,
        );
        assert_close(
            &format!("{case} FD theta"),
            results.theta.unwrap(),
            q_theta,
            1e-9,
        );
    }
}

/// The FD engine puts the rebate on both barriers: the rebate alone is the
/// one-touch paying at the hit, here against the analytic KIKO-plus-KOKI
/// value.
#[test]
fn test_fd_rebate_on_both_barriers() {
    let (today, bs, model) = pde_market();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let fd = fd_engine(model).with_t_grid(400).with_x_grid(400);
    let (lo, hi) = (80.0, 125.0);
    let rebate_only = DoubleBarrierOption::new(
        KnockOut,
        lo,
        hi,
        1.0,
        CashOrNothingPayoff::new(OptionType::Call, 0.0, 0.0),
        Exercise::european(maturity),
    );
    let fd_value = fd.calculate(&rebate_only).unwrap().value;
    let analytic = AnalyticDoubleBarrierBinaryEngine::new(bs);
    let american = Exercise::american(today, maturity, false).unwrap();
    let touch = |barrier_type| {
        analytic
            .calculate(&DoubleBarrierOption::new(
                barrier_type,
                lo,
                hi,
                0.0,
                CashOrNothingPayoff::new(OptionType::Call, 0.0, 1.0),
                american.clone(),
            ))
            .unwrap()
            .value
    };
    assert_close("rebate", fd_value, touch(Kiko) + touch(Koki), 2e-3);
}

#[test]
fn test_fd_engine_errors() {
    let (today, _, model) = pde_market();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let fd = fd_engine(model);
    let payoff = CashOrNothingPayoff::new(OptionType::Call, 0.0, 1.0);
    for barrier_type in [KnockIn, Kiko, Koki] {
        let option = DoubleBarrierOption::new(
            barrier_type,
            80.0,
            120.0,
            0.0,
            payoff,
            Exercise::european(maturity),
        );
        assert!(
            fd.calculate(&option)
                .unwrap_err()
                .to_string()
                .contains("only Knock-Out double barrier options are supported"),
            "{barrier_type}"
        );
    }
    let american = DoubleBarrierOption::new(
        KnockOut,
        80.0,
        120.0,
        0.0,
        payoff,
        Exercise::american(today, maturity, false).unwrap(),
    );
    assert!(
        fd.calculate(&american)
            .unwrap_err()
            .to_string()
            .contains("only european style option are supported")
    );
    let expired = DoubleBarrierOption::new(
        KnockOut,
        80.0,
        120.0,
        0.0,
        payoff,
        Exercise::european(today - 1),
    );
    assert_eq!(fd.calculate(&expired).unwrap().value, 0.0);
}

/// An option expiring today is not expired (as in the other engines here;
/// C++ counts it as expired and returns 0): already knocked, it is worth its
/// degenerate value; otherwise the series needs a positive time.
#[test]
fn test_option_expiring_today() {
    let engine = AnalyticDoubleBarrierBinaryEngine::new(process(100.0, 0.02, 0.05, 0.2));
    let payoff = CashOrNothingPayoff::new(OptionType::Call, 0.0, 10.0);
    let today_exercise = Exercise::european(today());
    let knocked_in =
        DoubleBarrierOption::new(KnockIn, 100.0, 110.0, 0.0, payoff, today_exercise.clone());
    assert_eq!(engine.calculate(&knocked_in).unwrap().value, 10.0);
    let alive = DoubleBarrierOption::new(KnockOut, 90.0, 110.0, 0.0, payoff, today_exercise);
    assert!(
        engine
            .calculate(&alive)
            .unwrap_err()
            .to_string()
            .contains("expiration time must be > 0")
    );
}

/// Expiring today, the FD engine gives the payoff with zero delta and gamma
/// (C++ counts the option as expired and returns 0).
#[test]
fn test_fd_option_expiring_today() {
    let (today, _, model) = pde_market();
    let option = DoubleBarrierOption::new(
        KnockOut,
        80.0,
        120.0,
        0.0,
        CashOrNothingPayoff::new(OptionType::Call, 0.0, 1.0),
        Exercise::european(today),
    );
    let results = fd_engine(model).calculate(&option).unwrap();
    assert_eq!(
        (results.value, results.delta, results.gamma),
        (1.0, Some(0.0), Some(0.0))
    );
}
