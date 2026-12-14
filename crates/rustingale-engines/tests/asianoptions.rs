//! Port of QuantLib `test-suite/asianoptions.cpp` ; the
//! cases on the Vecer engine and the continuous geometric Heston one are in
//! `rustingale-experimental`.
//!
//! Besides C++'s checks, values and Greeks are checked against C++'s own,
//! printed by a reference program built on QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote, Volatility,
};
use rustingale_engines::{
    AnalyticContinuousGeometricAveragePriceAsianEngine,
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
    AnalyticDiscreteGeometricAverageStrikeAsianEngine, AnalyticHestonEngine, ChoiAsianEngine,
    ContinuousArithmeticAsianLevyEngine, FdBlackScholesAsianEngine, McAccuracy,
    McDiscreteArithmeticAPEngine, McDiscreteArithmeticAPHestonEngine, McDiscreteArithmeticASEngine,
    McDiscreteGeometricAPEngine, McDiscreteGeometricAPHestonEngine, McTimeSteps,
    TurnbullWakemanAsianEngine,
};
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, DiscreteAveragingAsianOption, OptionResults,
    PricingEngine, VanillaOption,
};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTermStructure, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use AverageType::{Arithmetic, Geometric};
use OptionType::{Call, Put};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// C++ `timeToDays(t, 360)`.
fn days(t: Real) -> i32 {
    (t * 360.0).round() as i32
}

/// Flat Black-Scholes-Merton market on `reference`, all curves Actual/360.
fn market(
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
    market(today(), s, q, r, v)
}

fn assert_close(what: &str, calculated: Real, expected: Real, tol: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tol,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tol:e}"
    );
}

/// `|a - b| / tol` relative to `scale`, for values and Greeks of size `scale`.
fn assert_rel(what: &str, calculated: Real, expected: Real, scale: Real, tol: Real) {
    assert_close(what, calculated, expected, tol * scale.abs().max(1.0));
}

#[test]
fn test_analytic_continuous_geometric_average_price() {
    // Haug, "Option Pricing Formulas", pp. 96-97
    let process = process(80.0, -0.03, 0.05, 0.20);
    let payoff = PlainVanillaPayoff::new(Put, 85.0);
    let exercise_date = today() + 90;
    let exercise = Exercise::european(exercise_date);

    let option = ContinuousAveragingAsianOption::new(Geometric, payoff, exercise.clone());
    let calculated = AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
        .calculate(&option)
        .unwrap()
        .value;
    let expected = 4.6922;
    assert_close("continuous", calculated, expected, 1.0e-4);
    assert_close(
        "continuous vs QuantLib",
        calculated,
        4.692_221_312_245_349_6,
        1e-13,
    );

    // the continuous version approximated by daily fixings
    let fixing_dates = (0..=90).map(|i| today() + i).collect();
    let option =
        DiscreteAveragingAsianOption::seasoned(Geometric, 1.0, 0, fixing_dates, payoff, exercise)
            .unwrap();
    let calculated = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process)
        .calculate(&option)
        .unwrap()
        .value;
    assert_close("discrete approximation", calculated, expected, 3.0e-3);
    assert_close(
        "discrete vs QuantLib",
        calculated,
        4.689_330_737_872_777_1,
        1e-13,
    );
}

/// The market and an option, rebuilt for each bump; `reference` moves for
/// theta.
struct GreeksCase {
    option_type: OptionType,
    strike: Real,
    years: i32,
}

/// C++'s finite-difference check of the analytic Greeks: delta and gamma by
/// relative spot bumps of 1e-4, rho, dividend rho and vega by relative
/// bumps of 1e-4, theta by moving the evaluation date a day either side
/// (the curves and the vol move with it); errors relative to the spot,
/// 1e-5.
fn check_greeks(
    label: &str,
    price: impl Fn(&GreeksCase, Date, Real, Real, Real, Real) -> OptionResults,
) {
    let tolerance = 1.0e-5;
    let u = 100.0;
    for option_type in [Call, Put] {
        for strike in [90.0, 100.0, 110.0] {
            for years in [1, 2] {
                let case = GreeksCase {
                    option_type,
                    strike,
                    years,
                };
                for q in [0.04, 0.05, 0.06] {
                    for r in [0.01, 0.05, 0.15] {
                        for v in [0.11, 0.50, 1.20] {
                            let at = |reference, s, q, r, v| price(&case, reference, s, q, r, v);
                            let results = at(today(), u, q, r, v);
                            if results.value <= u * 1.0e-5 {
                                continue;
                            }
                            let du = u * 1.0e-4;
                            let (up, down) =
                                (at(today(), u + du, q, r, v), at(today(), u - du, q, r, v));
                            let delta = (up.value - down.value) / (2.0 * du);
                            let gamma = (up.delta.unwrap() - down.delta.unwrap()) / (2.0 * du);
                            let dr = r * 1.0e-4;
                            let rho = (at(today(), u, q, r + dr, v).value
                                - at(today(), u, q, r - dr, v).value)
                                / (2.0 * dr);
                            let dq = q * 1.0e-4;
                            let dividend_rho = (at(today(), u, q + dq, r, v).value
                                - at(today(), u, q - dq, r, v).value)
                                / (2.0 * dq);
                            let dv = v * 1.0e-4;
                            let vega = (at(today(), u, q, r, v + dv).value
                                - at(today(), u, q, r, v - dv).value)
                                / (2.0 * dv);
                            let dt = dc().year_fraction(today() - 1, today() + 1);
                            let theta = (at(today() + 1, u, q, r, v).value
                                - at(today() - 1, u, q, r, v).value)
                                / dt;
                            let what = format!(
                                "{label} {option_type} K={strike} {years}y q={q} r={r} v={v}"
                            );
                            for (greek, calculated, expected) in [
                                ("delta", results.delta, delta),
                                ("gamma", results.gamma, gamma),
                                ("rho", results.rho, rho),
                                ("divRho", results.dividend_rho, dividend_rho),
                                ("vega", results.vega, vega),
                                ("theta", results.theta, theta),
                            ] {
                                let error = (calculated.unwrap() - expected).abs() / u;
                                assert!(
                                    error <= tolerance,
                                    "{what} {greek}: expected {expected}, calculated {calculated:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn maturity(years: i32) -> Date {
    today() + Period::new(years, TimeUnit::Years)
}

#[test]
fn test_analytic_continuous_geometric_average_price_greeks() {
    check_greeks("continuous", |case, reference, s, q, r, v| {
        let option = ContinuousAveragingAsianOption::new(
            Geometric,
            PlainVanillaPayoff::new(case.option_type, case.strike),
            Exercise::european(maturity(case.years)),
        );
        AnalyticContinuousGeometricAveragePriceAsianEngine::new(market(reference, s, q, r, v))
            .calculate(&option)
            .unwrap()
    });
}

/// Quarterly fixings from three months after today to `maturity`.
fn quarterly_fixings(maturity: Date) -> Vec<Date> {
    // at most two years of quarters
    (1..=8)
        .map(|i| today() + Period::new(3 * i, TimeUnit::Months))
        .filter(|&d| d <= maturity)
        .collect()
}

fn discrete_greeks_option(
    option_type: OptionType,
    strike: Real,
    years: i32,
) -> DiscreteAveragingAsianOption {
    DiscreteAveragingAsianOption::seasoned(
        Geometric,
        120.0,
        1,
        quarterly_fixings(maturity(years)),
        PlainVanillaPayoff::new(option_type, strike),
        Exercise::european(maturity(years)),
    )
    .unwrap()
}

#[test]
fn test_analytic_discrete_geometric_average_price_greeks() {
    check_greeks("discrete", |case, reference, s, q, r, v| {
        let option = discrete_greeks_option(case.option_type, case.strike, case.years);
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(market(reference, s, q, r, v))
            .calculate(&option)
            .unwrap()
    });
}

/// `((type, strike, years, q, r, vol), continuous Greeks, discrete Greeks
/// and strike sensitivity)`.
type GreeksRow = (
    (OptionType, Real, i32, Real, Real, Real),
    [Real; 7],
    [Real; 8],
);

/// QuantLib 1.44's value, delta, gamma, theta, rho, dividend rho and vega
/// (and the discrete engine's strike sensitivity) for three of the Greeks
/// cases: `(type, strike, years, q, r, vol)`.
#[test]
fn test_analytic_geometric_greeks_match_quantlib() {
    #[rustfmt::skip]
    let cases: [GreeksRow; 3] = [
        ((Call, 90.0, 2, 0.05, 0.15, 0.5),
         [18.634_621_291_357_977, 0.569_346_519_289_076_76, 0.006_316_090_155_976_746_2, -1.497_105_052_546_418_2,
          19.965_853_100_091_884, -57.804_486_888_932_665, 11.741_205_444_525_123],
         [19.216_076_621_940_868, 0.524_262_211_766_701_07, 0.004_494_037_186_856_037_8, -7.977_757_107_935_536_5,
          20.797_550_937_995_773, -59.816_862_078_659_035, 9.388_962_568_639_172_4, -0.441_815_802_242_366_77]),
        ((Put, 110.0, 1, 0.04, 0.01, 0.11),
         [11.600_849_944_841_787, -0.931_681_521_100_208_52, 0.014_027_655_209_376_1, -1.658_349_382_301_930_9,
          -58.993_049_972_072_37, 47.231_077_111_330_009, 6.946_716_870_530_738_5],
         [8.220_003_359_264_650_2, -0.716_964_204_540_833_65, 0.021_849_951_960_661_172, -3.390_614_673_628_145_9,
          -53.692_113_845_969_658, 45.357_943_773_381_891, 12.634_603_963_124_636, 0.889_459_353_880_625_8]),
        ((Call, 100.0, 1, 0.06, 0.05, 1.2),
         [19.112_284_805_814_639, 0.474_288_115_916_761_79, 0.004_722_491_663_545_845_5, -4.449_764_303_259_772_9,
          4.666_039_337_107_111_6, -24.043_772_543_002_511, 9.534_818_284_957_141_9],
         [18.448_235_155_660_729, 0.381_111_859_574_392_31, 0.002_473_601_917_191_059_4, -16.506_410_186_435_843,
          5.406_157_694_418_375_6, -24.110_618_338_352_172, 6.772_326_408_089_260_7, -0.291_907_472_911_382_86]),
    ];
    let greeks = |r: &OptionResults| {
        [
            r.value,
            r.delta.unwrap(),
            r.gamma.unwrap(),
            r.theta.unwrap(),
            r.rho.unwrap(),
            r.dividend_rho.unwrap(),
            r.vega.unwrap(),
        ]
    };
    let names = ["value", "delta", "gamma", "theta", "rho", "divRho", "vega"];
    for ((option_type, strike, years, q, r, v), continuous, discrete) in cases {
        let process = process(100.0, q, r, v);
        let option = ContinuousAveragingAsianOption::new(
            Geometric,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(maturity(years)),
        );
        let results = AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap();
        for ((name, calculated), expected) in names.iter().zip(greeks(&results)).zip(continuous) {
            assert_rel(
                &format!("continuous {name}"),
                calculated,
                expected,
                expected,
                1e-13,
            );
        }

        let option = discrete_greeks_option(option_type, strike, years);
        let results = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process)
            .calculate(&option)
            .unwrap();
        for ((name, calculated), expected) in names.iter().zip(greeks(&results)).zip(discrete) {
            assert_rel(
                &format!("discrete {name}"),
                calculated,
                expected,
                expected,
                1e-13,
            );
        }
        assert_rel(
            "discrete strike sensitivity",
            results.strike_sensitivity.unwrap(),
            discrete[7],
            1.0,
            1e-13,
        );
    }
}

/// Ten fixings, every 36 days from 36 days after today.
fn clewlow_strickland_option(option_type: OptionType) -> DiscreteAveragingAsianOption {
    let fixing_dates = (1..=10).map(|j| today() + 36 * j).collect();
    DiscreteAveragingAsianOption::seasoned(
        Geometric,
        1.0,
        0,
        fixing_dates,
        PlainVanillaPayoff::new(option_type, 100.0),
        Exercise::european(today() + 360),
    )
    .unwrap()
}

#[test]
fn test_analytic_discrete_geometric_average_price() {
    // Clewlow and Strickland, "Implementing Derivatives Models", pp. 118-123
    let calculated =
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process(100.0, 0.03, 0.06, 0.20))
            .calculate(&clewlow_strickland_option(Call))
            .unwrap()
            .value;
    assert_close("price", calculated, 5.342_560_663_5, 1e-10);
    assert_close(
        "price vs QuantLib",
        calculated,
        5.342_560_663_499_417_8,
        1e-13,
    );
}

#[test]
fn test_analytic_discrete_geometric_average_strike() {
    let engine =
        AnalyticDiscreteGeometricAverageStrikeAsianEngine::new(process(100.0, 0.03, 0.06, 0.20));
    let calculated = engine
        .calculate(&clewlow_strickland_option(Call))
        .unwrap()
        .value;
    assert_close("strike", calculated, 4.97109, 1e-5);
    assert_close(
        "strike vs QuantLib",
        calculated,
        4.971_092_526_326_877_7,
        1e-13,
    );
    let put = engine
        .calculate(&clewlow_strickland_option(Put))
        .unwrap()
        .value;
    assert_close(
        "strike put vs QuantLib",
        put,
        3.349_505_114_382_900_2,
        1e-13,
    );
}

/// Haug's Turnbull-Wakeman cases (Table 4-28, p. 201): `(type, strike,
/// slope, Haug's value, QuantLib 1.44's value, delta and gamma)`.
#[rustfmt::skip]
const TURNBULL_WAKEMAN: [(OptionType, Real, Slope, Real, [Real; 3]); 30] = [
    (Call,  80.0, Slope::Flat, 19.5152, [19.515_237_695_425_185, 0.971_882_843_759_776_52, 0.001_223_255_577_803_566_6]),
    (Call,  80.0, Slope::Up,   19.5063, [19.506_283_780_964_509, 0.975_248_310_393_631_25, 4.271_307_355_610_475_2e-5]),
    (Call,  80.0, Slope::Down, 19.5885, [19.588_762_327_763_369, 0.955_895_169_629_167_1,  0.004_215_442_383_283_398_7]),
    (Put,   80.0, Slope::Flat,  0.0090, [0.009_039_454_858_542_262_2, -0.003_427_068_268_556_134_9, 0.001_223_255_577_803_566_6]),
    (Put,   80.0, Slope::Up,    0.0001, [8.554_039_785_065_796_1e-5, -6.160_163_470_139_991_2e-5, 4.271_307_355_610_475_2e-5]),
    (Put,   80.0, Slope::Down,  0.0823, [0.082_564_087_196_719_121, -0.019_414_742_399_165_408, 0.004_215_442_383_283_398_7]),
    (Call,  90.0, Slope::Flat, 10.1437, [10.144_113_149_518_981, 0.880_049_056_640_504_03, 0.020_006_149_522_379_328]),
    (Call,  90.0, Slope::Up,    9.8313, [9.831_294_758_274_431_4, 0.942_188_148_187_115_38, 0.012_533_474_764_655_347]),
    (Call,  90.0, Slope::Down, 10.7062, [10.707_516_630_484_22, 0.820_588_693_968_219_65, 0.021_149_427_547_865_082]),
    (Put,   90.0, Slope::Flat,  0.3906, [0.391_014_029_235_653_09, -0.095_260_855_387_828_622, 0.020_006_149_522_379_328]),
    (Put,   90.0, Slope::Up,    0.0782, [0.078_195_637_991_098_521, -0.033_121_763_841_217_233, 0.012_533_474_764_655_347]),
    (Put,   90.0, Slope::Down,  0.9531, [0.954_417_510_200_886_61, -0.154_721_218_060_112_94, 0.021_149_427_547_865_082]),
    (Call, 100.0, Slope::Flat,  3.2700, [3.271_091_033_074_426_9, 0.504_010_411_179_538_15, 0.046_227_553_652_849_807]),
    (Call, 100.0, Slope::Up,    2.2819, [2.281_982_733_480_084, 0.499_064_869_681_566_88, 0.066_304_653_928_660_223]),
    (Call, 100.0, Slope::Down,  4.3370, [4.339_136_908_682_850_6, 0.509_350_640_557_580_5, 0.034_817_771_956_783_74]),
    (Put,  100.0, Slope::Flat,  3.2700, [3.271_091_033_074_426_9, -0.471_299_500_848_794_46, 0.046_227_553_652_849_807]),
    (Put,  100.0, Slope::Up,    2.2819, [2.281_982_733_480_076_9, -0.476_245_042_346_765_73, 0.066_304_653_928_660_223]),
    (Put,  100.0, Slope::Down,  4.3370, [4.339_136_908_682_843_5, -0.465_959_271_470_752_17, 0.034_817_771_956_783_74]),
    (Call, 110.0, Slope::Flat,  0.5515, [0.552_040_392_309_205_65, 0.134_169_119_584_412_72, 0.025_507_390_550_546_051]),
    (Call, 110.0, Slope::Up,    0.1314, [0.131_440_240_660_076_37, 0.053_930_865_888_561_733, 0.018_575_090_361_701_345]),
    (Call, 110.0, Slope::Down,  1.2429, [1.244_518_814_578_592_1, 0.207_071_676_771_077_05, 0.025_354_285_439_661_561]),
    (Put,  110.0, Slope::Flat, 10.3046, [10.305_139_512_592_532, -0.841_140_792_443_919_93, 0.025_507_390_550_546_051]),
    (Put,  110.0, Slope::Up,    9.8845, [9.884_539_360_943_392_7, -0.921_379_046_139_770_95, 0.018_575_090_361_701_345]),
    (Put,  110.0, Slope::Down, 10.9960, [10.997_617_934_861_925, -0.768_238_235_257_255_54, 0.025_354_285_439_661_561]),
    (Call, 120.0, Slope::Flat,  0.0479, [0.048_031_028_533_108_547, 0.016_337_748_771_866_965, 0.004_828_361_869_060_188_2]),
    (Call, 120.0, Slope::Up,    0.0016, [0.001_624_879_706_623_532_6, 0.001_013_106_399_298_207_1, 0.000_579_730_491_266_641_61]),
    (Call, 120.0, Slope::Down,  0.2547, [0.255_286_909_850_357_96, 0.055_840_564_961_777_271, 0.010_036_703_508_688_898]),
    (Put,  120.0, Slope::Flat, 19.5541, [19.554_229_269_099_761, -0.958_972_163_256_465_5, 0.004_828_361_869_060_188_2]),
    (Put,  120.0, Slope::Up,   19.5078, [19.507_823_120_273_276, -0.974_296_805_629_034_31, 0.000_579_730_491_266_641_61]),
    (Put,  120.0, Slope::Down, 19.7609, [19.761_485_150_416_998, -0.919_469_347_066_555_36, 0.010_036_703_508_688_898]),
];

#[derive(Debug, Clone, Copy)]
enum Slope {
    Flat,
    Up,
    Down,
}

#[test]
fn test_turnbull_wakeman_asian_engine() {
    // 26 weekly fixings from one week to half a year; b = 0, r = 5%
    let (fixings, first, expiry, base_vol, vol_slope) = (26_usize, 1.0 / 52.0, 0.5, 0.2, 0.005);
    let dt = (expiry - first) / (fixings - 1) as Real;
    let fixing_dates: Vec<Date> = (0..fixings)
        .map(|i| today() + days(i as Real * dt + first))
        .collect();
    let rate = |r| Arc::new(FlatForward::continuous(today(), r, dc()).unwrap());
    let vol_curve = |slope: Slope| -> Arc<dyn BlackVolTermStructure> {
        let n = (fixings - 1) as Real;
        let vols = |sign: Real| -> Vec<Volatility> {
            (0..fixings)
                .map(|i| base_vol - sign * n * vol_slope + sign * i as Real * vol_slope)
                .collect()
        };
        match slope {
            Slope::Flat => Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                base_vol,
                dc(),
            )),
            // from 7.5% to 20%, and from 32.5% to 20%
            Slope::Up | Slope::Down => {
                let up = matches!(slope, Slope::Up);
                Arc::new(
                    BlackVarianceCurve::new(
                        today(),
                        &fixing_dates,
                        &vols(if up { 1.0 } else { -1.0 }),
                        dc(),
                        up,
                        BlackVolTimeExtrapolation::default(),
                    )
                    .unwrap(),
                )
            }
        }
    };
    let process_at = |spot: Real, slope| {
        Arc::new(GeneralizedBlackScholesProcess::new(
            SimpleQuote::new(spot).into_arc(),
            rate(0.05),
            rate(0.05),
            vol_curve(slope),
        ))
    };

    for (option_type, strike, slope, expected, [q_value, q_delta, q_gamma]) in TURNBULL_WAKEMAN {
        let option = DiscreteAveragingAsianOption::seasoned(
            Arithmetic,
            0.0,
            0,
            fixing_dates.clone(),
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(today() + days(expiry)),
        )
        .unwrap();
        let price = |spot| {
            TurnbullWakemanAsianEngine::new(process_at(spot, slope))
                .calculate(&option)
                .unwrap()
        };
        let results = price(100.0);
        let case = format!("{option_type} K={strike} {slope:?}");
        assert_close(&case, results.value, expected, 2.5e-3);

        // the analytic Greeks against bumped values
        let ds = 0.001;
        let (up, down) = (price(100.0 + ds).value, price(100.0 - ds).value);
        let delta = (up - down) / (2.0 * ds);
        let gamma = (up + down - 2.0 * results.value) / (ds * ds);
        assert_close(
            &format!("{case} delta"),
            results.delta.unwrap(),
            delta,
            1.0e-6,
        );
        assert_close(
            &format!("{case} gamma"),
            results.gamma.unwrap(),
            gamma,
            1.0e-6,
        );

        assert_rel(
            &format!("{case} vs QuantLib"),
            results.value,
            q_value,
            q_value,
            1e-13,
        );
        assert_rel(
            &format!("{case} delta vs QuantLib"),
            results.delta.unwrap(),
            q_delta,
            1.0,
            1e-13,
        );
        assert_rel(
            &format!("{case} gamma vs QuantLib"),
            results.gamma.unwrap(),
            q_gamma,
            1.0,
            1e-13,
        );
    }
}

/// Seasoned Turnbull-Wakeman: three fixings in the past (given as values),
/// five to come. The accrued average is 37.75: with a 40 strike the
/// effective strike is barely positive, with 37.75 or 30 it is zero or
/// negative, so a call is certain to be exercised and a put is worthless.
#[test]
fn test_turnbull_wakeman_seasoned_and_certain_exercise() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let fixing_dates: Vec<Date> = (-3..=4).map(|i| today() + 30 * i).collect();
    let engine = TurnbullWakemanAsianEngine::new(process);
    #[rustfmt::skip]
    let cases = [
        (100.0, Call, [2.232_616_350_949_260_5, 0.346_026_314_365_118_71, 0.030_657_508_976_109_915]),
        (100.0, Put,  [1.679_027_351_861_184_2, -0.270_870_852_809_929_12, 0.030_657_508_976_109_915]),
        (40.0,  Call, [59.479_977_161_417_416, 0.616_897_167_175_047_61, 0.0]),
        (40.0,  Put,  [0.0, 0.0, 0.0]),
        (30.0,  Call, [69.301_041_855_138_962, 0.616_897_167_175_047_5, 0.0]),
        (30.0,  Put,  [0.0, 0.0, 0.0]),
        (37.75, Call, [61.689_716_717_504_751, 0.616_897_167_175_047_5, 0.0]),
        (37.75, Put,  [0.0, 0.0, 0.0]),
    ];
    for (strike, option_type, [value, delta, gamma]) in cases {
        let option = DiscreteAveragingAsianOption::with_past_fixings(
            Arithmetic,
            fixing_dates.clone(),
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(today() + 130),
            vec![97.0, 101.0, 104.0],
        );
        let results = engine.calculate(&option).unwrap();
        let case = format!("{option_type} K={strike}");
        assert_rel(&case, results.value, value, value, 1e-13);
        assert_rel(
            &format!("{case} delta"),
            results.delta.unwrap(),
            delta,
            1.0,
            1e-13,
        );
        assert_rel(
            &format!("{case} gamma"),
            results.gamma.unwrap(),
            gamma,
            1.0,
            1e-13,
        );
        // the accrued average is the past fixings' sum over all eight
        assert_close(
            "accrued",
            results.additional_results["accrued"],
            (97.0 + 101.0 + 104.0) / 8.0,
            1e-14,
        );
        assert_eq!(
            results.additional_results["effective_strike"],
            strike - results.additional_results["accrued"]
        );
    }
}

type LevyData = (
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    i32,
    i32,
    Real,
    Real,
);

/// Haug's Levy cases (pp. 99-100): `(type, spot, current average, strike,
/// q, r, vol, length, elapsed days, Haug's value, QuantLib 1.44's value)`.
#[rustfmt::skip]
const LEVY: [LevyData; 20] = [
    (Call, 6.80, 6.80, 6.90, 0.09, 0.07, 0.14, 180, 0, 0.0944, 0.094_415_780_661_800_23),
    (Put,  6.80, 6.80, 6.90, 0.09, 0.07, 0.14, 180, 0, 0.2237, 0.223_697_744_201_771_8),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 0, 7.0544, 7.054_356_499_323_915_8),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 90, 5.6731, 5.673_141_049_907_947_3),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 180, 5.0806, 5.080_603_442_616_293_8),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 0, 10.1213, 10.121_289_915_231_38),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 90, 6.9705, 6.970_531_339_020_720_7),
    (Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 180, 5.1411, 5.141_070_854_991_422_6),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 0, 3.7845, 3.784_531_582_151_558_4),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 90, 1.9964, 1.996_405_401_893_888_2),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 180, 0.6722, 0.672_215_013_172_724_7),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 0, 7.5038, 7.503_772_142_448_475_8),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 90, 4.0687, 4.068_744_882_390_980_4),
    (Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 180, 1.4222, 1.422_226_240_781_178_3),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 0, 1.6729, 1.672_874_956_122_640_8),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 90, 0.3565, 0.356_492_112_868_384_23),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 180, 0.0004, 0.000_439_432_635_952_308_19),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 0, 5.4071, 5.407_128_113_078_819_4),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 90, 2.1359, 2.135_935_553_203_584_2),
    (Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 180, 0.1552, 0.155_242_328_702_865_7),
];

#[test]
fn test_levy_engine() {
    for (option_type, spot, average, strike, q, r, v, length, elapsed, expected, quantlib) in LEVY {
        let start_date = today() - elapsed;
        let option = ContinuousAveragingAsianOption::seasoned(
            Arithmetic,
            start_date,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(start_date + length),
        );
        let calculated = ContinuousArithmeticAsianLevyEngine::new(process(spot, q, r, v))
            .with_current_average(SimpleQuote::new(average).into_arc())
            .calculate(&option)
            .unwrap()
            .value;
        let case = format!("{option_type} K={strike} vol={v} elapsed={elapsed}");
        assert_close(&case, calculated, expected, 1.0e-4);
        assert_rel(
            &format!("{case} vs QuantLib"),
            calculated,
            quantlib,
            quantlib,
            1e-13,
        );
    }
}

/// With r = q the formulas take their zero-carry limits.
#[test]
fn test_levy_engine_zero_carry_and_engine_start_date() {
    let process = process(100.0, 0.05, 0.05, 0.3);
    let payoff = PlainVanillaPayoff::new(Put, 102.0);
    let exercise = Exercise::european(today() + 200);
    let average = SimpleQuote::new(99.0).into_arc();
    let expected = 5.094_422_399_313_501_2;

    let option = ContinuousAveragingAsianOption::seasoned(
        Arithmetic,
        today() - 60,
        payoff,
        exercise.clone(),
    );
    let calculated = ContinuousArithmeticAsianLevyEngine::new(Arc::clone(&process))
        .with_current_average(average.clone())
        .calculate(&option)
        .unwrap()
        .value;
    assert_rel("zero carry", calculated, expected, expected, 1e-13);

    // the engine's start date stands in for the option's, which wins
    let fresh = ContinuousAveragingAsianOption::new(Arithmetic, payoff, exercise);
    let engine = ContinuousArithmeticAsianLevyEngine::new(Arc::clone(&process))
        .with_current_average(average)
        .with_start_date(today() - 60);
    assert_eq!(engine.calculate(&fresh).unwrap().value, calculated);
    let engine_today = engine.clone().with_start_date(today());
    assert_eq!(engine_today.calculate(&option).unwrap().value, calculated);
}

/// C++ `testContinuousSeasonedAsianOptions`: curves from the settlement
/// date two days after the evaluation date, Actual/365 Fixed.
#[test]
fn test_continuous_seasoned_asian_options() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let settlement = Date::new(17, Month::November, 2025).unwrap();
    let process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(100.0).into_arc(),
            Arc::new(FlatForward::continuous(settlement, 0.03, dc.clone()).unwrap()),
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
    let payoff = PlainVanillaPayoff::new(Put, 100.0);
    let exercise = Exercise::european(Date::new(17, Month::November, 2026).unwrap());
    let start = Date::new(17, Month::August, 2025).unwrap();
    let price = |start_date, average| {
        ContinuousArithmeticAsianLevyEngine::new(Arc::clone(&process))
            .with_current_average(SimpleQuote::new(average).into_arc())
            .calculate(&ContinuousAveragingAsianOption::seasoned(
                Arithmetic,
                start_date,
                payoff,
                exercise.clone(),
            ))
            .unwrap()
            .value
    };

    let fresh = price(settlement, 0.0);
    let seasoned = price(start, 98.5);
    let seasoned_high = price(start, 102.0);
    // seasoned below the strike is worth less than fresh for a put, and a
    // higher average less still
    assert!(seasoned < fresh, "{seasoned} vs {fresh}");
    assert!(seasoned_high < seasoned, "{seasoned_high} vs {seasoned}");
    assert_rel("fresh", fresh, 3.715_734_307_266_103_5, 3.7, 1e-13);
    assert_rel("seasoned", seasoned, 3.103_640_142_870_261_8, 3.1, 1e-13);
    assert_rel(
        "seasoned high",
        seasoned_high,
        2.792_200_427_297_8,
        2.8,
        1e-13,
    );

    // the continuous geometric engine refuses seasoned options
    let geometric = ContinuousAveragingAsianOption::seasoned(Geometric, start, payoff, exercise);
    let error = AnalyticContinuousGeometricAveragePriceAsianEngine::new(process)
        .calculate(&geometric)
        .unwrap_err()
        .to_string();
    assert!(error.contains("seasoned continuous geometric Asian options not yet supported"));
}

#[test]
fn test_continuous_geometric_engine_errors() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let exercise = Exercise::european(today() + 360);
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let digital = CashOrNothingPayoff::new(Call, 100.0, 1.0);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();

    // continuous geometric
    let engine = AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process));
    assert!(
        err(engine.calculate(&ContinuousAveragingAsianOption::new(
            Arithmetic,
            call,
            exercise.clone()
        )))
        .contains("not a geometric average option")
    );
    assert!(
        err(engine.calculate(&ContinuousAveragingAsianOption::new(
            Geometric,
            call,
            american.clone()
        )))
        .contains("not an European Option")
    );
    assert!(
        err(engine.calculate(&ContinuousAveragingAsianOption::new(
            Geometric,
            digital,
            exercise.clone()
        )))
        .contains("non-plain payoff given")
    );
}

#[test]
fn test_discrete_engine_errors() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let exercise = Exercise::european(today() + 360);
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let fixings: Vec<Date> = (1..=4).map(|i| today() + 90 * i).collect();
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();

    // discrete geometric price
    let discrete = |average_type, payoff: PlainVanillaPayoff, exercise: Exercise| {
        DiscreteAveragingAsianOption::new(average_type, fixings.clone(), payoff, exercise)
    };
    let engine = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process));
    assert!(
        err(engine.calculate(&discrete(Geometric, call, american.clone())))
            .contains("not an European Option")
    );
    let no_fixings =
        DiscreteAveragingAsianOption::new(Geometric, Vec::new(), call, exercise.clone());
    assert!(err(engine.calculate(&no_fixings)).contains("no fixings given"));

    // discrete geometric strike
    let engine = AnalyticDiscreteGeometricAverageStrikeAsianEngine::new(Arc::clone(&process));
    assert!(
        err(engine.calculate(&discrete(Arithmetic, call, exercise.clone())))
            .contains("not a geometric average option")
    );
    assert!(
        err(engine.calculate(&discrete(Geometric, call, american.clone())))
            .contains("not an European option")
    );
    let seasoned = DiscreteAveragingAsianOption::seasoned(
        Geometric,
        100.0,
        1,
        fixings.clone(),
        call,
        exercise.clone(),
    )
    .unwrap();
    assert!(err(engine.calculate(&seasoned)).contains("past fixings currently not managed"));
    assert!(err(engine.calculate(&no_fixings)).contains("no fixing dates given"));

    // Turnbull-Wakeman
    let engine = TurnbullWakemanAsianEngine::new(Arc::clone(&process));
    assert!(
        err(engine.calculate(&discrete(Geometric, call, exercise.clone())))
            .contains("must be Arithmetic Average::Type")
    );
    assert!(
        err(engine.calculate(&discrete(Arithmetic, call, american.clone())))
            .contains("not a European Option")
    );
    let no_future =
        DiscreteAveragingAsianOption::new(Arithmetic, Vec::new(), call, exercise.clone());
    assert!(err(engine.calculate(&no_future)).contains("no future fixing dates given"));
}

#[test]
fn test_levy_engine_errors() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let exercise = Exercise::european(today() + 360);
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();

    let engine = ContinuousArithmeticAsianLevyEngine::new(Arc::clone(&process));
    let levy = |average_type, start: Option<Date>, exercise: Exercise| match start {
        Some(start) => {
            ContinuousAveragingAsianOption::seasoned(average_type, start, call, exercise)
        }
        None => ContinuousAveragingAsianOption::new(average_type, call, exercise),
    };
    assert!(
        err(engine.calculate(&levy(Geometric, Some(today()), exercise.clone())))
            .contains("not an Arithmetic average option")
    );
    assert!(
        err(engine.calculate(&levy(Arithmetic, Some(today()), american)))
            .contains("not an European Option")
    );
    assert!(
        err(engine.calculate(&levy(Arithmetic, None, exercise.clone())))
            .contains("start date not provided")
    );
    assert!(
        err(engine.calculate(&levy(Arithmetic, Some(today() + 1), exercise.clone())))
            .contains("start date must be earlier than or equal to reference date")
    );
    assert!(
        err(engine.calculate(&levy(Arithmetic, Some(today() - 30), exercise.clone())))
            .contains("current average required for seasoned option")
    );
    // an empty quote counts as no current average
    let empty = engine
        .clone()
        .with_current_average(SimpleQuote::empty().into_arc());
    assert!(
        err(empty.calculate(&levy(Arithmetic, Some(today() - 30), exercise.clone())))
            .contains("current average required for seasoned option")
    );
    // averaging starting today needs no current average
    assert!(
        engine
            .calculate(&levy(Arithmetic, Some(today()), exercise))
            .is_ok()
    );
}

#[test]
fn test_expired_options_are_worth_nothing() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let expired = Exercise::european(today() - 1);
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let continuous = ContinuousAveragingAsianOption::new(Geometric, call, expired.clone());
    let discrete =
        DiscreteAveragingAsianOption::new(Geometric, vec![today() - 10], call, expired.clone());
    let arithmetic =
        DiscreteAveragingAsianOption::new(Arithmetic, vec![today() - 10], call, expired.clone());
    let levy = ContinuousAveragingAsianOption::seasoned(Arithmetic, today() - 30, call, expired);
    assert_eq!(
        AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
            .calculate(&continuous)
            .unwrap()
            .value,
        0.0
    );
    for value in [
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
            .calculate(&discrete)
            .unwrap()
            .value,
        AnalyticDiscreteGeometricAverageStrikeAsianEngine::new(Arc::clone(&process))
            .calculate(&discrete)
            .unwrap()
            .value,
        TurnbullWakemanAsianEngine::new(Arc::clone(&process))
            .calculate(&arithmetic)
            .unwrap()
            .value,
        ContinuousArithmeticAsianLevyEngine::new(process)
            .calculate(&levy)
            .unwrap()
            .value,
    ] {
        assert_eq!(value, 0.0);
    }
}

/// Three past fixings given as values (so the past average is a real
/// average) and four to come, against QuantLib 1.44: value, delta, gamma,
/// theta, rho, dividend rho, vega and strike sensitivity.
#[test]
fn test_discrete_geometric_with_several_past_fixings() {
    let fixing_dates: Vec<Date> = [-60, -30, -10, 30, 60, 90, 120]
        .into_iter()
        .map(|d| today() + d)
        .collect();
    let engine =
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process(100.0, 0.02, 0.05, 0.3));
    #[rustfmt::skip]
    let cases = [
        (Call, [2.556_088_207_432_678_1, 0.282_118_340_477_151_73, 0.017_824_575_978_690_86, -8.739_609_801_470_663_8,
                4.989_934_799_026_550_6, -5.877_465_426_607_342_3, 7.914_460_083_015_793_4, -0.463_511_102_733_355_88]),
        (Put,  [2.806_631_269_020_597_2, -0.283_659_477_380_422_08, 0.020_249_338_055_223_318, -8.120_892_129_257_542_9,
                -6.884_097_191_613_156_1, 5.909_572_445_425_448_4, 9.935_095_146_792_843_2, 0.519_277_621_887_073_27]),
    ];
    for (option_type, expected) in cases {
        let option = DiscreteAveragingAsianOption::with_past_fixings(
            Geometric,
            fixing_dates.clone(),
            PlainVanillaPayoff::new(option_type, 101.0),
            Exercise::european(today() + 125),
            vec![98.0, 102.0, 105.0],
        );
        let r = engine.calculate(&option).unwrap();
        let calculated = [
            r.value,
            r.delta.unwrap(),
            r.gamma.unwrap(),
            r.theta.unwrap(),
            r.rho.unwrap(),
            r.dividend_rho.unwrap(),
            r.vega.unwrap(),
            r.strike_sensitivity.unwrap(),
        ];
        for (i, (c, e)) in calculated.into_iter().zip(expected).enumerate() {
            assert_rel(&format!("{option_type} result {i}"), c, e, e, 1e-13);
        }
    }
}

/// At zero volatility the average is certain: an in-the-money call is its
/// discounted forward payoff, an out-of-the-money one is worthless, and
/// vega is zero (QuantLib 1.44's values).
#[test]
fn test_discrete_geometric_at_zero_volatility() {
    let engine =
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process(100.0, 0.02, 0.05, 0.0));
    for (strike, value, delta) in [
        (90.0, 10.856_517_864_154_545, 0.986_344_099_467_044_82),
        (110.0, 0.0, 0.0),
    ] {
        let option = DiscreteAveragingAsianOption::new(
            Geometric,
            vec![today() + 90, today() + 180],
            PlainVanillaPayoff::new(Call, strike),
            Exercise::european(today() + 180),
        );
        let r = engine.calculate(&option).unwrap();
        assert_rel(&format!("K={strike} value"), r.value, value, value, 1e-13);
        assert_rel(
            &format!("K={strike} delta"),
            r.delta.unwrap(),
            delta,
            1.0,
            1e-13,
        );
        assert_eq!(r.vega, Some(0.0));
    }
}

/// An option expiring today is not expired (as in the other analytic
/// engines here; C++ counts it as expired and returns 0): the average of
/// fixings up to today is known, so the engines give its intrinsic value.
#[test]
fn test_options_expiring_today() {
    let process = process(100.0, 0.02, 0.05, 0.3);
    let exercise = Exercise::european(today());
    let call = PlainVanillaPayoff::new(Call, 90.0);

    let continuous = ContinuousAveragingAsianOption::new(Geometric, call, exercise.clone());
    let value = AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
        .calculate(&continuous)
        .unwrap()
        .value;
    assert_close("continuous", value, 10.0, 1e-12);

    // one fixing today: the average is the spot
    let discrete = DiscreteAveragingAsianOption::new(Geometric, vec![today()], call, exercise);
    let value = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
        .calculate(&discrete)
        .unwrap()
        .value;
    assert_close("discrete price", value, 10.0, 1e-12);
    // spot against the average of a single fixing today: worth nothing
    let value = AnalyticDiscreteGeometricAverageStrikeAsianEngine::new(process)
        .calculate(&discrete)
        .unwrap()
        .value;
    assert_eq!(value, 0.0);
}

/// Levy on its last day: the average so far is the whole average, so a
/// put struck at 102 on an average of 99 is worth its intrinsic 3.
#[test]
fn test_levy_engine_expiring_today_and_debug() {
    let engine = ContinuousArithmeticAsianLevyEngine::new(process(100.0, 0.02, 0.05, 0.3))
        .with_current_average(SimpleQuote::new(99.0).into_arc())
        .with_start_date(today() - 30);
    let option = ContinuousAveragingAsianOption::new(
        Arithmetic,
        PlainVanillaPayoff::new(Put, 102.0),
        Exercise::european(today()),
    );
    assert_close("put", engine.calculate(&option).unwrap().value, 3.0, 1e-14);
    let call = ContinuousAveragingAsianOption::new(
        Arithmetic,
        PlainVanillaPayoff::new(Call, 97.5),
        Exercise::european(today()),
    );
    assert_close("call", engine.calculate(&call).unwrap().value, 1.5, 1e-14);
    let debug = format!("{engine:?}");
    assert!(
        debug.contains("ContinuousArithmeticAsianLevyEngine"),
        "{debug}"
    );
    assert!(debug.contains("current_average: true"), "{debug}");
}

/// Turnbull-Wakeman on its last day: one past fixing of 96 and one today at
/// the spot of 100 average to 98, so a 90 call is worth 8 and moves by half
/// the spot.
#[test]
fn test_turnbull_wakeman_expiring_today() {
    let engine = TurnbullWakemanAsianEngine::new(process(100.0, 0.02, 0.05, 0.3));
    let option = DiscreteAveragingAsianOption::with_past_fixings(
        Arithmetic,
        vec![today() - 10, today()],
        PlainVanillaPayoff::new(Call, 90.0),
        Exercise::european(today()),
        vec![96.0],
    );
    let results = engine.calculate(&option).unwrap();
    assert_close("value", results.value, 8.0, 1e-12);
    assert_close("delta", results.delta.unwrap(), 0.5, 1e-12);
    assert_eq!(results.additional_results["sigma"], 0.0);
}

// ---------------------------------------------------------------------------
// Monte Carlo engines (increment 2). Besides C++'s checks against published
// values, each value is checked against QuantLib 1.44's own for the same
// generator, seed and samples: the paths are the same, so the values agree
// to rounding.
// ---------------------------------------------------------------------------

/// Relative agreement with QuantLib's Monte Carlo values.
const MC_TOLERANCE: Real = 1e-11;

/// Levy's fixing schedule: `fixings` dates from `first` over `length` years
/// (C++ `timeToDays` on 360-day years).
fn levy_dates(first: Real, length: Real, fixings: usize) -> Vec<Date> {
    let dt = length / (fixings - 1) as Real;
    (0..fixings)
        .map(|i| today() + days(i as Real * dt + first))
        .collect()
}

fn levy_option(
    option_type: OptionType,
    strike: Real,
    dates: Vec<Date>,
) -> DiscreteAveragingAsianOption {
    let exercise = Exercise::european(*dates.last().unwrap());
    DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        0.0,
        0,
        dates,
        PlainVanillaPayoff::new(option_type, strike),
        exercise,
    )
    .unwrap()
}

#[test]
fn test_mc_discrete_geometric_average_price() {
    // Clewlow and Strickland again, by Sobol paths against the analytic value
    let process = process(100.0, 0.03, 0.06, 0.20);
    let option = clewlow_strickland_option(Call);
    let expected = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
        .calculate(&option)
        .unwrap()
        .value;
    let engine = McDiscreteGeometricAPEngine::<LowDiscrepancy>::new(
        Arc::clone(&process),
        McAccuracy::Samples(8191),
    )
    .unwrap();
    let results = engine.calculate(&option).unwrap();
    assert_close("Sobol", results.value, expected, 4.0e-3);
    assert_rel(
        "Sobol vs QuantLib",
        results.value,
        5.338_879_887_520_727_5,
        1.0,
        MC_TOLERANCE,
    );
    assert_eq!(results.error_estimate, None);

    // pseudo-random, antithetic, seeded; and to a tolerance without the bridge
    let engine = McDiscreteGeometricAPEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42)
    .with_antithetic_variate(true);
    let results = engine.calculate(&option).unwrap();
    assert_rel(
        "pseudo-random",
        results.value,
        5.248_107_810_201_508_6,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "error estimate",
        results.error_estimate.unwrap(),
        0.056_351_672_370_024_031,
        1.0,
        MC_TOLERANCE,
    );
    let engine = McDiscreteGeometricAPEngine::<PseudoRandom>::new(
        process,
        McAccuracy::Tolerance {
            tolerance: 0.02,
            max_samples: None,
        },
    )
    .unwrap()
    .with_seed(7)
    .with_brownian_bridge(false);
    let results = engine.calculate(&option).unwrap();
    assert_rel(
        "to tolerance",
        results.value,
        5.341_825_478_933_704_3,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "tolerance error",
        results.error_estimate.unwrap(),
        0.019_938_773_617_417_888,
        1.0,
        MC_TOLERANCE,
    );
}

/// Levy's put (strike 87, spot 90) for three first fixings and ten fixing
/// counts: Levy's values and QuantLib 1.44's Sobol values with the geometric
/// control variate (reproducible up to 26 fixings; see the test).
#[rustfmt::skip]
const LEVY_DISCRETE_PUT: [(Real, usize, Real, Real); 30] = [
    (0.0, 2, 1.3942835683, 1.394_467_252_627_233_9),
    (0.0, 4, 1.5852442983, 1.586_936_728_084_243_7),
    (0.0, 8, 1.66970673, 1.671_073_748_950_243_2),
    (0.0, 12, 1.6980019214, 1.698_925_230_001_876_7),
    (0.0, 26, 1.7255070456, 1.727_919_979_541_980_2),
    (0.0, 52, 1.7401553533, 1.739_968_384_121_659_6),
    (0.0, 100, 1.7478303712, 1.746_025_421_912_867_9),
    (0.0, 250, 1.7490291943, 1.750_051_402_419_083_2),
    (0.0, 500, 1.7515113291, 1.751_117_243_950_944_6),
    (0.0, 1000, 1.7537344885, 1.751_601_508_512_719),
    (1.0 / 12.0, 2, 1.8496053697, 1.847_692_931_294_706_1),
    (1.0 / 12.0, 4, 2.0111495205, 2.012_662_260_133_720_1),
    (1.0 / 12.0, 8, 2.0852138818, 2.086_840_197_858_844),
    (1.0 / 12.0, 12, 2.1105094397, 2.111_461_382_047_734_1),
    (1.0 / 12.0, 26, 2.1346526695, 2.137_199_164_033_913_4),
    (1.0 / 12.0, 52, 2.147489651, 2.147_827_824_765_950_6),
    (1.0 / 12.0, 100, 2.154728109, 2.153_305_397_888_627),
    (1.0 / 12.0, 250, 2.1564276565, 2.156_926_280_266_147_5),
    (1.0 / 12.0, 500, 2.1594238588, 2.157_746_604_166_769_9),
    (1.0 / 12.0, 1000, 2.1595367326, 2.158_213_822_309_084_3),
    (3.0 / 12.0, 2, 2.63315092584, 2.643_077_623_584_093_1),
    (3.0 / 12.0, 4, 2.76723962361, 2.776_930_947_323_176_9),
    (3.0 / 12.0, 8, 2.83124836881, 2.837_688_749_759_084_1),
    (3.0 / 12.0, 12, 2.84290301412, 2.858_111_614_815_447_5),
    (3.0 / 12.0, 26, 2.88179560417, 2.879_783_935_074_997_2),
    (3.0 / 12.0, 52, 2.88447044543, 2.888_439_128_342_538_8),
    (3.0 / 12.0, 100, 2.89985329603, 2.892_921_819_687_734),
    (3.0 / 12.0, 250, 2.90047296063, 2.895_865_450_691_536_2),
    (3.0 / 12.0, 500, 2.89813412160, 2.896_662_057_101_651),
    (3.0 / 12.0, 1000, 2.89703362437, 2.897_094_512_124_013_5),
];

/// QuantLib 1.44's Choi values (`lambda` 10, `2 << 12` points) for the
/// cases of `LEVY_DISCRETE_PUT` with fewer than 100 fixings.
const CHOI_LEVY_PUT: [Real; 18] = [
    1.3939809367498039,
    1.5864029544712235,
    1.6711062721191783,
    1.6992825505310898,
    1.730110103382698,
    1.7425951811230542,
    1.8475464099682415,
    2.0126742778658353,
    2.0869548330015406,
    2.1118335776269288,
    2.1397126678509317,
    2.1510604202775578,
    2.6433640268862888,
    2.7765342477132897,
    2.8377004617390531,
    2.8583325417208432,
    2.8828420430646804,
    2.8920628766407681,
];

/// Relative tolerance against QuantLib's Choi values.
const CHOI_TOLERANCE: Real = 1e-10;

/// C++ `testMCDiscreteArithmeticAveragePrice`, its Monte Carlo,
/// Turnbull-Wakeman and Choi checks (the FD check is a test of its own).
#[test]
fn test_mc_discrete_arithmetic_average_price() {
    let process = process(90.0, 0.06, 0.025, 0.13);
    let engine = McDiscreteArithmeticAPEngine::<LowDiscrepancy>::new(
        Arc::clone(&process),
        McAccuracy::Samples(2047),
    )
    .unwrap()
    .with_control_variate(true);
    let tw = TurnbullWakemanAsianEngine::new(Arc::clone(&process));
    let choi = ChoiAsianEngine::new(process)
        .with_lambda(10.0)
        .unwrap()
        .with_max_integration_steps(2 << 12);
    let mut choi_quantlib = CHOI_LEVY_PUT.iter();
    for (first, fixings, expected, quantlib) in LEVY_DISCRETE_PUT {
        let option = levy_option(Put, 87.0, levy_dates(first, 11.0 / 12.0, fixings));
        let case = format!("first={first} fixings={fixings}");
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close(&format!("{case} MC"), calculated, expected, 2.0e-2);
        // C++'s seed 0 draws the Sobol direction integers beyond Jaeckel's
        // tabulated dimensions from the process-wide seed generator, so with
        // more than 26 fixings the paths depend on what ran before
        if fixings <= 26 {
            assert_rel(
                &format!("{case} MC vs QuantLib"),
                calculated,
                quantlib,
                1.0,
                MC_TOLERANCE,
            );
        }
        let calculated = tw.calculate(&option).unwrap().value;
        assert_close(
            &format!("{case} Turnbull-Wakeman"),
            calculated,
            expected,
            3.0e-2,
        );
        if fixings < 100 {
            let calculated = choi.calculate(&option).unwrap().value;
            assert_close(&format!("{case} Choi"), calculated, expected, 3.0e-2);
            let quantlib = *choi_quantlib.next().unwrap();
            assert_rel(
                &format!("{case} Choi vs QuantLib"),
                calculated,
                quantlib,
                1.0,
                CHOI_TOLERANCE,
            );
        }
    }
    assert!(choi_quantlib.next().is_none());
}

/// A call struck at 95 with nine fixings from 0.1 years, exercised 20 days
/// after the last: pseudo-random paths with and without the control and
/// antithetic variates, and to a tolerance, against QuantLib 1.44.
#[test]
fn test_mc_discrete_arithmetic_engines_pseudo_random() {
    let process = process(100.0, 0.02, 0.05, 0.3);
    let dates = levy_dates(0.1, 0.65, 9);
    let exercise = Exercise::european(*dates.last().unwrap() + 20);
    let option = |option_type, strike| {
        DiscreteAveragingAsianOption::new(
            Arithmetic,
            dates.clone(),
            PlainVanillaPayoff::new(option_type, strike),
            exercise.clone(),
        )
    };
    let call = option(Call, 95.0);
    let samples = McAccuracy::Samples(3000);
    let check = |what: &str, results: OptionResults, value: Real, error: Real| {
        assert_rel(what, results.value, value, 1.0, MC_TOLERANCE);
        assert_rel(
            &format!("{what} error"),
            results.error_estimate.unwrap(),
            error,
            1.0,
            MC_TOLERANCE,
        );
    };

    let ap = McDiscreteArithmeticAPEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
        .unwrap()
        .with_seed(42);
    check(
        "plain",
        ap.calculate(&call).unwrap(),
        9.486_925_399_996_184_9,
        0.222_863_593_864_090_71,
    );
    let ap = ap.with_antithetic_variate(true).with_control_variate(true);
    check(
        "antithetic and control",
        ap.calculate(&call).unwrap(),
        9.660_909_153_290_711_9,
        0.006_136_179_135_376_638_1,
    );
    let ap = McDiscreteArithmeticAPEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McAccuracy::Tolerance {
            tolerance: 0.01,
            max_samples: None,
        },
    )
    .unwrap()
    .with_seed(11)
    .with_brownian_bridge(false);
    check(
        "to tolerance",
        ap.calculate(&call).unwrap(),
        9.690_727_379_846_567_4,
        0.009_998_408_793_925_122_1,
    );

    let strike = McDiscreteArithmeticASEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
        .unwrap()
        .with_seed(42);
    check(
        "average strike, antithetic",
        strike
            .clone()
            .with_antithetic_variate(true)
            .calculate(&call)
            .unwrap(),
        6.624_106_133_775_881_3,
        0.110_876_468_714_491_21,
    );
    let put = strike
        .with_brownian_bridge(false)
        .calculate(&option(Put, 95.0))
        .unwrap();
    assert_rel(
        "average strike put",
        put.value,
        5.373_507_557_843_439,
        1.0,
        MC_TOLERANCE,
    );
}

/// Levy's average-strike call (spot 90; the strike is the average): Levy's
/// values and QuantLib 1.44's Sobol values.
#[rustfmt::skip]
const LEVY_DISCRETE_STRIKE: [(Real, usize, Real, Real); 30] = [
    (0.0, 2, 1.51917595129, 1.515_151_550_601_737),
    (0.0, 4, 1.67940165674, 1.678_888_442_074_066_6),
    (0.0, 8, 1.75371215251, 1.754_338_305_222_345_6),
    (0.0, 12, 1.77595318693, 1.780_665_591_855_337_3),
    (0.0, 26, 1.81430536630, 1.808_834_770_386_027),
    (0.0, 52, 1.82269246898, 1.820_608_688_954_332_5),
    (0.0, 100, 1.83822402464, 1.825_704_113_404_265_7),
    (0.0, 250, 1.83875059026, 1.830_065_527_811_818_7),
    (0.0, 500, 1.83750703638, 1.830_293_522_765_086_1),
    (0.0, 1000, 1.83887181884, 1.830_293_522_765_086_1),
    (1.0 / 12.0, 2, 1.51154400089, 1.510_271_299_658_552_1),
    (1.0 / 12.0, 4, 1.67103508506, 1.663_173_609_080_195_6),
    (1.0 / 12.0, 8, 1.74529684070, 1.746_941_717_746_036_7),
    (1.0 / 12.0, 12, 1.76667074564, 1.770_414_838_525_396_4),
    (1.0 / 12.0, 26, 1.80528400613, 1.800_118_801_266_543_7),
    (1.0 / 12.0, 52, 1.81400883891, 1.810_950_712_674_822_8),
    (1.0 / 12.0, 100, 1.82922901451, 1.815_497_916_014_776_2),
    (1.0 / 12.0, 250, 1.82937111773, 1.819_932_018_072_008_7),
    (1.0 / 12.0, 500, 1.82826193186, 1.820_191_784_621_098),
    (1.0 / 12.0, 1000, 1.82967846654, 1.820_191_784_621_098),
    (3.0 / 12.0, 2, 1.49648170891, 1.494_914_785_326_928_5),
    (3.0 / 12.0, 4, 1.65443100462, 1.643_043_823_943_469_3),
    (3.0 / 12.0, 8, 1.72817806731, 1.726_995_627_282_010_4),
    (3.0 / 12.0, 12, 1.74877367895, 1.749_818_426_998_532_8),
    (3.0 / 12.0, 26, 1.78733801988, 1.778_642_545_292_059_8),
    (3.0 / 12.0, 52, 1.79624826757, 1.789_924_647_873_117_4),
    (3.0 / 12.0, 100, 1.81114186876, 1.794_545_597_239_606_3),
    (3.0 / 12.0, 250, 1.81101152587, 1.798_756_897_185_297_2),
    (3.0 / 12.0, 500, 1.81002311939, 1.799_048_125_193_249_3),
    (3.0 / 12.0, 1000, 1.81145760308, 1.799_048_125_193_249_3),
];

/// C++ `testMCDiscreteArithmeticAverageStrike`. With 500 and 1000 fixings
/// the dates, rounded to whole days, are the same, hence the same values.
#[test]
fn test_mc_discrete_arithmetic_average_strike() {
    let engine = McDiscreteArithmeticASEngine::<LowDiscrepancy>::new(
        process(90.0, 0.06, 0.025, 0.13),
        McAccuracy::Samples(1023),
    )
    .unwrap()
    .with_seed(3_456_789);
    for (first, fixings, expected, quantlib) in LEVY_DISCRETE_STRIKE {
        let option = levy_option(Call, 87.0, levy_dates(first, 11.0 / 12.0, fixings));
        let case = format!("first={first} fixings={fixings}");
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close(&case, calculated, expected, 2.0e-2);
        assert_rel(
            &format!("{case} vs QuantLib"),
            calculated,
            quantlib,
            1.0,
            MC_TOLERANCE,
        );
    }
}

/// C++ `testMCDiscreteArithmeticAverageStrikeExerciseDate`: with r = q = 0
/// a later exercise is worth more, because the paths run on to it.
#[test]
fn test_mc_discrete_arithmetic_average_strike_exercise_date() {
    let engine = McDiscreteArithmeticASEngine::<LowDiscrepancy>::new(
        process(90.0, 0.0, 0.0, 0.2),
        McAccuracy::Samples(8191),
    )
    .unwrap()
    .with_seed(42);
    let fixing_dates: Vec<Date> = (0..=6)
        .map(|i| today() + Period::new(i, TimeUnit::Months))
        .collect();
    let last = *fixing_dates.last().unwrap();
    let price = |exercise_date| {
        engine
            .calculate(&DiscreteAveragingAsianOption::new(
                Arithmetic,
                fixing_dates.clone(),
                PlainVanillaPayoff::new(Call, 90.0),
                Exercise::european(exercise_date),
            ))
            .unwrap()
            .value
    };
    let at_last_fixing = price(last);
    let later = price(last + Period::new(3, TimeUnit::Months));
    assert!(later > at_last_fixing, "{later} vs {at_last_fixing}");
    assert_rel(
        "at last fixing",
        at_last_fixing,
        2.841_008_179_030_788,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "three months later",
        later,
        4.605_836_061_468_378,
        1.0,
        MC_TOLERANCE,
    );
}

/// `testPastFixings`' put struck at 100, a year out, on monthly fixings
/// from `from` months; `past` of them in the past with `accumulator`.
fn past_fixings_option(
    average_type: AverageType,
    accumulator: Real,
    past: usize,
    from: i32,
) -> DiscreteAveragingAsianOption {
    DiscreteAveragingAsianOption::seasoned(
        average_type,
        accumulator,
        past,
        monthly_from(from),
        PlainVanillaPayoff::new(Put, 100.0),
        Exercise::european(today() + Period::new(1, TimeUnit::Years)),
    )
    .unwrap()
}

/// Monthly dates from `from` months to a year after today.
fn monthly_from(from: i32) -> Vec<Date> {
    (from..=12)
        .map(|i| today() + Period::new(i, TimeUnit::Months))
        .collect()
}

/// C++ `testPastFixings`, arithmetic half: past fixings change the Monte
/// Carlo prices, and giving them as values matches giving their sum.
#[test]
fn test_past_fixings_arithmetic() {
    let process = process(100.0, 0.03, 0.06, 0.20);
    let payoff = PlainVanillaPayoff::new(Put, 100.0);
    let exercise = Exercise::european(today() + Period::new(1, TimeUnit::Years));
    let monthly = monthly_from;
    let option1 = past_fixings_option(Arithmetic, 0.0, 0, 0);
    let option2 = past_fixings_option(Arithmetic, 2.0 * 100.0 * 0.8, 2, -2);
    let samples = McAccuracy::Samples(2047);

    let engine =
        McDiscreteArithmeticAPEngine::<LowDiscrepancy>::new(Arc::clone(&process), samples).unwrap();
    let price1 = engine.calculate(&option1).unwrap().value;
    let price2 = engine.calculate(&option2).unwrap().value;
    assert!(
        (price1 - price2).abs() > 1e-6,
        "arithmetic average price: {price1} vs {price2}"
    );
    assert_rel(
        "unseasoned",
        price1,
        3.635_716_519_588_235_9,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "seasoned",
        price2,
        4.464_917_943_174_344_3,
        1.0,
        MC_TOLERANCE,
    );

    // the past fixings as values
    let option1a =
        DiscreteAveragingAsianOption::new(Arithmetic, monthly(0), payoff, exercise.clone());
    let option2a = DiscreteAveragingAsianOption::with_past_fixings(
        Arithmetic,
        monthly(-2),
        payoff,
        exercise.clone(),
        vec![80.0, 80.0],
    );
    assert_close(
        "unseasoned as values",
        engine.calculate(&option1a).unwrap().value,
        price1,
        1e-8,
    );
    assert_close(
        "seasoned as values",
        engine.calculate(&option2a).unwrap().value,
        price2,
        1e-8,
    );

    let engine =
        McDiscreteArithmeticASEngine::<LowDiscrepancy>::new(Arc::clone(&process), samples).unwrap();
    let price1 = engine.calculate(&option1).unwrap().value;
    let price2 = engine.calculate(&option2).unwrap().value;
    assert!(
        (price1 - price2).abs() > 1e-6,
        "arithmetic average strike: {price1} vs {price2}"
    );
    assert_rel(
        "strike unseasoned",
        price1,
        3.670_023_179_533_167,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "strike seasoned",
        price2,
        2.804_529_865_961_023_4,
        1.0,
        MC_TOLERANCE,
    );
}

/// C++ `testPastFixings`, geometric half: the analytic and Monte Carlo
/// engines.
#[test]
fn test_past_fixings_geometric() {
    let process = process(100.0, 0.03, 0.06, 0.20);
    let samples = McAccuracy::Samples(2047);
    let option3 = past_fixings_option(Geometric, 1.0, 0, 0);
    let option4 = past_fixings_option(Geometric, 100.0 * 100.0, 2, -2);
    let analytic = AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process));
    let price3 = analytic.calculate(&option3).unwrap().value;
    let price4 = analytic.calculate(&option4).unwrap().value;
    assert!(
        (price3 - price4).abs() > 1e-6,
        "analytic geometric: {price3} vs {price4}"
    );
    assert_rel(
        "analytic unseasoned",
        price3,
        3.774_474_024_926_671_5,
        1.0,
        1e-13,
    );
    assert_rel(
        "analytic seasoned",
        price4,
        3.300_645_248_273_196_9,
        1.0,
        1e-13,
    );

    let engine = McDiscreteGeometricAPEngine::<LowDiscrepancy>::new(process, samples).unwrap();
    let price3 = engine.calculate(&option3).unwrap().value;
    let price4 = engine.calculate(&option4).unwrap().value;
    assert!(
        (price3 - price4).abs() > 1e-6,
        "MC geometric: {price3} vs {price4}"
    );
    assert_rel(
        "MC geometric unseasoned",
        price3,
        3.777_021_206_112_601_2,
        1.0,
        MC_TOLERANCE,
    );
    assert_rel(
        "MC geometric seasoned",
        price4,
        3.302_285_709_761_431_3,
        1.0,
        MC_TOLERANCE,
    );
}

/// C++ `testPastFixingsModelDependency`: two past fixings at the spot leave
/// a call struck at 20 certain to be exercised and a put worthless; the
/// Turnbull-Wakeman Greeks match bumped values.
#[test]
fn test_past_fixings_model_dependency() {
    let market = |spot| process(spot, 0.03, 0.06, 0.20);
    let weeks = |n: i32| Period::new(n, TimeUnit::Weeks);
    let fixing_dates = vec![
        today() - weeks(6),
        today() - weeks(2),
        today() + weeks(2),
        today() + weeks(6),
    ];
    let exercise = Exercise::european(today() + weeks(6));
    let option = |option_type| {
        DiscreteAveragingAsianOption::with_past_fixings(
            Arithmetic,
            fixing_dates.clone(),
            PlainVanillaPayoff::new(option_type, 20.0),
            exercise.clone(),
            vec![100.0, 100.0],
        )
    };
    let (call, put) = (option(Call), option(Put));
    let process = market(100.0);
    let forward = |date| {
        100.0 * process.dividend_yield().discount(date, false).unwrap()
            / process.risk_free_rate().discount(date, false).unwrap()
    };
    let expected_call = process
        .risk_free_rate()
        .discount(today() + weeks(6), false)
        .unwrap()
        * ((100.0 + 100.0 + forward(fixing_dates[2]) + forward(fixing_dates[3])) / 4.0 - 20.0);
    let engine = TurnbullWakemanAsianEngine::new(Arc::clone(&process));
    let call_results = engine.calculate(&call).unwrap();
    let put_results = engine.calculate(&put).unwrap();
    assert_close("call", call_results.value, expected_call, 1e-12);
    assert_eq!(put_results.value, 0.0);

    let ds = 0.001;
    for (what, option, results) in [("call", &call, call_results), ("put", &put, put_results)] {
        let up = TurnbullWakemanAsianEngine::new(market(100.0 + ds))
            .calculate(option)
            .unwrap()
            .value;
        let down = TurnbullWakemanAsianEngine::new(market(100.0 - ds))
            .calculate(option)
            .unwrap()
            .value;
        let delta = (up - down) / (2.0 * ds);
        let gamma = (up + down - 2.0 * results.value) / (ds * ds);
        assert_close(
            &format!("{what} delta"),
            results.delta.unwrap(),
            delta,
            1e-8,
        );
        assert_close(
            &format!("{what} gamma"),
            results.gamma.unwrap(),
            gamma,
            1e-8,
        );
    }
}

/// C++ `testAllFixingsInThePast`: the Monte Carlo engines refuse an option
/// whose fixings are all past (C++ throws `PastFixingsOnly`), and the Choi
/// engine refuses fixing dates in the past, also on the last fixing date.
#[test]
fn test_all_fixings_in_the_past() {
    let process = process(100.0, 0.005, 0.01, 0.20);
    let exercise_date = today() + Period::new(2, TimeUnit::Weeks);
    let start = exercise_date - Period::new(1, TimeUnit::Years);
    let fixing_dates: Vec<Date> = (0..12)
        .map(|i| start + Period::new(i, TimeUnit::Months))
        .collect();
    let payoff = PlainVanillaPayoff::new(Put, 100.0);
    let exercise = Exercise::european(exercise_date);
    let option = |average_type, accumulator| {
        DiscreteAveragingAsianOption::seasoned(
            average_type,
            accumulator,
            12,
            fixing_dates.clone(),
            payoff,
            exercise.clone(),
        )
        .unwrap()
    };
    let arithmetic = option(Arithmetic, 12.0 * 100.0);
    let geometric = option(Geometric, 100.0_f64.powi(12));
    let samples = McAccuracy::Samples(2047);
    let errors = [
        McDiscreteArithmeticAPEngine::<LowDiscrepancy>::new(Arc::clone(&process), samples)
            .unwrap()
            .calculate(&arithmetic),
        McDiscreteArithmeticASEngine::<LowDiscrepancy>::new(Arc::clone(&process), samples)
            .unwrap()
            .calculate(&arithmetic),
        McDiscreteGeometricAPEngine::<LowDiscrepancy>::new(process, samples)
            .unwrap()
            .calculate(&geometric),
    ];
    for error in errors {
        assert!(
            error
                .unwrap_err()
                .to_string()
                .contains("all fixings are in the past")
        );
    }
    for reference in [today(), *fixing_dates.last().unwrap()] {
        let choi = ChoiAsianEngine::new(market(reference, 100.0, 0.005, 0.01, 0.20));
        let error = choi.calculate(&arithmetic).unwrap_err().to_string();
        assert!(
            error.contains("first fixing date is in the past"),
            "{error}"
        );
    }
}

#[test]
fn test_mc_engine_errors_and_expiry() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let fixings: Vec<Date> = (1..=4).map(|i| today() + 90 * i).collect();
    let exercise = Exercise::european(today() + 360);
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let option = |average_type, payoff: PlainVanillaPayoff, exercise: Exercise| {
        DiscreteAveragingAsianOption::new(average_type, fixings.clone(), payoff, exercise)
    };
    let digital = DiscreteAveragingAsianOption::new(
        Arithmetic,
        fixings.clone(),
        CashOrNothingPayoff::new(Call, 100.0, 1.0),
        exercise.clone(),
    );
    let samples = McAccuracy::Samples(100);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    let ap =
        McDiscreteArithmeticAPEngine::<PseudoRandom>::new(Arc::clone(&process), samples).unwrap();
    let as_ =
        McDiscreteArithmeticASEngine::<PseudoRandom>::new(Arc::clone(&process), samples).unwrap();
    let gp =
        McDiscreteGeometricAPEngine::<PseudoRandom>::new(Arc::clone(&process), samples).unwrap();

    assert!(
        err(ap.calculate(&option(Geometric, call, exercise.clone())))
            .contains("must be Arithmetic Average::Type")
    );
    assert!(
        err(as_.calculate(&option(Geometric, call, exercise.clone())))
            .contains("must be Arithmetic Average::Type")
    );
    assert!(
        err(gp.calculate(&option(Arithmetic, call, exercise.clone())))
            .contains("must be Geometric Average::Type")
    );
    assert!(err(ap.calculate(&digital)).contains("non-plain payoff given"));
    assert!(
        err(ap.calculate(&option(Arithmetic, call, american.clone())))
            .contains("wrong exercise given")
    );
    assert!(err(gp.calculate(&option(Geometric, call, american))).contains("wrong exercise given"));
    let negative = PlainVanillaPayoff::new(Call, -1.0);
    assert!(
        err(ap.calculate(&option(Arithmetic, negative, exercise.clone())))
            .contains("strike less than zero not allowed")
    );
    assert!(
        err(gp.calculate(&option(Geometric, negative, exercise.clone())))
            .contains("negative strike given")
    );
    // a control variate needs a non-negative strike too
    let ap_cv = ap.clone().with_control_variate(true);
    assert!(
        ap_cv
            .calculate(&option(Arithmetic, call, exercise.clone()))
            .is_ok()
    );

    // a tolerance needs an error estimate, which Sobol paths do not give
    let tolerance = McAccuracy::Tolerance {
        tolerance: 0.01,
        max_samples: Some(1000),
    };
    let error =
        McDiscreteArithmeticAPEngine::<LowDiscrepancy>::new(Arc::clone(&process), tolerance)
            .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not allow an error estimate")
    );
    // and the tolerance must be reached within the most samples
    let capped = McDiscreteArithmeticAPEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McAccuracy::Tolerance {
            tolerance: 1e-6,
            max_samples: Some(2000),
        },
    )
    .unwrap();
    assert!(
        err(capped.calculate(&option(Arithmetic, call, exercise)))
            .contains("max number of samples")
    );

    // expired options are worth nothing
    let expired = Exercise::european(today() - 1);
    let past = vec![today() - 30, today() - 10];
    let expired_option = |average_type| {
        DiscreteAveragingAsianOption::new(average_type, past.clone(), call, expired.clone())
    };
    assert_eq!(
        ap.calculate(&expired_option(Arithmetic)).unwrap().value,
        0.0
    );
    assert_eq!(
        as_.calculate(&expired_option(Arithmetic)).unwrap().value,
        0.0
    );
    assert_eq!(gp.calculate(&expired_option(Geometric)).unwrap().value, 0.0);

    let debug = format!("{ap_cv:?}");
    assert!(
        debug.contains("control_variate: true") && debug.contains("seed: 0"),
        "{debug}"
    );
}

// ---------------------------------------------------------------------------
// Heston Monte Carlo engines
// ---------------------------------------------------------------------------

/// A Heston process on flat curves from today, with `[v0, kappa, theta,
/// sigma, rho]`.
fn heston(
    spot: Real,
    q: Real,
    r: Real,
    [v0, kappa, theta, sigma, rho]: [Real; 5],
    dc: DayCounter,
) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        Arc::new(FlatForward::continuous(today(), r, dc.clone()).unwrap()),
        Arc::new(FlatForward::continuous(today(), q, dc).unwrap()),
        SimpleQuote::new(spot).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ))
}

/// Kim, Kim, Kim and Wee's geometric calls (Tables 1-3): `(days, strike,
/// published price, C++ tolerance, QuantLib 1.44's value)`.
#[rustfmt::skip]
const KIM_GEOMETRIC_HESTON: [(i32, Real, Real, Real, Real); 18] = [
    (30, 90.0, 10.2732, 4.0e-2, 10.299_616_975_150_546),
    (91, 90.0, 10.9554, 2.0e-2, 10.949_726_828_988_112),
    (182, 90.0, 11.9916, 2.0e-2, 11.980_511_650_039_395),
    (365, 90.0, 13.6950, 4.0e-2, 13.725_077_400_481_268),
    (730, 90.0, 16.1773, 8.0e-2, 16.256_907_209_904_107),
    (1095, 90.0, 18.0146, 2.0e-1, 18.162_944_281_394_385),
    (30, 100.0, 2.4389, 1.0e-1, 2.515_539_754_124_354),
    (91, 100.0, 3.7881, 4.0e-2, 3.762_029_046_143_971_8),
    (182, 100.0, 5.2132, 3.0e-2, 5.186_150_652_984_502_5),
    (365, 100.0, 7.2243, 2.0e-2, 7.221_836_537_343_003_6),
    (730, 100.0, 9.9948, 9.0e-2, 10.079_587_054_104_447),
    (1095, 100.0, 12.0639, 2.0e-1, 12.209_811_668_572_263),
    (30, 110.0, 0.1012, 2.0e-2, 0.120_031_153_551_242_87),
    (91, 110.0, 0.5949, 1.0e-2, 0.593_397_898_197_799_98),
    (182, 110.0, 1.4444, 2.0e-2, 1.429_360_100_625_770_3),
    (365, 110.0, 2.9479, 2.0e-2, 2.931_283_197_441_255_9),
    (730, 110.0, 5.3531, 7.0e-2, 5.417_950_969_605_023_2),
    (1095, 110.0, 7.3315, 2.0e-1, 7.454_132_318_891_651_3),
];

/// C++ `testMCDiscreteGeometricAveragePriceHeston`: weekly fixings back
/// from expiry.
#[test]
fn test_mc_discrete_geometric_average_price_heston() {
    let process = heston(
        100.0,
        0.0,
        0.05,
        [0.09, 1.15, 0.0348, 0.39, -0.64],
        DayCounter::new(Actual365Fixed::new()),
    );
    let engine = McDiscreteGeometricAPHestonEngine::<LowDiscrepancy>::new(
        process,
        McAccuracy::Samples(8191),
    )
    .unwrap()
    .with_seed(43);
    for (days, strike, expected, tolerance, quantlib) in KIM_GEOMETRIC_HESTON {
        let expiry = today() + days;
        let fixings = days / 7;
        let fixing_dates = (0..fixings).rev().map(|i| expiry - 7 * i).collect();
        let option = DiscreteAveragingAsianOption::new(
            Geometric,
            fixing_dates,
            PlainVanillaPayoff::new(Call, strike),
            Exercise::european(expiry),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        let case = format!("{days} days, K={strike}");
        assert_close(&case, calculated, expected, tolerance);
        assert_rel(
            &format!("{case} vs QuantLib"),
            calculated,
            quantlib,
            1.0,
            MC_TOLERANCE,
        );
    }
}

/// C++ `testMCDiscreteArithmeticAveragePriceHeston`. QuantLib's values with
/// the control variate carry the small errors of its analytic engine (see
/// [`AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`]), hence
/// `CONTROL_TOLERANCE`.
#[test]
fn test_mc_discrete_arithmetic_average_price_heston() {
    // Ballestra, Pacelli and Zirilli: monthly fixings from a month, on
    // 365.25-day years; the paper's bounds are 22.48 to 22.52
    let process = heston(120.0, 0.0, 0.05, [0.09, 11.35, 0.022, 0.618, -0.5], dc());
    let dt = (11.0 / 12.0) / 11.0;
    let fixing_dates: Vec<Date> = (0..12)
        .map(|i| today() + ((Real::from(i) * dt + 1.0 / 12.0) * 365.25) as i32)
        .collect();
    let option = levy_option(Call, 100.0, fixing_dates);
    let engine = McDiscreteArithmeticAPHestonEngine::<LowDiscrepancy>::new(
        process,
        McAccuracy::Samples(4095),
    )
    .unwrap()
    .with_seed(42);
    let calculated = engine.calculate(&option).unwrap().value;
    assert_close("Ballestra", calculated, 22.50, 5.0e-2);
    assert_rel(
        "Ballestra vs QuantLib",
        calculated,
        22.548_381_196_844_648,
        1.0,
        MC_TOLERANCE,
    );
    let engine = engine
        .with_time_steps(McTimeSteps::Total(48))
        .with_control_variate(true);
    let calculated = engine.calculate(&option).unwrap().value;
    assert_close("Ballestra, control", calculated, 22.50, 3.0e-2);
    assert_close(
        "Ballestra, control, vs QuantLib",
        calculated,
        22.528_588_516_940_783,
        CONTROL_TOLERANCE,
    );

    // Albrecher, Mayer and Schoutens (prices from Zeng and Kwok): ten
    // years of monthly fixings on 180 steps
    let process = heston(
        100.0,
        0.0,
        0.03,
        [0.0175, 1.5768, 0.0398, 0.5751, -0.5711],
        DayCounter::new(Actual365Fixed::new()),
    );
    let fixing_dates: Vec<Date> = (1..=120)
        .map(|i| today() + Period::new(i, TimeUnit::Months))
        .collect();
    let engine = McDiscreteArithmeticAPHestonEngine::<LowDiscrepancy>::new(
        process,
        McAccuracy::Samples(8191),
    )
    .unwrap()
    .with_seed(42)
    .with_time_steps(McTimeSteps::Total(180));
    #[rustfmt::skip]
    let cases = [
        (60.0, 42.5990, 42.584_803_059_699_56, 42.566_914_422_120_284),
        (80.0, 29.3698, 29.348_614_641_756_814, 29.336_978_602_510_236),
        (100.0, 18.2360, 18.223_707_321_776_37, 18.241_075_786_283_687),
        (120.0, 10.0565, 9.982_273_729_557_764_6, 10.067_690_686_063_21),
        (140.0, 4.9609, 4.907_685_726_221_953_5, 4.951_507_577_891_113_1),
    ];
    let control_engine = engine.clone().with_control_variate(true);
    for (strike, expected, quantlib, quantlib_control) in cases {
        let option = levy_option(Call, strike, fixing_dates.clone());
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close(&format!("K={strike}"), calculated, expected, 9.0e-2);
        assert_rel(
            &format!("K={strike} vs QuantLib"),
            calculated,
            quantlib,
            1.0,
            MC_TOLERANCE,
        );
        let calculated = control_engine.calculate(&option).unwrap().value;
        let case = format!("K={strike}, control");
        // C++'s tolerance is 3e-2, and its value depends on the day the test
        // is run: on this one QuantLib's own are 3.21e-2 and 3.28e-2 off for
        // the first two strikes
        let tolerance = if strike < 100.0 { 3.3e-2 } else { 3.0e-2 };
        assert_close(&case, calculated, expected, tolerance);
        assert_close(
            &format!("{case}, vs QuantLib"),
            calculated,
            quantlib_control,
            CONTROL_TOLERANCE,
        );
    }
}

/// How far the Heston control variate may be from QuantLib 1.44's.
const CONTROL_TOLERANCE: Real = 1e-4;

/// The geometric Heston engine on one market: spot 100, rate 5%.
fn geometric_heston(
    q: Real,
    parameters: [Real; 5],
) -> AnalyticDiscreteGeometricAveragePriceAsianHestonEngine {
    let dc = DayCounter::new(Actual365Fixed::new());
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine::new(heston(
        100.0, q, 0.05, parameters, dc,
    ))
}

/// Kim, Kim, Kim and Wee's parameters.
const KIM: [Real; 5] = [0.09, 1.15, 0.0348, 0.39, -0.64];

/// C++ `testAnalyticDiscreteGeometricAveragePriceHeston`.
#[test]
fn test_analytic_discrete_geometric_average_price_heston() {
    let tolerances = [
        3.0e-2, 2.0e-2, 2.0e-2, 2.0e-2, 3.0e-2, 4.0e-2, 8.0e-2, 1.0e-2, 2.0e-2, 3.0e-2, 3.0e-2,
        4.0e-2, 2.0e-2, 1.0e-2, 1.0e-2, 2.0e-2, 3.0e-2, 4.0e-2,
    ];
    let engine = geometric_heston(0.0, KIM);
    for ((days, strike, expected, ..), tolerance) in
        KIM_GEOMETRIC_HESTON.into_iter().zip(tolerances)
    {
        let expiry = today() + days;
        let option = DiscreteAveragingAsianOption::new(
            Geometric,
            (0..days / 7).rev().map(|i| expiry - 7 * i).collect(),
            PlainVanillaPayoff::new(Call, strike),
            Exercise::european(expiry),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        assert_close(
            &format!("{days} days, K={strike}"),
            calculated,
            expected,
            tolerance,
        );
    }
}

/// C++ `testDiscreteGeometricAveragePriceHestonPastFixings`: the analytic
/// engine against Monte Carlo with 1 and 3 past fixings.
#[test]
fn test_discrete_geometric_average_price_heston_past_fixings() {
    let tolerance = |strike: Real, days: i32, past: usize| match (strike as i32, days, past) {
        (90 | 110, 360, 1) | (100 | 110, 720, 3) => 0.05,
        (100, 360, _) | (100 | 110, 720, 1) => 0.06,
        _ => 0.04,
    };
    let analytic = geometric_heston(0.0, KIM);
    let dc = DayCounter::new(Actual365Fixed::new());
    let monte_carlo = McDiscreteGeometricAPHestonEngine::<LowDiscrepancy>::new(
        heston(100.0, 0.0, 0.05, KIM, dc),
        McAccuracy::Samples(8191),
    )
    .unwrap()
    .with_seed(43);
    for strike in [90.0, 100.0, 110.0] {
        for days in [30, 90, 180, 360, 720] {
            for (product, past) in [(100.0, 1), (95.0 * 100.0 * 105.0, 3)] {
                let expiry = today() + days;
                let option = DiscreteAveragingAsianOption::seasoned(
                    Geometric,
                    product,
                    past,
                    (0..days / 30).map(|i| expiry - 30 * i).collect(),
                    PlainVanillaPayoff::new(Call, strike),
                    Exercise::european(expiry),
                )
                .unwrap();
                assert_close(
                    &format!("K={strike}, {days} days, {past} past"),
                    analytic.calculate(&option).unwrap().value,
                    monte_carlo.calculate(&option).unwrap().value,
                    tolerance(strike, days, past),
                );
            }
        }
    }
}

/// QuantLib 1.44's geometric Heston values where it is right: calls and puts
/// struck at 95 with a dividend yield of 2% and monthly fixings, without and
/// with past ones. C++ shifts and cuts its Fourier integral, for an error of
/// some 1e-5.
#[test]
fn analytic_geometric_heston_matches_quantlib() {
    let (k1, k2) = (
        [0.09, 1.15, 0.348, 0.39, -0.64],
        [0.09, 2.0, 0.09, 1.0, -0.3],
    );
    #[rustfmt::skip]
    let cases = [
        (k1,   30, 0, 6.827_395_130_080_397_2,  1.602_033_813_549_226),
        (k1,   91, 0, 7.786_717_568_611_976_5,  2.590_424_219_028_264_9),
        (k1,  365, 3, 9.646_414_410_014_074_3,  5.314_663_826_110_263_2),
        (k1, 1095, 0, 17.241_375_584_397_634,   14.549_327_359_990_551),
        (k2,  365, 0, 9.897_794_581_117_105_7,  4.226_131_390_948_510_5),
        (k2, 1095, 3, 12.659_059_305_094_706,   6.513_913_959_476_155),
        (KIM, 365, 3, 8.435_504_936_291_815_5,  3.037_551_968_015_155_3),
        (KIM, 1095, 0, 13.142_492_230_541_201,  5.616_726_001_583_732_1),
    ];
    for (parameters, days, past, call, put) in cases {
        let expiry = today() + days;
        for (option_type, expected) in [(Call, call), (Put, put)] {
            let option = DiscreteAveragingAsianOption::seasoned(
                Geometric,
                95.0 * 100.0 * 105.0,
                past,
                (0..days / 30).map(|i| expiry - 30 * i).collect(),
                PlainVanillaPayoff::new(option_type, 95.0),
                Exercise::european(expiry),
            )
            .unwrap();
            let calculated = geometric_heston(0.02, parameters)
                .calculate(&option)
                .unwrap()
                .value;
            let case = format!("{option_type:?}, {days} days, {past} past");
            assert_close(&case, calculated, expected, 3e-5);
        }
    }
}

/// An average of one fixing, at expiry, is the underlying: the option is
/// Heston's vanilla one at any maturity. C++ is off by 4.3 at 10 years with
/// the third set, and gives NaN at 20 with the second.
#[test]
fn analytic_geometric_heston_with_one_fixing_is_a_vanilla_option() {
    for parameters in [
        [0.09, 1.15, 0.348, 0.39, -0.64],
        [0.09, 2.0, 0.09, 1.0, -0.3],
        KIM,
    ] {
        let dc = DayCounter::new(Actual365Fixed::new());
        let process = heston(100.0, 0.02, 0.05, parameters, dc);
        let model = HestonModel::new(Arc::clone(&process)).unwrap();
        let vanilla_engine = AnalyticHestonEngine::with_laguerre(Arc::new(RwLock::new(model)), 192);
        let engine = AnalyticDiscreteGeometricAveragePriceAsianHestonEngine::new(process);
        for years in [1, 3, 5, 10, 20] {
            let expiry = today() + 365 * years;
            for option_type in [Call, Put] {
                let payoff = PlainVanillaPayoff::new(option_type, 95.0);
                let vanilla = VanillaOption::new(payoff, Exercise::european(expiry));
                let asian = DiscreteAveragingAsianOption::new(
                    Geometric,
                    vec![expiry],
                    payoff,
                    Exercise::european(expiry),
                );
                assert_close(
                    &format!("{option_type:?}, {years} years"),
                    engine.calculate(&asian).unwrap().value,
                    vanilla_engine.calculate(&vanilla).unwrap().value,
                    1e-9,
                );
            }
        }
    }
}

/// Where C++'s geometric Heston engine fails: `kappa² = 2 sigma²` (3.95
/// instead of 10.09) and averages that are nearly known (a put at -0.0101).
#[test]
fn analytic_geometric_heston_where_quantlib_fails() {
    let expiry = today() + 365;
    let option = DiscreteAveragingAsianOption::new(
        Geometric,
        (0..12).map(|i| expiry - 30 * i).collect(),
        PlainVanillaPayoff::new(Call, 95.0),
        Exercise::european(expiry),
    );
    for nudge in [-1e-6, 0.0, 1e-6] {
        let kappa = 2.0_f64.sqrt() * 0.39 + nudge;
        let engine = geometric_heston(0.02, [0.09, kappa, 0.0348, 0.39, -0.64]);
        let value = engine.calculate(&option).unwrap().value;
        assert_close("kappa² = 2 sigma²", value, 10.087_233_85, 2e-5);
    }

    let expiry = today() + 30;
    let values = [Call, Put].map(|option_type| {
        let option = DiscreteAveragingAsianOption::seasoned(
            Geometric,
            95.0 * 100.0 * 105.0,
            3,
            vec![expiry],
            PlainVanillaPayoff::new(option_type, 95.0),
            Exercise::european(expiry),
        )
        .unwrap();
        geometric_heston(0.02, KIM)
            .calculate(&option)
            .unwrap()
            .value
    });
    assert!(values[1] > 0.0 && values[1] < 0.02, "{values:?}");
    // the same average by Monte Carlo
    let dc = DayCounter::new(Actual365Fixed::new());
    let monte_carlo = McDiscreteGeometricAPHestonEngine::<PseudoRandom>::new(
        heston(100.0, 0.02, 0.05, KIM, dc),
        McAccuracy::Samples(100_000),
    )
    .unwrap()
    .with_seed(42)
    .with_time_steps(McTimeSteps::Total(30));
    let put = DiscreteAveragingAsianOption::seasoned(
        Geometric,
        95.0 * 100.0 * 105.0,
        3,
        vec![expiry],
        PlainVanillaPayoff::new(Put, 95.0),
        Exercise::european(expiry),
    )
    .unwrap();
    let simulated = monte_carlo.calculate(&put).unwrap();
    assert_close(
        "put",
        values[1],
        simulated.value,
        4.0 * simulated.error_estimate.unwrap(),
    );
}

/// Known fixings, expiry and the errors of the geometric Heston engine, and
/// the control variate of an arithmetic option with past fixings.
#[test]
fn analytic_geometric_heston_edges() {
    let engine = geometric_heston(0.0, KIM);
    let option = |product, past, dates, expiry| {
        DiscreteAveragingAsianOption::seasoned(
            Geometric,
            product,
            past,
            dates,
            PlainVanillaPayoff::new(Call, 90.0),
            Exercise::european(expiry),
        )
        .unwrap()
    };
    let value = |option: &DiscreteAveragingAsianOption| engine.calculate(option).unwrap().value;
    // today's fixing is the spot, whether it is given or not
    let later = today() + 100;
    assert_close(
        "today's fixing",
        value(&option(1.0, 0, vec![today(), later], later)),
        value(&option(100.0, 1, vec![later], later)),
        1e-12,
    );
    // all known, paid at expiry: sqrt(81 * 144) = 108, and with today's
    let discount = (-0.05 * 100.0 / 365.0_f64).exp();
    assert_close(
        "known",
        value(&option(81.0 * 144.0, 2, vec![], later)),
        18.0 * discount,
        1e-12,
    );
    assert_close(
        "known today",
        value(&option(121.0, 1, vec![today()], today())),
        20.0,
        1e-12,
    );
    assert_close(
        "expired",
        value(&option(100.0, 1, vec![], today() - 1)),
        0.0,
        0.0,
    );

    let check = |option: &DiscreteAveragingAsianOption, message: &str| {
        let error = engine.calculate(option).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    };
    check(&option(1.0, 0, vec![], later), "no fixings given");
    check(
        &DiscreteAveragingAsianOption::new(
            Geometric,
            vec![later],
            CashOrNothingPayoff::new(Call, 90.0, 1.0),
            Exercise::european(later),
        ),
        "non-plain payoff",
    );
    check(
        &DiscreteAveragingAsianOption::new(
            Geometric,
            vec![later],
            PlainVanillaPayoff::new(Call, 90.0),
            Exercise::american(today(), later, false).unwrap(),
        ),
        "not an European Option",
    );
    check(
        &DiscreteAveragingAsianOption::new(
            Geometric,
            vec![later],
            PlainVanillaPayoff::new(Call, 0.0),
            Exercise::european(later),
        ),
        "strike must be positive",
    );
}

/// The Heston control variate keeps the price and cuts the error, with past
/// fixings too.
#[test]
fn heston_control_variate_cuts_the_error() {
    let dates: Vec<Date> = (1..=12).map(|i| today() + 30 * i).collect();
    let option = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        195.0,
        2,
        dates,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 360),
    )
    .unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let engine = McDiscreteArithmeticAPHestonEngine::<PseudoRandom>::new(
        heston(100.0, 0.0, 0.05, KIM, dc),
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42)
    .with_time_steps(McTimeSteps::Total(120));
    let plain = engine.calculate(&option).unwrap();
    let control = engine
        .with_control_variate(true)
        .calculate(&option)
        .unwrap();
    let (error, control_error) = (
        plain.error_estimate.unwrap(),
        control.error_estimate.unwrap(),
    );
    assert!(control_error < 0.3 * error, "{control_error} vs {error}");
    assert_close("control", control.value, plain.value, 4.0 * error);
}

/// The market and schedule of the seasoned Heston tests: a fixing 20 days
/// ago (at 97), one today, four to come, exercise in 170 days.
fn seasoned_heston_setup() -> (Arc<HestonProcess>, Vec<Date>, Exercise) {
    let process = heston(
        100.0,
        0.02,
        0.04,
        [0.04, 2.0, 0.05, 0.4, -0.6],
        DayCounter::new(Actual365Fixed::new()),
    );
    let fixing_dates = [-20, 0, 40, 80, 120, 160]
        .into_iter()
        .map(|d| today() + d)
        .collect();
    (process, fixing_dates, Exercise::european(today() + 170))
}

fn seasoned_heston_option(
    fixing_dates: &[Date],
    exercise: &Exercise,
    average_type: AverageType,
    option_type: OptionType,
    strike: Real,
) -> DiscreteAveragingAsianOption {
    DiscreteAveragingAsianOption::with_past_fixings(
        average_type,
        fixing_dates.to_vec(),
        PlainVanillaPayoff::new(option_type, strike),
        exercise.clone(),
        vec![97.0],
    )
}

/// Pseudo-random Heston paths with a past fixing (given as a value) and one
/// today, extra steps (per year and in all), antithetic variates and a
/// tolerance, against QuantLib 1.44.
#[test]
fn test_mc_heston_engines_pseudo_random_and_seasoned() {
    let (process, fixing_dates, exercise) = seasoned_heston_setup();
    let option = |average_type, option_type, strike| {
        seasoned_heston_option(&fixing_dates, &exercise, average_type, option_type, strike)
    };
    let check = |what: &str, results: OptionResults, value: Real, error: Real| {
        assert_rel(what, results.value, value, 1.0, MC_TOLERANCE);
        assert_rel(
            &format!("{what} error"),
            results.error_estimate.unwrap(),
            error,
            1.0,
            MC_TOLERANCE,
        );
    };
    let samples = McAccuracy::Samples(2000);
    let arithmetic =
        McDiscreteArithmeticAPHestonEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap()
            .with_seed(5)
            .with_time_steps(McTimeSteps::PerYear(20))
            .with_antithetic_variate(true);
    check(
        "arithmetic",
        arithmetic
            .calculate(&option(Arithmetic, Put, 102.0))
            .unwrap(),
        3.505_829_726_811_095_2,
        0.044_823_302_143_921_53,
    );
    let call = option(Geometric, Call, 98.0);
    let geometric =
        McDiscreteGeometricAPHestonEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap()
            .with_seed(5)
            .with_time_steps(McTimeSteps::Total(10));
    check(
        "geometric",
        geometric.calculate(&call).unwrap(),
        3.388_355_685_472_896_5,
        0.084_732_550_252_635_763,
    );
    let to_tolerance = McDiscreteGeometricAPHestonEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McAccuracy::Tolerance {
            tolerance: 0.05,
            max_samples: None,
        },
    )
    .unwrap()
    .with_seed(9);
    check(
        "to tolerance",
        to_tolerance.calculate(&call).unwrap(),
        3.381_043_739_771_425_5,
        0.047_553_769_756_050_239,
    );
}

/// The Heston engines' errors, expiry and the all-past case.
#[test]
fn test_mc_heston_engine_errors() {
    let (process, fixing_dates, exercise) = seasoned_heston_setup();
    let option = |average_type, option_type, strike| {
        seasoned_heston_option(&fixing_dates, &exercise, average_type, option_type, strike)
    };
    let samples = McAccuracy::Samples(100);
    let arithmetic =
        McDiscreteArithmeticAPHestonEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap();
    let geometric =
        McDiscreteGeometricAPHestonEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap()
            .with_seed(5)
            .with_time_steps(McTimeSteps::Total(10));
    let call = option(Geometric, Call, 98.0);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    assert!(err(arithmetic.calculate(&call)).contains("must be Arithmetic Average::Type"));
    assert!(
        err(geometric.calculate(&option(Arithmetic, Put, 102.0)))
            .contains("must be Geometric Average::Type")
    );
    assert!(
        err(geometric.calculate(&option(Geometric, Call, -1.0)))
            .contains("strike less than zero not allowed")
    );
    let american = DiscreteAveragingAsianOption::new(
        Geometric,
        fixing_dates.clone(),
        PlainVanillaPayoff::new(Call, 98.0),
        Exercise::american(today(), today() + 170, false).unwrap(),
    );
    assert!(err(geometric.calculate(&american)).contains("wrong exercise given"));
    let past_only = DiscreteAveragingAsianOption::with_past_fixings(
        Geometric,
        vec![today() - 20],
        PlainVanillaPayoff::new(Call, 98.0),
        exercise.clone(),
        vec![97.0],
    );
    assert!(err(geometric.calculate(&past_only)).contains("all fixings are in the past"));
    let expired = DiscreteAveragingAsianOption::new(
        Arithmetic,
        vec![today() - 20],
        PlainVanillaPayoff::new(Call, 98.0),
        Exercise::european(today() - 1),
    );
    assert_eq!(arithmetic.calculate(&expired).unwrap().value, 0.0);
    let error = McDiscreteGeometricAPHestonEngine::<LowDiscrepancy>::new(
        process,
        McAccuracy::Tolerance {
            tolerance: 0.05,
            max_samples: None,
        },
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not allow an error estimate")
    );
    let debug = format!("{geometric:?}");
    assert!(
        debug.contains("time_steps: Some(Total(10))") && debug.contains("seed: 5"),
        "{debug}"
    );
}

/// On its expiry day an option is not expired here (C++ counts it as
/// expired), but the Monte Carlo engines have nothing left to simulate:
/// they refuse it as C++ refuses an option whose fixings are all past.
#[test]
fn test_mc_engines_on_expiry_day() {
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let exercise = Exercise::european(today());
    let option = |average_type| {
        DiscreteAveragingAsianOption::with_past_fixings(
            average_type,
            vec![today() - 10, today()],
            call,
            exercise.clone(),
            vec![99.0],
        )
    };
    let process = process(100.0, 0.02, 0.05, 0.3);
    let samples = McAccuracy::Samples(100);
    let (arithmetic, geometric) = (option(Arithmetic), option(Geometric));
    let results = [
        McDiscreteArithmeticAPEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap()
            .calculate(&arithmetic),
        McDiscreteArithmeticASEngine::<PseudoRandom>::new(Arc::clone(&process), samples)
            .unwrap()
            .calculate(&arithmetic),
        McDiscreteGeometricAPEngine::<PseudoRandom>::new(process, samples)
            .unwrap()
            .calculate(&geometric),
        McDiscreteGeometricAPHestonEngine::<PseudoRandom>::new(seasoned_heston_setup().0, samples)
            .unwrap()
            .calculate(&geometric),
    ];
    for result in results {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("all fixings are in the past")
        );
    }
}

// ---------------------------------------------------------------------------
// Finite-difference engine
// ---------------------------------------------------------------------------

/// Agreement with QuantLib 1.44's finite-difference values.
const FD_TOLERANCE: Real = 1e-10;

/// QuantLib 1.44's `(value, delta, gamma)` on a 100x100x100 grid for the
/// Levy cases with fewer than 100 fixings, in `LEVY_DISCRETE_PUT` order.
#[rustfmt::skip]
const FD_LEVY_QUANTLIB: [(Real, Real, Real); 18] = [
    (1.397_335_692_737_304_2, -0.369_557_016_859_833_89, 0.067_565_310_282_968_333),
    (1.588_692_561_703_262_6, -0.371_808_692_774_664_44, 0.061_628_366_119_310_163),
    (1.672_947_959_889_450_8, -0.373_423_747_455_925_94, 0.059_408_029_811_827_787),
    (1.700_949_175_685_947_6, -0.374_003_680_701_589_68, 0.058_717_858_649_187_452),
    (1.729_313_037_104_111_7, -0.374_736_152_443_559_84, 0.058_044_312_446_021_484),
    (1.740_923_165_612_740_4, -0.375_123_939_692_622_14, 0.057_775_821_444_349_125),
    (1.849_558_112_126_479_2, -0.392_559_489_291_245_29, 0.057_953_699_952_511_886),
    (2.014_082_868_907_144_6, -0.393_177_947_964_810_2, 0.054_191_370_174_383_33),
    (2.088_070_302_280_959_5, -0.393_866_346_827_326_74, 0.052_686_398_096_371_233),
    (2.112_770_541_550_053_1, -0.394_123_836_602_566_89, 0.052_207_503_778_824_278),
    (2.137_754_564_429_989_6, -0.394_477_856_081_984_16, 0.051_736_324_979_458_327),
    (2.147_842_654_426_434_6, -0.394_693_209_411_154_6, 0.051_549_976_642_329_534),
    (2.643_986_854_825_105_3, -0.421_550_223_671_216_25, 0.046_709_250_025_332_869),
    (2.776_912_468_974_094_1, -0.420_838_080_564_007_95, 0.044_721_900_748_879_835),
    (2.837_933_199_609_426_8, -0.420_736_494_489_291_57, 0.043_871_807_167_228_383),
    (2.858_371_539_364_727_1, -0.420_725_985_487_691_52, 0.043_596_098_076_564_768),
    (2.878_847_640_281_898_1, -0.420_777_477_012_871_99, 0.043_324_245_160_989_587),
    (2.886_858_942_324_666_4, -0.420_848_052_761_345_02, 0.043_218_706_914_729_919),
];

fn assert_fd(what: &str, results: &OptionResults, (value, delta, gamma): (Real, Real, Real)) {
    assert_rel(what, results.value, value, 1.0, FD_TOLERANCE);
    assert_rel(
        &format!("{what} delta"),
        results.delta.unwrap(),
        delta,
        1.0,
        FD_TOLERANCE,
    );
    assert_rel(
        &format!("{what} gamma"),
        results.gamma.unwrap(),
        gamma,
        1.0,
        FD_TOLERANCE,
    );
}

/// The finite-difference check of C++ `testMCDiscreteArithmeticAveragePrice`
/// (the cases with fewer than 100 fixings), against Levy and QuantLib.
#[test]
fn test_fd_discrete_arithmetic_average_price() {
    let engine = FdBlackScholesAsianEngine::new(process(90.0, 0.06, 0.025, 0.13))
        .with_t_grid(100)
        .with_x_grid(100)
        .with_a_grid(100);
    let cases = LEVY_DISCRETE_PUT.iter().filter(|case| case.1 < 100);
    for ((first, fixings, expected, _), quantlib) in cases.zip(FD_LEVY_QUANTLIB) {
        let option = levy_option(Put, 87.0, levy_dates(*first, 11.0 / 12.0, *fixings));
        let case = format!("first={first} fixings={fixings}");
        let results = engine.calculate(&option).unwrap();
        assert_close(&case, results.value, *expected, 2.0e-2);
        assert_fd(&format!("{case} vs QuantLib"), &results, quantlib);
    }
}

/// The finite-difference engine with past fixings (as a running sum, and as
/// values with one fixing today), other schemes, the default grid and a date
/// given twice, against QuantLib 1.44.
#[test]
fn test_fd_engine_seasoned_and_schemes() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let engine = FdBlackScholesAsianEngine::new(Arc::clone(&process));
    let monthly: Vec<Date> = (1..=6).map(|i| today() + 30 * i).collect();
    let exercise = Exercise::european(*monthly.last().unwrap());
    let seasoned = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        297.0,
        3,
        monthly,
        PlainVanillaPayoff::new(Call, 100.0),
        exercise,
    )
    .unwrap();
    assert_fd(
        "seasoned",
        &engine.calculate(&seasoned).unwrap(),
        (
            2.539_748_145_131_516_5,
            0.347_690_976_899_062_37,
            0.027_972_665_186_713_819,
        ),
    );

    let dates = [-20, 0, 40, 80, 120, 160].map(|d| today() + d).to_vec();
    let with_values = DiscreteAveragingAsianOption::with_past_fixings(
        Arithmetic,
        dates,
        PlainVanillaPayoff::new(Put, 102.0),
        Exercise::european(today() + 170),
        vec![97.0],
    );
    let crank_nicolson = FdBlackScholesAsianEngine::new(Arc::clone(&process))
        .with_t_grid(50)
        .with_x_grid(80)
        .with_a_grid(40)
        .with_scheme(FdmSchemeDesc::crank_nicolson());
    assert_fd(
        "Crank-Nicolson",
        &crank_nicolson.calculate(&with_values).unwrap(),
        (
            3.513_383_420_472_004,
            -0.498_739_543_582_952_03,
            0.041_445_090_440_999_088,
        ),
    );
    let hundsdorfer = FdBlackScholesAsianEngine::new(Arc::clone(&process))
        .with_t_grid(60)
        .with_x_grid(60)
        .with_a_grid(30)
        .with_scheme(FdmSchemeDesc::hundsdorfer());
    assert_fd(
        "Hundsdorfer",
        &hundsdorfer.calculate(&with_values).unwrap(),
        (
            3.550_541_797_672_891_7,
            -0.498_582_514_206_591_83,
            0.040_689_063_475_638_498,
        ),
    );

    let twice = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        0.0,
        0,
        [30, 60, 60, 90].map(|d| today() + d).to_vec(),
        PlainVanillaPayoff::new(Call, 98.0),
        Exercise::european(today() + 90),
    )
    .unwrap();
    assert_fd(
        "a date twice",
        &engine.calculate(&twice).unwrap(),
        (
            4.661_518_020_619_783_3,
            0.631_426_127_864_221,
            0.044_714_505_538_053_118,
        ),
    );
}

/// With the average far above or below the spot, the average sets the
/// range of its grid; against QuantLib 1.44.
#[test]
fn test_fd_engine_average_away_from_spot() {
    let low_vol = FdBlackScholesAsianEngine::new(process(100.0, 0.03, 0.06, 0.05))
        .with_t_grid(50)
        .with_x_grid(50)
        .with_a_grid(30);
    let monthly: Vec<Date> = (1..=6).map(|i| today() + 30 * i).collect();
    for (sum, option_type, strike, quantlib) in [
        (
            600.0,
            Call,
            120.0,
            (
                0.893_397_766_689_809_41,
                0.362_125_784_970_296_24,
                0.082_169_571_631_332_65,
            ),
        ),
        (
            280.0,
            Put,
            90.0,
            (
                1.545_792_031_389_512_8,
                -0.488_589_848_403_098_05,
                0.061_916_005_765_736_415,
            ),
        ),
    ] {
        let option = DiscreteAveragingAsianOption::seasoned(
            Arithmetic,
            sum,
            4,
            monthly.clone(),
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(*monthly.last().unwrap()),
        )
        .unwrap();
        assert_fd(
            &format!("average {}", sum / 4.0),
            &low_vol.calculate(&option).unwrap(),
            quantlib,
        );
    }
}

/// The finite-difference engine's errors, expiry and expiry day.
#[test]
fn test_fd_engine_errors_and_expiry() {
    let engine = FdBlackScholesAsianEngine::new(process(100.0, 0.03, 0.06, 0.2));
    let call = PlainVanillaPayoff::new(Call, 98.0);
    let seasoned = |average_type, sum, past, dates: Vec<Date>, exercise| {
        DiscreteAveragingAsianOption::seasoned(average_type, sum, past, dates, call, exercise)
            .unwrap()
    };
    let err =
        |option: &DiscreteAveragingAsianOption| engine.calculate(option).unwrap_err().to_string();
    let in_90 = Exercise::european(today() + 90);
    let dates = vec![today() + 30, today() + 90];
    assert!(
        err(&seasoned(Geometric, 1.0, 0, dates.clone(), in_90.clone()))
            .contains("must be Arithmetic")
    );
    let american = Exercise::american(today(), today() + 90, false).unwrap();
    assert!(
        err(&seasoned(Arithmetic, 0.0, 0, dates.clone(), american))
            .contains("wrong exercise given")
    );
    let past = vec![today() - 10, today() + 90];
    assert!(
        err(&seasoned(Arithmetic, 0.0, 0, past, in_90.clone()))
            .contains("Fixing dates must not contain past date")
    );
    let no_spot = FdBlackScholesAsianEngine::new(process(0.0, 0.03, 0.06, 0.2));
    assert!(
        no_spot
            .calculate(&seasoned(Arithmetic, 0.0, 0, dates, in_90))
            .unwrap_err()
            .to_string()
            .contains("negative or null underlying given")
    );

    // expired, and expiring today with a fixing today: the payoff on the
    // final average, bumped 1% for the Greeks
    let expired = seasoned(
        Arithmetic,
        99.0,
        1,
        vec![today() - 1],
        Exercise::european(today() - 1),
    );
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    let today_only = Exercise::european(today());
    let results = engine
        .calculate(&seasoned(
            Arithmetic,
            99.0,
            1,
            vec![today()],
            today_only.clone(),
        ))
        .unwrap();
    assert_close("expiring today", results.value, 1.5, 1e-14);
    assert_close("expiring today delta", results.delta.unwrap(), 0.5, 1e-14);
    assert_close("expiring today gamma", results.gamma.unwrap(), 0.0, 1e-12);
    // at the money: the bumped spot crosses the kink; spot 80, average
    // (82 + S) / 2 against 81, 0.4 up and 0 down for a 0.8 bump
    let at_the_money = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        82.0,
        1,
        vec![today()],
        PlainVanillaPayoff::new(Call, 81.0),
        today_only.clone(),
    )
    .unwrap();
    let results = FdBlackScholesAsianEngine::new(process(80.0, 0.03, 0.06, 0.2))
        .calculate(&at_the_money)
        .unwrap();
    assert_close("at the money", results.value, 0.0, 1e-14);
    assert_close("at the money delta", results.delta.unwrap(), 0.25, 1e-14);
    assert_close("at the money gamma", results.gamma.unwrap(), 0.625, 1e-12);
    let put = DiscreteAveragingAsianOption::with_past_fixings(
        Arithmetic,
        vec![today() - 10, today() - 5],
        PlainVanillaPayoff::new(Put, 98.0),
        today_only,
        vec![97.0, 96.0],
    );
    let results = engine.calculate(&put).unwrap();
    assert_close("all past, expiring today", results.value, 1.5, 1e-14);
    assert_close("all past delta", results.delta.unwrap(), 0.0, 1e-14);
    let debug = format!("{engine:?}");
    assert!(
        debug.contains("a_grid: 50") && debug.contains("t_grid: 100"),
        "{debug}"
    );
}

/// An Actual/365 Black-Scholes-Merton process on the given curves.
fn process_365(
    q: Arc<dyn YieldTermStructure>,
    r: Arc<dyn YieldTermStructure>,
    vol: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        q,
        r,
        vol,
    ))
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat_365(reference: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, a365()).unwrap())
}

fn flat_vol_365(reference: Date, vol: Volatility) -> Arc<dyn BlackVolTermStructure> {
    Arc::new(BlackConstantVol::new(
        reference,
        Calendar::new(NullCalendar::new()),
        vol,
        a365(),
    ))
}

/// C++ `testChoiAsianEngineVsMC`: a seasoned call with twelve monthly
/// fixings against Sobol Monte Carlo, on flat market data and on term
/// structures of rates and volatility; and both engines against QuantLib.
#[test]
fn test_choi_asian_engine_vs_mc() {
    // QuantLib's Monte Carlo and Choi values, flat and with term structures
    const QUANTLIB: [[Real; 2]; 2] = [
        [7.2191056888040981, 7.2208075303408084],
        [5.9087099574440751, 5.910860385329145],
    ];
    let today = Date::new(5, Month::January, 2025).unwrap();
    let months = |n| Period::new(n, TimeUnit::Months);
    let maturity = today + months(13);
    let mut fixing_dates = vec![today + months(1)];
    while *fixing_dates.last().unwrap() < maturity - months(1) {
        let next = *fixing_dates.last().unwrap() + months(1);
        fixing_dates.push(next);
    }
    let option = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        2.0 * 97.0,
        2,
        fixing_dates,
        PlainVanillaPayoff::new(Call, 110.0),
        Exercise::european(maturity),
    )
    .unwrap();

    let curve_dates = vec![today, today + months(3), today + months(13)];
    let curve = |rates: Vec<Real>| -> Arc<dyn YieldTermStructure> {
        Arc::new(ZeroCurve::new(curve_dates.clone(), rates, a365()).unwrap())
    };
    // C++'s process picks the exact local volatility of a variance curve
    // by its type; the port's has a constructor for it
    let variance_curve = Arc::new(
        BlackVarianceCurve::new(
            today,
            &[today + 1, today + 100, today + months(13)],
            &[0.25, 0.5, 0.4],
            a365(),
            true,
            BlackVolTimeExtrapolation::default(),
        )
        .unwrap(),
    );
    let processes = [
        process_365(
            flat_365(today, 0.035),
            flat_365(today, 0.1),
            flat_vol_365(today, 0.5),
        ),
        Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
            SimpleQuote::new(100.0).into_arc(),
            curve(vec![0.1, 0.0, 0.15]),
            curve(vec![0.1, 0.2, 0.05]),
            variance_curve,
        )),
    ];
    for (process, [q_mc, q_choi]) in processes.into_iter().zip(QUANTLIB) {
        let mc = McDiscreteArithmeticAPEngine::<LowDiscrepancy>::new(
            Arc::clone(&process),
            McAccuracy::Samples(32000),
        )
        .unwrap()
        .with_seed(43)
        .calculate(&option)
        .unwrap()
        .value;
        let choi = ChoiAsianEngine::new(process)
            .with_lambda(20.0)
            .unwrap()
            .with_max_integration_steps(2 << 12)
            .calculate(&option)
            .unwrap()
            .value;
        assert_close("Choi vs MC", choi, mc, 0.01);
        assert_rel("MC vs QuantLib", mc, q_mc, 1.0, MC_TOLERANCE);
        assert_rel("Choi vs QuantLib", choi, q_choi, 1.0, CHOI_TOLERANCE);
    }
}

/// C++ `testChoiAsianEngineSpecialCases`: a fixing today and one more (the
/// Black formula), only a fixing today, and no future fixings (the known
/// average's payoff); plus a seasoned call with three future fixings against
/// QuantLib.
#[test]
fn test_choi_asian_engine_special_cases() {
    let today = Date::new(5, Month::January, 2025).unwrap();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let r_ts = flat_365(today, 0.2);
    let q_ts = flat_365(today, 0.075);
    let vol_ts = flat_vol_365(today, 0.5);
    let process = process_365(Arc::clone(&q_ts), Arc::clone(&r_ts), Arc::clone(&vol_ts));
    let engine = ChoiAsianEngine::new(process);
    let payoff = PlainVanillaPayoff::new(Put, 103.0);
    let (running_accumulator, past_fixings) = (2.0 * 97.0, 2);
    let option = |dates: Vec<Date>, payoff: PlainVanillaPayoff| {
        DiscreteAveragingAsianOption::seasoned(
            Arithmetic,
            running_accumulator,
            past_fixings,
            dates,
            payoff,
            Exercise::european(maturity),
        )
        .unwrap()
    };
    let value = |option: &DiscreteAveragingAsianOption| engine.calculate(option).unwrap().value;
    let tol = 1000.0 * f64::EPSILON;
    let discount = r_ts.discount(maturity, false).unwrap();

    let last = today + Period::new(3, TimeUnit::Weeks);
    let expected = rustingale_termstructures::black_formula::black_formula(
        Put,
        103.0 - (running_accumulator + 100.0) / 4.0,
        100.0 / 4.0 * q_ts.discount(last, false).unwrap() / r_ts.discount(last, false).unwrap(),
        vol_ts.black_variance(last, 103.0, false).unwrap().sqrt(),
        discount,
        0.0,
    )
    .unwrap();
    let calculated = value(&option(vec![today, last], payoff));
    assert_close("today and one more", calculated, expected, tol);
    assert_rel(
        "today and one more vs QuantLib",
        calculated,
        3.6531327883586844,
        1.0,
        CHOI_TOLERANCE,
    );

    let calculated = value(&option(vec![today], payoff));
    let expected = discount * (103.0 - (running_accumulator + 100.0) / 3.0).max(0.0);
    assert_close("today only", calculated, expected, tol);
    assert_rel(
        "today only vs QuantLib",
        calculated,
        4.0936537653899094,
        1.0,
        CHOI_TOLERANCE,
    );

    let calculated = value(&option(vec![], payoff));
    let expected = discount * (103.0 - running_accumulator / 2.0).max(0.0);
    assert_close("no future fixings", calculated, expected, tol);
    assert_rel(
        "no future fixings vs QuantLib",
        calculated,
        4.9123845184678911,
        1.0,
        CHOI_TOLERANCE,
    );

    let call = option(
        vec![today + 30, today + 120, today + 200],
        PlainVanillaPayoff::new(Call, 98.0),
    );
    assert_rel(
        "three fixings vs QuantLib",
        value(&call),
        6.0812932604661949,
        1.0,
        CHOI_TOLERANCE,
    );
}

/// The Choi engine's argument checks and expired options.
#[test]
fn test_choi_asian_engine_errors_and_expiry() {
    let process = process(100.0, 0.03, 0.06, 0.2);
    let engine = ChoiAsianEngine::new(Arc::clone(&process));
    let fixings: Vec<Date> = (1..=4).map(|i| today() + 90 * i).collect();
    let exercise = Exercise::european(today() + 360);
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let err =
        |option: &DiscreteAveragingAsianOption| engine.calculate(option).unwrap_err().to_string();
    let seasoned = |accumulator: Real, past: usize, dates: Vec<Date>, exercise: Exercise| {
        DiscreteAveragingAsianOption::seasoned(Arithmetic, accumulator, past, dates, call, exercise)
            .unwrap()
    };

    assert!(
        ChoiAsianEngine::new(Arc::clone(&process))
            .with_lambda(0.0)
            .unwrap_err()
            .to_string()
            .contains("lambda must be positive")
    );
    let geometric =
        DiscreteAveragingAsianOption::new(Geometric, fixings.clone(), call, exercise.clone());
    assert!(err(&geometric).contains("must be Average::Type Arithmetic"));
    let american = DiscreteAveragingAsianOption::new(
        Arithmetic,
        fixings.clone(),
        call,
        Exercise::american(today(), today() + 360, false).unwrap(),
    );
    assert!(err(&american).contains("not a European Option"));
    let digital = DiscreteAveragingAsianOption::new(
        Arithmetic,
        fixings.clone(),
        CashOrNothingPayoff::new(Call, 100.0, 1.0),
        exercise.clone(),
    );
    assert!(err(&digital).contains("non plain vanilla payoff given"));
    let late = seasoned(0.0, 0, vec![today() + 90, today() + 400], exercise.clone());
    assert!(err(&late).contains("last fixing date must be before exercise date"));
    let twice = seasoned(
        0.0,
        0,
        vec![today() + 90, today() + 90, today() + 180],
        exercise.clone(),
    );
    assert!(err(&twice).contains("two fixing dates are the same"));
    // expiring today, with today's fixing at the spot: the payoff on the
    // average, (2 * 95 + 100) / 3, undiscounted
    let today_expiry = DiscreteAveragingAsianOption::seasoned(
        Arithmetic,
        190.0,
        2,
        vec![today()],
        PlainVanillaPayoff::new(Call, 90.0),
        Exercise::european(today()),
    )
    .unwrap();
    let value = engine.calculate(&today_expiry).unwrap().value;
    assert!(
        (value - 20.0 / 3.0).abs() <= 1e-12,
        "expiring today: {value}"
    );
    let deep = seasoned(1000.0, 4, fixings.clone(), exercise.clone());
    assert!(err(&deep).contains("effective strike should to be positive"));
    let none = seasoned(0.0, 0, vec![], exercise);
    assert!(err(&none).contains("no past fixings given"));

    let expired = seasoned(
        400.0,
        4,
        vec![today() - 10],
        Exercise::european(today() - 1),
    );
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
}
