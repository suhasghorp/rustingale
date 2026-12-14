//! Swaptions on nonstandard and float-float swaps in a Gaussian one-factor
//! model. QuantLib tests the first only in `gsr.cpp`, and the second and the
//! calibration baskets not at all; the expected values come from a C++
//! program run against QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{Quote, Real, SimpleQuote};
use rustingale_engines::{
    BasketGeneratingEngine, CalibrationBasketType, Gaussian1dExoticSettings,
    Gaussian1dFloatFloatSwaptionEngine, Gaussian1dNonstandardSwaptionEngine,
    Gaussian1dSwaptionEngine,
};
use rustingale_indexes::{Euribor, EuriborSwapIsdaFixA, IborIndex, SwapIndex, SwapSpreadIndex};
use rustingale_instruments::{
    FloatFloatLegTerms, FloatFloatSwap, FloatFloatSwaption, FloatingLegIndex, NonstandardSwap,
    NonstandardSwapTerms, NonstandardSwaption, PricingEngine, SettlementMethod, SettlementType,
    SwapType, Swaption, VanillaSwap, VanillaSwapTerms,
};
use rustingale_models::{
    CalibrationHelper, ExerciseProbabilityKind, Gaussian1dIntegration, Gaussian1dSwaptionPricer,
    Gsr, SwaptionHelper,
};
use rustingale_termstructures::{
    ConstantSwaptionVolatility, FlatForward, VolatilityType, YieldTermStructure,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Month, Period,
    RebatedExercise, Schedule, TimeUnit,
};

/// The second derivative the matching swaptions are found with has a rounding
/// error of 1e-5 to 1e-4 of its value, which differs from C++'s.
const MATCHING_TOLERANCE: Real = 1.0e-4;

const TYPES: [SwapType; 2] = [SwapType::Payer, SwapType::Receiver];

fn today() -> Date {
    Date::new(30, Month::April, 2014).unwrap()
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

const fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

struct Market {
    curve: Arc<dyn YieldTermStructure>,
    ois: Arc<dyn YieldTermStructure>,
    euribor: Arc<IborIndex>,
    volatility: ConstantSwaptionVolatility,
    fixed_schedule: Schedule,
    floating_schedule: Schedule,
    exercise: Exercise,
    model: Arc<RwLock<Gsr>>,
}

impl Market {
    fn new() -> Self {
        let act365 = DayCounter::new(Actual365Fixed::new());
        let flat = |rate| -> Arc<dyn YieldTermStructure> {
            Arc::new(FlatForward::continuous(today(), rate, act365.clone()).unwrap())
        };
        let (curve, ois) = (flat(0.025), flat(0.02));
        let following = BusinessDayConvention::Following;
        let calendar = target();
        let advance = |date, n, unit| calendar.advance(date, n, unit, following, false).unwrap();
        let effective = advance(today(), 2, TimeUnit::Days);
        let maturity = advance(effective, 5, TimeUnit::Years);
        let modified = BusinessDayConvention::ModifiedFollowing;
        let schedule = |months| {
            Schedule::new(
                effective,
                maturity,
                Period::new(months, TimeUnit::Months),
                target(),
                modified,
                modified,
                DateGenerationRule::Forward,
                false,
                None,
                None,
            )
            .unwrap()
        };
        let fixed_schedule = schedule(12);
        let dates: Vec<Date> = fixed_schedule.dates()[1..5]
            .iter()
            .map(|&date| advance(date, -2, TimeUnit::Days))
            .collect();
        let model = Gsr::new(
            Arc::clone(&curve),
            dates[..3].to_vec(),
            &[0.008, 0.009, 0.010, 0.011],
            0.02,
            60.0,
        )
        .unwrap();
        let euribor =
            Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&curve)));
        Self {
            euribor: Arc::new(euribor.unwrap().into_ibor()),
            volatility: ConstantSwaptionVolatility::new(
                today(),
                target(),
                modified,
                0.2,
                act365,
                VolatilityType::ShiftedLognormal,
                0.0,
            ),
            floating_schedule: schedule(6),
            fixed_schedule,
            exercise: Exercise::bermudan(dates, false).unwrap(),
            model: Arc::new(RwLock::new(model)),
            curve,
            ois,
        }
    }

    fn swap_index(&self, tenor: i32) -> Arc<SwapIndex> {
        let index = EuriborSwapIsdaFixA::with_curves(
            years(tenor),
            Some(Arc::clone(&self.curve)),
            Some(Arc::clone(&self.ois)),
        );
        Arc::new(index.unwrap().into_swap_index())
    }

    /// Discounting on the model's curve, or on the other and at a spread.
    fn settings(
        &self,
        points: usize,
        adjusted: bool,
        probabilities: ExerciseProbabilityKind,
    ) -> Gaussian1dExoticSettings {
        let spread: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.01));
        Gaussian1dExoticSettings {
            integration: integration(points),
            oas: adjusted.then_some(spread),
            discount_curve: adjusted.then(|| Arc::clone(&self.ois)),
            probabilities: Some(probabilities),
        }
    }

    fn nonstandard_swap(&self, swap_type: SwapType) -> NonstandardSwap {
        let periods = [0.0, 1.0, 2.0, 3.0, 4.0];
        NonstandardSwap::new(
            NonstandardSwapTerms::new(
                swap_type,
                periods.map(|i| 1.0 - 0.15 * i).to_vec(),
                periods
                    .iter()
                    .flat_map(|i| [1.0 - 0.15 * i, 0.95 - 0.15 * i])
                    .collect(),
                self.fixed_schedule.clone(),
                periods.map(|i| 0.025 + 0.002 * i).to_vec(),
                thirty360(),
                self.floating_schedule.clone(),
                FloatingLegIndex::Ibor(Arc::clone(&self.euribor)),
                act360(),
            )
            .with_gearings_and_spreads(vec![1.1; 10], vec![0.001; 10])
            .with_intermediate_capital_exchange(true)
            .with_final_capital_exchange(true),
        )
        .unwrap()
    }

    fn nonstandard_engine(
        &self,
        settings: Gaussian1dExoticSettings,
    ) -> Gaussian1dNonstandardSwaptionEngine<Gsr> {
        Gaussian1dNonstandardSwaptionEngine::new(Arc::clone(&self.model), settings, today())
    }

    /// Paying the ten-year swap rate for Euribor.
    fn cms_swap(&self, swap_type: SwapType) -> FloatFloatSwap {
        let cms = self.swap_index(10);
        FloatFloatSwap::new(
            swap_type,
            FloatFloatLegTerms::new(1.0, self.fixed_schedule.clone(), cms, thirty360()),
            self.euribor_leg(1.0),
            false,
            false,
        )
        .unwrap()
    }

    fn euribor_leg(&self, nominal: Real) -> FloatFloatLegTerms {
        FloatFloatLegTerms::new(
            nominal,
            self.floating_schedule.clone(),
            Arc::clone(&self.euribor),
            act360(),
        )
        .with_spread(0.001)
    }

    /// Paying a multiple of a swap-rate spread, capped and floored, for
    /// capped Euribor, with the capital exchanged.
    fn cms_spread_swap(&self, swap_type: SwapType) -> FloatFloatSwap {
        let spread = SwapSpreadIndex::new("10-2", self.swap_index(10), self.swap_index(2)).unwrap();
        let nominals = [1.0, 0.9, 0.8, 0.7, 0.6];
        FloatFloatSwap::new(
            swap_type,
            FloatFloatLegTerms::new(
                1.0,
                self.fixed_schedule.clone(),
                Arc::new(spread),
                thirty360(),
            )
            .with_nominals(nominals.to_vec())
            .with_gearing(4.0)
            .with_spread(0.02)
            .with_cap(0.03)
            .with_floor(0.0195),
            self.euribor_leg(1.0)
                .with_nominals(nominals.iter().flat_map(|&n| [n, n]).collect())
                .with_cap(0.04),
            true,
            true,
        )
        .unwrap()
    }

    fn float_float_engine(
        &self,
        settings: Gaussian1dExoticSettings,
    ) -> Gaussian1dFloatFloatSwaptionEngine<Gsr> {
        Gaussian1dFloatFloatSwaptionEngine::new(Arc::clone(&self.model), settings, today())
    }
}

fn act360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn thirty360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn integration(points: usize) -> Gaussian1dIntegration {
    Gaussian1dIntegration {
        points,
        ..Gaussian1dIntegration::default()
    }
}

#[track_caller]
fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "got {actual}, expected {expected}"
    );
}

#[track_caller]
fn assert_all_close(actual: &[Real], expected: &[Real]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_close(actual, expected, 1.0e-9);
    }
}

/// Where a swap ends, its nominal and rate, its type, and the swaption's
/// market value.
type Helper = (&'static str, Real, Real, SwapType, Real);

#[track_caller]
fn assert_basket(actual: &[SwaptionHelper], expected: &[Helper], tolerance: Real) {
    assert_eq!(actual.len(), expected.len());
    for (helper, &(end, nominal, rate, swap_type, value)) in actual.iter().zip(expected) {
        let args = helper.arguments();
        assert_eq!(
            helper.fixed_schedule().dates().last().unwrap().to_string(),
            end
        );
        assert_close(args.nominal, nominal, tolerance);
        assert_close(helper.exercise_rate(), rate, tolerance);
        assert_eq!(
            args.swap_type == rustingale_models::SwapType::Payer,
            swap_type == SwapType::Payer
        );
        assert_close(helper.market_value(), value, tolerance);
        assert_close(helper.volatility().value().unwrap(), 0.2, 0.0);
    }
}

/// At the money, and the same whatever the exotic swaption.
const NAIVE: [Helper; 4] = [
    (
        "May 6th, 2019",
        1.0,
        0.025_301_311_199_6,
        SwapType::Receiver,
        0.007_520_931_755_82,
    ),
    (
        "May 6th, 2019",
        1.0,
        0.025_283_267_189_9,
        SwapType::Receiver,
        0.007_901_329_990_07,
    ),
    (
        "May 6th, 2019",
        1.0,
        0.025_283_233_145_8,
        SwapType::Receiver,
        0.006_373_198_565_57,
    ),
    (
        "May 6th, 2019",
        1.0,
        0.025_283_507_010_1,
        SwapType::Receiver,
        0.003_619_944_620_65,
    ),
];

#[test]
fn nonstandard_swaptions_match_cpp() {
    use ExerciseProbabilityKind::{Digital, Naive};
    let market = Market::new();
    let expected = [
        [
            (
                0.009_555_026_393_43,
                [
                    0.312_042_445_515,
                    0.151_247_670_412,
                    0.101_344_514_895,
                    0.077_707_503_016_7,
                    0.370_705_958_428,
                ],
            ),
            (
                0.009_671_803_193_3,
                [
                    0.220_010_873_279,
                    0.098_264_219_536_7,
                    0.061_942_169_810_7,
                    0.045_245_188_522_6,
                    0.545_236_945_343,
                ],
            ),
            (
                0.009_671_803_193_3,
                [
                    0.308_937_571_305,
                    0.148_236_519_891,
                    0.098_338_554_410_9,
                    0.074_652_366_711_8,
                    0.356_131_339_658,
                ],
            ),
        ],
        [
            (
                0.012_122_250_297_4,
                [
                    0.273_317_545_108,
                    0.182_777_862_773,
                    0.150_208_468_116,
                    0.085_090_478_814_5,
                    0.296_219_339_146,
                ],
            ),
            (
                0.011_644_445_349_6,
                [
                    0.367_859_731_683,
                    0.232_729_625_705,
                    0.164_212_585_004,
                    0.081_052_970_577_9,
                    0.132_095_561_731,
                ],
            ),
            (
                0.011_644_445_349_6,
                [
                    0.270_597_990_094,
                    0.179_138_985_854,
                    0.145_753_163_16,
                    0.081_745_074_562_1,
                    0.284_573_224_908,
                ],
            ),
        ],
    ];
    for (swap_type, expected) in TYPES.into_iter().zip(expected) {
        let swap = market.nonstandard_swap(swap_type);
        let swaption = NonstandardSwaption::physical(swap, market.exercise.clone());
        let runs = [(false, Digital), (true, Naive), (true, Digital)];
        for ((adjusted, kind), (value, probabilities)) in runs.into_iter().zip(expected) {
            let engine = market.nonstandard_engine(market.settings(32, adjusted, kind));
            let results = engine.calculate(&swaption).unwrap();
            assert_close(results.value, value, 1.0e-12);
            assert_all_close(&results.exercise_probabilities, &probabilities);
        }
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "mostly expected values")]
fn baskets_of_nonstandard_swaptions_match_cpp() {
    let market = Market::new();
    let matching: [Helper; 4] = [
        (
            "September 5th, 2018",
            0.802_089_841_1,
            0.025_624_090_527_8,
            SwapType::Payer,
            0.004_714_919_296_59,
        ),
        (
            "December 5th, 2018",
            0.680_130_156_428,
            0.026_779_815_146_6,
            SwapType::Payer,
            0.003_665_882_560_13,
        ),
        (
            "March 5th, 2019",
            0.555_026_302_245,
            0.027_861_895_742_8,
            SwapType::Payer,
            0.002_329_729_574_84,
        ),
        (
            "May 7th, 2019",
            0.436_252_122_428,
            0.028_930_726_953_4,
            SwapType::Payer,
            0.001_071_904_889_5,
        ),
    ];
    let rebated: [[Helper; 4]; 2] = [
        [
            (
                "September 5th, 2018",
                0.794_409_190_122,
                0.029_528_396_044_5,
                SwapType::Payer,
                0.001_718_317_644_47,
            ),
            (
                "December 5th, 2018",
                0.686_585_768_356,
                0.022_159_777_705_1,
                SwapType::Receiver,
                0.002_292_762_715_31,
            ),
            (
                "March 5th, 2019",
                0.556_682_469_592,
                0.025_867_981_033_4,
                SwapType::Payer,
                0.003_013_474_354_98,
            ),
            (
                "May 7th, 2019",
                0.439_191_586_42,
                0.021_891_736_287_1,
                SwapType::Receiver,
                0.000_907_315_227_945,
            ),
        ],
        [
            (
                "September 5th, 2018",
                0.809_764_777_693,
                0.021_781_712_432_9,
                SwapType::Receiver,
                0.001_552_583_690_23,
            ),
            (
                "December 5th, 2018",
                0.673_667_347_523,
                0.031_474_064_854_9,
                SwapType::Payer,
                0.001_622_489_583_81,
            ),
            (
                "March 5th, 2019",
                0.553_369_776_65,
                0.029_866_605_487_5,
                SwapType::Payer,
                0.001_784_740_762_77,
            ),
            (
                "May 7th, 2019",
                0.433_311_374_265,
                0.036_066_031_168_7,
                SwapType::Payer,
                0.000_481_767_002_024,
            ),
        ],
    ];
    let base = market.swap_index(10);
    for ((swap_type, rebated), value) in TYPES
        .into_iter()
        .zip(rebated)
        .zip([0.011_297_178_954_8, 0.014_452_279_651_4])
    {
        let swap = market.nonstandard_swap(swap_type);
        let settings = market.settings(32, true, ExerciseProbabilityKind::Naive);
        let engine = market.nonstandard_engine(settings);
        let basket = |swaption: &NonstandardSwaption, basket_type| {
            engine
                .calibration_basket(swaption, &base, &market.volatility, basket_type)
                .unwrap()
        };
        let plain = NonstandardSwaption::physical(swap.clone(), market.exercise.clone());
        assert_basket(
            &basket(&plain, CalibrationBasketType::Naive),
            &NAIVE,
            1.0e-9,
        );
        let by_greeks = CalibrationBasketType::MaturityStrikeByDeltaGamma;
        assert_basket(&basket(&plain, by_greeks), &matching, MATCHING_TOLERANCE);

        let exercise = RebatedExercise::new(
            market.exercise.clone(),
            vec![-0.01, 0.008, 0.002, 0.003],
            5,
            target(),
            BusinessDayConvention::Following,
        );
        let swaption = NonstandardSwaption::physical(swap, exercise.unwrap());
        assert_close(engine.calculate(&swaption).unwrap().value, value, 1.0e-12);
        assert_basket(&basket(&swaption, by_greeks), &rebated, MATCHING_TOLERANCE);
    }
}

#[test]
fn a_standard_swaption_has_the_same_value_as_a_nonstandard_one() {
    let market = Market::new();
    let swap = VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Payer,
        nominal: 100.0,
        fixed_schedule: market.fixed_schedule.clone(),
        fixed_rate: 0.025,
        fixed_day_count: thirty360(),
        floating_schedule: market.floating_schedule.clone(),
        ibor_index: Arc::clone(&market.euribor),
        spread: 0.0,
        floating_day_count: act360(),
        payment_convention: None,
        use_indexed_coupons: None,
    })
    .unwrap();
    let exercise = Exercise::european(market.exercise.date(1).unwrap());
    let standard = Swaption::physical(swap, exercise);
    let pricer = Gaussian1dSwaptionPricer::new(Arc::clone(&market.model));
    let expected = Gaussian1dSwaptionEngine::new(pricer, today())
        .calculate(&standard)
        .unwrap()
        .value;
    let engine = market.nonstandard_engine(Gaussian1dExoticSettings::default());
    let swaption = NonstandardSwaption::try_from(&standard).unwrap();
    let value = engine.calculate(&swaption).unwrap().value;
    assert_close(value, expected, 1.0e-12);
    assert_close(value, 1.322_136_737_46, 1.0e-10);
}

/// Value, underlying value and probabilities.
type FloatFloatCase = (Real, Real, [Real; 5]);

/// The case's first three runs, and the one of an option already running.
fn check_float_float(
    market: &Market,
    swap: &FloatFloatSwap,
    expected: &[FloatFloatCase; 3],
    late: (Real, [Real; 5]),
) {
    use ExerciseProbabilityKind::{Digital, Naive};
    let swaption = FloatFloatSwaption::physical(swap.clone(), market.exercise.clone());
    let runs = [(false, Digital), (true, Naive), (true, Digital)];
    for (i, ((adjusted, kind), (value, underlying, probabilities))) in
        runs.into_iter().zip(expected).enumerate()
    {
        let mut settings = market.settings(16, adjusted, kind);
        settings.integration.flat_payoff_extrapolation = i == 2;
        let engine = market
            .float_float_engine(settings)
            .with_todays_exercise(adjusted);
        let results = engine.calculate(&swaption).unwrap();
        assert_close(results.value, *value, 1.0e-11);
        assert_close(results.underlying_value, *underlying, 1.0e-11);
        assert_all_close(&results.exercise_probabilities, probabilities);
    }

    let mut dates = market.exercise.dates().to_vec();
    dates.push(today());
    let exercise = Exercise::bermudan(dates, false).unwrap();
    let swaption = FloatFloatSwaption::physical(swap.clone(), exercise);
    let settings = Gaussian1dExoticSettings {
        oas: None,
        ..market.settings(16, true, Naive)
    };
    let results = market
        .float_float_engine(settings)
        .calculate(&swaption)
        .unwrap();
    assert_close(results.value, late.0, 1.0e-11);
    assert_all_close(&results.exercise_probabilities, &late.1);
}

#[test]
fn cms_swaptions_match_cpp() {
    let market = Market::new();
    check_float_float(
        &market,
        &market.cms_swap(SwapType::Payer),
        &[
            (
                0.001_918_999_059_91,
                0.013_902_049_004_5,
                [
                    0.522_898_612_289,
                    0.083_922_851_245_7,
                    0.074_395_233_786_9,
                    0.059_480_625_074_4,
                    0.271_298_741_79,
                ],
            ),
            (
                0.001_982_888_564_57,
                0.002_388_600_839_26,
                [
                    0.409_812_332_728,
                    0.058_443_707_301_6,
                    0.048_831_243_602,
                    0.037_499_519_842_2,
                    0.422_858_945_129,
                ],
            ),
            (
                0.001_982_888_564_38,
                0.002_388_600_838_96,
                [
                    0.517_695_684_164,
                    0.082_252_053_032_9,
                    0.072_188_610_830_9,
                    0.057_142_093_914_6,
                    0.260_632_401_948,
                ],
            ),
        ],
        (
            0.001_852_480_114_47,
            [
                0.413_931_015_146,
                0.059_630_883_038_5,
                0.050_323_891_013_1,
                0.039_034_181_763,
                0.440_164_380_603,
            ],
        ),
    );
    check_float_float(
        &market,
        &market.cms_swap(SwapType::Receiver),
        &[
            (
                0.001_201_727_319_22,
                -0.013_902_049_003,
                [
                    0.036_027_239_429_8,
                    0.233_530_638_257,
                    0.161_501_335_774,
                    0.145_713_421_265,
                    0.411_254_078_251,
                ],
            ),
            (
                0.001_156_097_635_5,
                -0.002_388_600_837_73,
                [
                    0.064_208_620_502_1,
                    0.349_507_642_708,
                    0.207_995_397_406,
                    0.153_368_487_591,
                    0.198_773_921_506,
                ],
            ),
            (
                0.001_156_097_635_24,
                -0.002_388_600_838_96,
                [
                    0.035_668_762_408,
                    0.228_881_337_535,
                    0.156_711_075_207,
                    0.139_984_574_678,
                    0.395_085_275_834,
                ],
            ),
        ],
        (
            0.001_248_757_836_43,
            [
                0.064_853_927_866_4,
                0.356_607_243_545,
                0.214_353_289_783,
                0.159_645_068_698,
                0.206_908_712_817,
            ],
        ),
    );
}

#[test]
fn cms_spread_swaptions_match_cpp() {
    let market = Market::new();
    check_float_float(
        &market,
        &market.cms_spread_swap(SwapType::Payer),
        &[
            (
                0.016_271_488_472_5,
                0.117_069_759_407,
                [
                    0.522_898_612_289,
                    0.083_922_851_245_7,
                    0.074_395_233_786_9,
                    0.059_480_625_074_4,
                    0.271_298_741_79,
                ],
            ),
            (
                0.016_078_469_125_7,
                0.013_155_732_201_2,
                [
                    0.409_812_332_728,
                    0.058_443_707_301_6,
                    0.048_831_243_602,
                    0.037_499_519_842_2,
                    0.422_858_945_129,
                ],
            ),
            (
                0.016_078_469_125,
                0.013_155_732_200_1,
                [
                    0.517_695_684_164,
                    0.082_252_053_032_9,
                    0.072_188_610_830_9,
                    0.057_142_093_914_6,
                    0.260_632_401_948,
                ],
            ),
        ],
        (
            0.016_467_039_815_7,
            [
                0.413_931_015_146,
                0.059_630_883_038_5,
                0.050_323_891_013_1,
                0.039_034_181_763,
                0.440_164_380_603,
            ],
        ),
    );
    check_float_float(
        &market,
        &market.cms_spread_swap(SwapType::Receiver),
        &[
            (
                0.011_581_125_886_5,
                -0.117_069_759_399,
                [
                    0.176_243_106_067,
                    0.147_564_605_159,
                    0.141_335_236_939,
                    0.133_699_912_692,
                    0.388_785_787_628,
                ],
            ),
            (
                0.011_342_189_998_6,
                -0.013_155_732_193,
                [
                    0.254_636_762_066,
                    0.212_985_668_663,
                    0.181_615_173_184,
                    0.140_609_104_179,
                    0.186_898_099_857,
                ],
            ),
            (
                0.011_342_189_995_6,
                -0.013_155_732_200_1,
                [
                    0.174_489_457_861,
                    0.144_626_779_825,
                    0.137_143_119_214,
                    0.128_443_387_372,
                    0.373_500_345_087,
                ],
            ),
        ],
        (
            0.011_825_322_062_2,
            [
                0.257_195_904_07,
                0.217_312_078_294,
                0.187_166_688_936,
                0.146_363_509_537,
                0.194_546_875_044,
            ],
        ),
    );
}

#[test]
fn exercising_today_is_worth_the_underlying() {
    let market = Market::new();
    let mut dates = market.exercise.dates().to_vec();
    dates.push(today());
    let exercise = Exercise::bermudan(dates, false).unwrap();
    let swap = market.cms_swap(SwapType::Payer);
    let swaption = FloatFloatSwaption::physical(swap, exercise);
    let settings = Gaussian1dExoticSettings {
        oas: None,
        ..market.settings(16, true, ExerciseProbabilityKind::Naive)
    };
    let engine = market
        .float_float_engine(settings)
        .with_todays_exercise(true);
    let results = engine.calculate(&swaption).unwrap();
    assert_close(results.value, 0.002_117_457_891_85, 1.0e-11);
    assert_close(results.value, results.underlying_value, 1.0e-15);
    assert_all_close(
        &results.exercise_probabilities,
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
}

#[test]
fn baskets_of_float_float_swaptions_match_cpp() {
    let market = Market::new();
    let base = market.swap_index(10);
    let cms: [Helper; 4] = [
        (
            "November 5th, 2021",
            0.053_775_110_373_7,
            0.021_025_467_647_5,
            SwapType::Receiver,
            0.000_139_661_487_588,
        ),
        (
            "February 7th, 2022",
            0.045_830_870_235_7,
            0.023_146_009_506_3,
            SwapType::Receiver,
            0.000_422_532_051_229,
        ),
        (
            "January 5th, 2022",
            0.037_704_928_003_4,
            0.025_314_669_095_9,
            SwapType::Payer,
            0.000_545_852_617_66,
        ),
        (
            "December 7th, 2021",
            0.024_426_308_072_3,
            0.027_766_712_512_3,
            SwapType::Payer,
            0.000_238_792_679_628,
        ),
    ];
    let spread: [Helper; 4] = [
        (
            "November 5th, 2031",
            0.264_916_053_121,
            0.023_157_031_008_2,
            SwapType::Receiver,
            0.003_766_381_676_94,
        ),
        (
            "June 5th, 2025",
            0.307_379_877_122,
            0.023_466_631_551_7,
            SwapType::Receiver,
            0.004_681_650_393_92,
        ),
        (
            "June 5th, 2020",
            0.532_349_857_614,
            0.023_467_856_681_4,
            SwapType::Receiver,
            0.003_734_815_875_68,
        ),
        (
            "January 7th, 2020",
            0.460_292_125_494,
            0.023_838_484_259,
            SwapType::Receiver,
            0.002_212_238_689_66,
        ),
    ];
    // C++ was run with flat extrapolation here
    let mut settings = market.settings(16, true, ExerciseProbabilityKind::Digital);
    settings.integration.flat_payoff_extrapolation = true;
    let engine = market
        .float_float_engine(settings)
        .with_todays_exercise(true);
    for (swap, expected) in [
        (market.cms_swap(SwapType::Payer), cms),
        (market.cms_spread_swap(SwapType::Receiver), spread),
    ] {
        let swaption = FloatFloatSwaption::physical(swap, market.exercise.clone());
        let basket = |basket_type| {
            engine
                .calibration_basket(&swaption, &base, &market.volatility, basket_type)
                .unwrap()
        };
        assert_basket(&basket(CalibrationBasketType::Naive), &NAIVE, 1.0e-9);
        let by_greeks = CalibrationBasketType::MaturityStrikeByDeltaGamma;
        assert_basket(&basket(by_greeks), &expected, MATCHING_TOLERANCE);
    }
}

/// A rebate paid at once has C++'s value. C++ discounts one paid later as if
/// the model were in its central state, and on the model's curve instead of
/// the engine's.
#[test]
fn rebates_of_float_float_swaptions_are_discounted_in_the_state() {
    let market = Market::new();
    let settings = Gaussian1dExoticSettings {
        integration: integration(16),
        discount_curve: Some(Arc::clone(&market.ois)),
        ..Gaussian1dExoticSettings::default()
    };
    let engine = market
        .float_float_engine(settings)
        .with_todays_exercise(true);
    let value = |settlement_days| {
        let exercise = RebatedExercise::uniform(
            market.exercise.clone(),
            0.01,
            settlement_days,
            target(),
            BusinessDayConvention::Following,
        );
        let swap = market.cms_swap(SwapType::Payer);
        let swaption = FloatFloatSwaption::physical(swap, exercise);
        engine.calculate(&swaption).unwrap().value
    };
    assert_close(value(0), 0.011_224_046_07, 1.0e-11);
    let later = value(250);
    let cpp = 0.011_027_979_291_4;
    assert!(
        (later - cpp).abs() > 1.0e-6 && (later - cpp).abs() < 1.0e-4,
        "{later}"
    );
}

#[test]
fn par_yield_settlement_and_expired_options() {
    let market = Market::new();
    let engine = market.nonstandard_engine(Gaussian1dExoticSettings::default());
    let swap = market.nonstandard_swap(SwapType::Payer);
    let settled = NonstandardSwaption::new(
        swap.clone(),
        market.exercise.clone(),
        SettlementType::Cash,
        SettlementMethod::ParYieldCurve,
    );
    assert!(engine.calculate(&settled.unwrap()).is_err());
    let expired = NonstandardSwaption::physical(swap, Exercise::european(today()));
    assert_close(engine.calculate(&expired).unwrap().value, 0.0, 0.0);
}
