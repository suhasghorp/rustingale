//! Swaption engines on short-rate models and the counterparty-risk swap
//! engine, against values from programs linked to QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{Rate, Real, Spread};
use rustingale_engines::{
    BachelierSwaptionEngine, CounterpartyAdjSwapEngine, DiscountingSwapEngine, G2SwaptionEngine,
    Gaussian1dJamshidianSwaptionEngine, Gaussian1dSwaptionEngine, JamshidianSwaptionEngine,
    MakeVanillaSwap, TreeSwaptionEngine,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{
    PricingEngine, SettlementMethod, SettlementType, SwapType, Swaption, SwaptionResults,
    VanillaSwap,
};
use rustingale_models::{
    ExerciseProbabilityKind, G2, G2SwaptionPricer, Gaussian1dJamshidianSwaptionPricer,
    Gaussian1dSwaptionPricer, Gsr, HullWhite, JamshidianSwaptionPricer, SwaptionArguments,
    SwaptionPricer, Vasicek,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn today() -> Date {
    date(15, Month::February, 2002)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(date(19, Month::February, 2002), rate, act365()).unwrap())
}

fn index(curve: &Arc<dyn YieldTermStructure>) -> Arc<IborIndex> {
    Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(curve)))
            .unwrap()
            .into_ibor(),
    )
}

#[track_caller]
fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected}, off by {}",
        (actual - expected).abs()
    );
}

/// A 1-into-5-year swaption's underlying at 5%.
fn forward_swap(index: &Arc<IborIndex>, swap_type: SwapType, spread: Spread) -> VanillaSwap {
    MakeVanillaSwap::new(Period::new(5, TimeUnit::Years), Arc::clone(index), today())
        .with_fixed_rate(0.05)
        .with_forward_start(Period::new(1, TimeUnit::Years))
        .with_nominal(100.0)
        .with_floating_leg_spread(spread)
        .with_type(swap_type)
        .build()
        .unwrap()
}

type Engine = Box<dyn PricingEngine<Swaption, Results = SwaptionResults>>;

struct Engines {
    jamshidian: Engine,
    vasicek: Engine,
    gaussian_jamshidian: Engine,
    g2: Engine,
    gaussian: Engine,
    gaussian_with_discount: Engine,
    tree: Engine,
}

fn gsr(curve: &Arc<dyn YieldTermStructure>) -> Arc<RwLock<Gsr>> {
    Arc::new(RwLock::new(
        Gsr::new(Arc::clone(curve), Vec::new(), &[0.01], 0.05, 60.0).unwrap(),
    ))
}

fn engines(curve: &Arc<dyn YieldTermStructure>) -> Engines {
    let hull_white = HullWhite::new(Arc::clone(curve), 0.05, 0.01).unwrap();
    let vasicek = Vasicek::with_defaults().unwrap();
    let g2 = G2::with_defaults(Arc::clone(curve)).unwrap();
    let gsr = gsr(curve);
    Engines {
        jamshidian: Box::new(JamshidianSwaptionEngine::new(
            JamshidianSwaptionPricer::new(Arc::new(RwLock::new(hull_white.clone()))),
            today(),
        )),
        vasicek: Box::new(JamshidianSwaptionEngine::new(
            JamshidianSwaptionPricer::with_term_structure(
                Arc::new(RwLock::new(vasicek)),
                Arc::clone(curve),
            ),
            today(),
        )),
        gaussian_jamshidian: Box::new(Gaussian1dJamshidianSwaptionEngine::new(
            Gaussian1dJamshidianSwaptionPricer::new(Arc::clone(&gsr)),
            today(),
        )),
        g2: Box::new(G2SwaptionEngine::new(
            G2SwaptionPricer::new(Arc::new(RwLock::new(g2)), 6.0, 64),
            today(),
        )),
        gaussian: Box::new(Gaussian1dSwaptionEngine::new(
            Gaussian1dSwaptionPricer::new(Arc::clone(&gsr)),
            today(),
        )),
        gaussian_with_discount: Box::new(Gaussian1dSwaptionEngine::new(
            Gaussian1dSwaptionPricer::with_params(gsr, 64, 7.0, true, false, Some(flat(0.04))),
            today(),
        )),
        tree: Box::new(TreeSwaptionEngine::new(Arc::new(hull_white), 50, today())),
    }
}

#[test]
fn european_engines_match_cpp() {
    let curve = flat(0.048_758_25);
    let index = index(&curve);
    let e = engines(&curve);
    for (swap_type, expected) in [
        (
            SwapType::Payer,
            [
                1.493_636_501_033_71,
                1.493_165_698_296_51,
                1.494_384_825_342_57,
                0.917_598_922_979_568,
                1.494_854_660_542_7,
                1.518_574_672_661_35,
                1.461_009_290_580_93,
            ],
        ),
        (
            SwapType::Receiver,
            [
                1.495_314_815_433_62,
                1.125_987_446_248_94,
                1.496_056_973_294_13,
                0.931_083_996_023_265,
                1.495_687_599_993_92,
                1.566_743_464_537_32,
                1.462_435_646_582_08,
            ],
        ),
    ] {
        let swap = forward_swap(&index, swap_type, 0.0);
        let expiry = date(17, Month::February, 2003);
        let swaption = Swaption::physical(&swap, Exercise::european(expiry));
        for ((engine, expected), tolerance) in [
            &e.jamshidian,
            &e.vasicek,
            &e.gaussian_jamshidian,
            &e.g2,
            &e.gaussian,
            &e.gaussian_with_discount,
            &e.tree,
        ]
        .into_iter()
        .zip(expected)
        .zip([1e-9, 1e-9, 1e-9, 1e-10, 1e-10, 1e-10, 1e-10])
        {
            assert_close(
                engine.calculate(&swaption).unwrap().value,
                expected,
                tolerance,
            );
        }
    }
}

#[test]
fn spreads_match_cpp() {
    let curve = flat(0.048_758_25);
    let index = index(&curve);
    let e = engines(&curve);
    let expiry = date(17, Month::February, 2003);
    for (swap_type, expected) in [
        (
            SwapType::Payer,
            [
                1.399_350_735_284_02,
                1.955_220_821_783_34,
                1.989_870_600_638_96,
                1.981_870_435_205_05,
            ],
        ),
        (
            SwapType::Receiver,
            [
                0.565_409_722_643_537,
                1.109_121_149_986_54,
                1.163_518_483_041_85,
                1.135_322_768_528_8,
            ],
        ),
    ] {
        let swap = forward_swap(&index, swap_type, 0.002);
        let swaption = Swaption::physical(&swap, Exercise::european(expiry));
        for (engine, expected) in [&e.g2, &e.gaussian, &e.gaussian_with_discount, &e.tree]
            .into_iter()
            .zip(expected)
        {
            assert_close(engine.calculate(&swaption).unwrap().value, expected, 1e-10);
        }
        for engine in [&e.jamshidian, &e.vasicek, &e.gaussian_jamshidian] {
            assert!(engine.calculate(&swaption).is_err());
        }
    }
}

#[test]
fn exercise_probabilities_match_cpp() {
    let curve = flat(0.048_758_25);
    let index = index(&curve);
    let model = gsr(&curve);
    for (swap_type, spread, value, flat_value, naive, digital) in [
        (
            SwapType::Payer,
            0.0,
            2.188_719_277_223_58,
            2.188_719_277_205_36,
            [
                0.176_338_438_785_747,
                0.125_011_413_351_433,
                0.085_611_505_537_579_2,
                0.069_372_482_946_463_1,
                0.060_212_536_397_078_1,
                0.483_711_380_397_185,
            ],
            [
                0.228_152_477_396_574,
                0.162_776_762_820_224,
                0.110_122_073_305_016,
                0.087_028_510_295_587_2,
                0.072_972_800_711_320_6,
                0.358_540_564_307_617,
            ],
        ),
        (
            SwapType::Receiver,
            0.002,
            1.805_754_592_847,
            1.805_754_592_847_05,
            [
                0.206_088_884_587_45,
                0.193_997_029_223_826,
                0.128_679_423_034_782,
                0.103_379_347_764_217,
                0.086_166_312_485_304_6,
                0.281_926_893_133_215,
            ],
            [
                0.157_543_851_744_651,
                0.150_825_586_044_589,
                0.103_576_786_168_22,
                0.087_681_219_729_932_7,
                0.078_213_035_803_054_8,
                0.403_763_714_244_236,
            ],
        ),
    ] {
        let swap = forward_swap(&index, swap_type, spread);
        let exercises: Vec<Date> = swap
            .fixed_leg()
            .iter()
            .map(|cf| cf.as_coupon().unwrap().accrual_start_date())
            .map(|d| index.fixing_date(d).unwrap())
            .collect();
        let swaption = Swaption::physical(&swap, Exercise::bermudan(exercises, false).unwrap());
        let price = |pricer| {
            Gaussian1dSwaptionEngine::new(pricer, today())
                .calculate(&swaption)
                .unwrap()
        };

        let plain = price(Gaussian1dSwaptionPricer::new(Arc::clone(&model)));
        assert_close(plain.value, value, 1e-10);
        assert_eq!(plain.exercise_probabilities, []);

        let with_naive = price(
            Gaussian1dSwaptionPricer::new(Arc::clone(&model))
                .with_probabilities(ExerciseProbabilityKind::Naive),
        );
        assert_close(with_naive.value, value, 1e-10);
        let with_digital = price(
            Gaussian1dSwaptionPricer::with_params(Arc::clone(&model), 64, 7.0, true, true, None)
                .with_probabilities(ExerciseProbabilityKind::Digital),
        );
        assert_close(with_digital.value, flat_value, 1e-10);
        for (results, expected) in [(with_naive, naive), (with_digital, digital)] {
            assert_eq!(results.exercise_probabilities.len(), 6);
            for (&p, e) in results.exercise_probabilities.iter().zip(expected) {
                assert_close(p, e, 1e-10);
            }
        }
        // not exactly one: the jumps at the exercise boundary are splined
        assert_close(naive.iter().sum(), 1.0, 1e-3);
    }
}

#[test]
fn settlement_and_exercise_are_checked() {
    let curve = flat(0.048_758_25);
    let index = index(&curve);
    let e = engines(&curve);
    let swap = forward_swap(&index, SwapType::Payer, 0.0);
    let expiry = date(17, Month::February, 2003);
    let cash = |method| {
        Swaption::new(
            &swap,
            Exercise::european(expiry),
            SettlementType::Cash,
            method,
        )
        .unwrap()
    };
    let physical = Swaption::physical(&swap, Exercise::european(expiry));
    let bermudan = Swaption::physical(
        &swap,
        Exercise::bermudan(vec![expiry, date(17, Month::February, 2004)], false).unwrap(),
    );
    let expired = Swaption::physical(&swap, Exercise::european(today()));
    for engine in [
        &e.jamshidian,
        &e.gaussian_jamshidian,
        &e.g2,
        &e.gaussian,
        &e.tree,
    ] {
        assert!(
            engine
                .calculate(&cash(SettlementMethod::ParYieldCurve))
                .is_err()
        );
        assert_eq!(
            engine
                .calculate(&cash(SettlementMethod::CollateralizedCashPrice))
                .unwrap()
                .value,
            engine.calculate(&physical).unwrap().value
        );
        assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    }
    for engine in [&e.jamshidian, &e.gaussian_jamshidian, &e.g2] {
        assert!(engine.calculate(&bermudan).is_err());
    }
}

/// A tree engine prices calibration helpers' swaptions as it does others.
#[test]
fn the_tree_engine_is_a_pricer() {
    let curve = flat(0.048_758_25);
    let swap = forward_swap(&index(&curve), SwapType::Payer, 0.0);
    let expiry = date(17, Month::February, 2003);
    let args = SwaptionArguments::from_legs(
        rustingale_models::SwapType::Payer,
        100.0,
        0.0,
        swap.fixed_leg(),
        swap.floating_leg(),
        expiry,
        today(),
    )
    .unwrap();
    let model = HullWhite::new(Arc::clone(&curve), 0.05, 0.01).unwrap();
    let shared = Arc::new(RwLock::new(model));
    let engine = TreeSwaptionEngine::with_term_structure(Arc::new(shared), 50, curve, today());
    assert_close(engine.npv(&args).unwrap(), 1.461_009_290_580_93, 1e-10);
}

struct Adjusted {
    value: Real,
    fair_rate: Rate,
}

#[test]
#[expect(clippy::too_many_lines, reason = "mostly expected values")]
fn counterparty_risk_matches_cpp() {
    let curve = flat(0.048_758_25);
    let index = index(&curve);
    let hazard = |rate: Rate| -> Arc<dyn DefaultProbabilityTermStructure> {
        Arc::new(FlatHazardRate::new(today(), rate, act365()))
    };
    let black = || {
        CounterpartyAdjSwapEngine::with_black_volatility(
            Arc::clone(&curve),
            0.2,
            hazard(0.03),
            0.4,
            today(),
        )
    };
    let engines = [
        black(),
        black().with_investor(hazard(0.01), 0.3),
        CounterpartyAdjSwapEngine::new(
            Arc::clone(&curve),
            Arc::new(BachelierSwaptionEngine::new(
                Arc::clone(&curve),
                0.01,
                act365(),
                today(),
            )),
            hazard(0.03),
            0.4,
            today(),
        )
        .with_investor(hazard(0.01), 0.3),
    ];
    let swap = |swap_type, rate, spread| {
        MakeVanillaSwap::new(Period::new(5, TimeUnit::Years), Arc::clone(&index), today())
            .with_fixed_rate(rate)
            .with_floating_leg_spread(spread)
            .with_type(swap_type)
            .with_nominal(100.0)
    };

    for (swap_type, rate, riskless, expected) in [
        (
            SwapType::Payer,
            0.05,
            -0.002_369_118_652_460_14,
            [
                Adjusted {
                    value: -0.076_647_525_071_36,
                    fair_rate: 0.049_822_966_256_78,
                },
                Adjusted {
                    value: -0.046_159_283_375_881_3,
                    fair_rate: 0.049_893_385_328_322_4,
                },
                Adjusted {
                    value: -0.046_324_491_920_471_8,
                    fair_rate: 0.049_893_003_744_089_5,
                },
            ],
        ),
        (
            SwapType::Receiver,
            0.045,
            -2.162_402_514_067_25,
            [
                Adjusted {
                    value: -2.236_659_683_477_74,
                    fair_rate: 0.050_166_040_726_124_4,
                },
                Adjusted {
                    value: -2.206_164_365_847_42,
                    fair_rate: 0.050_095_605_311_207_2,
                },
                Adjusted {
                    value: -2.206_329_574_392_01,
                    fair_rate: 0.050_095_986_895_440_1,
                },
            ],
        ),
    ] {
        let swap = swap(swap_type, rate, 0.0).build().unwrap();
        for (engine, expected) in engines.iter().zip(expected) {
            let results = engine.calculate(&swap).unwrap();
            assert_close(results.value, expected.value, 1e-9);
            assert_close(results.fair_rate, expected.fair_rate, 1e-11);
            assert_close(results.riskless.value, riskless, 1e-12);
            assert_close(
                results.value,
                riskless - results.credit_adjustment + results.debit_adjustment,
                1e-12,
            );
        }
    }

    // with a floating spread, C++'s exposures are to a swap without it, at
    // the fair rate with it. The spread is worth 0.5% on the fixed leg, and
    // the adjustment that of the swap above.
    let with_spread = swap(SwapType::Payer, 0.05, 0.005).build().unwrap();
    let plain = swap(SwapType::Payer, 0.05, 0.0).build().unwrap();
    let credit = |swap| engines[0].calculate(swap).unwrap().credit_adjustment;
    let cpp = 2.220_781_175_910_76 - 2.172_784_669_001_43;
    assert_close(credit(&with_spread), credit(&plain), 1e-4);
    assert!(credit(&with_spread) > 1.5 * cpp);

    // a swap under way
    index
        .add_fixing(date(15, Month::November, 2001), 0.06, false)
        .unwrap();
    let running = swap(SwapType::Payer, 0.05, 0.0)
        .with_effective_date(date(19, Month::November, 2001))
        .build()
        .unwrap();
    let results = engines[0].calculate(&running).unwrap();
    assert_close(results.value, 0.500_861_600_751_232, 1e-9);
    assert_close(results.fair_rate, 0.051_142_169_016_565_3, 1e-11);
    let riskless = DiscountingSwapEngine::new(Arc::clone(&curve), today())
        .calculate(&running)
        .unwrap();
    assert_eq!(results.riskless, riskless);
}
