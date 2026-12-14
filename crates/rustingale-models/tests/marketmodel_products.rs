//! Market-model products, exercise values, schemes and tools that QuantLib doesn't test.
//! The expected values come from `tools/quantlib-defects/marketmodel_products.cpp`, run
//! against QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff, Rate, Real, Size, Time, Volatility};
use rustingale_math::Matrix;
use rustingale_math::randomnumbers::DirectionIntegers;
use rustingale_math::statistics::SequenceStatisticsInc;
use rustingale_methods::montecarlo::generic_longstaff_schwartz_regression;
use rustingale_models::marketmodels::*;

const N: Size = 6;
const TOLERANCE: Real = 1e-13;

fn rate_times() -> Vec<Time> {
    (1..=N + 1).map(|i| 0.5 * i as Real).collect()
}
fn payment_times() -> Vec<Time> {
    rate_times()[1..].to_vec()
}
fn fixing_times() -> Vec<Time> {
    rate_times()[..N].to_vec()
}
fn accruals() -> Vec<Real> {
    vec![0.5; N]
}
fn forwards() -> Vec<Rate> {
    (0..N).map(|i| 0.04 + 0.002 * i as Real).collect()
}
fn evolution() -> EvolutionDescription {
    EvolutionDescription::with_evolution_times(rate_times(), fixing_times()).unwrap()
}

fn displaced_model(
    evolution: &EvolutionDescription,
    vol: Volatility,
    displacement: Real,
) -> Arc<dyn MarketModel> {
    let correlation =
        ExponentialForwardCorrelation::new(rate_times(), 0.5, 0.2, 1.0, Vec::new()).unwrap();
    let factors = if evolution.number_of_steps() < N {
        N
    } else {
        3
    };
    Arc::new(
        FlatVol::new(
            &[vol; N],
            &correlation,
            evolution.clone(),
            factors,
            forwards(),
            vec![displacement; N],
        )
        .unwrap(),
    )
}
fn model(evolution: &EvolutionDescription, vol: Volatility) -> Arc<dyn MarketModel> {
    displaced_model(evolution, vol, 0.01)
}
fn sobol() -> SobolBrownianGeneratorFactory {
    SobolBrownianGeneratorFactory::new(
        SobolBrownianOrdering::Diagonal,
        42,
        DirectionIntegers::Jaeckel,
    )
}

fn simulate(
    evolver: LogNormalFwdRateEvolver,
    product: Box<dyn MarketModelMultiProduct>,
    numeraire_value: Real,
    paths: Size,
) -> SequenceStatisticsInc {
    let mut stats = SequenceStatisticsInc::new(product.number_of_products());
    AccountingEngine::new(Box::new(evolver), product, numeraire_value)
        .unwrap()
        .multiple_path_values(&mut stats, paths)
        .unwrap();
    stats
}

/// Means over 1023 paths in the money-market measure.
fn price(product: impl Into<Box<dyn MarketModelMultiProduct>>) -> Vec<Real> {
    let product = product.into();
    let evolution = product.evolution();
    let evolver = LogNormalFwdRateEvolver::new(
        LogNormalScheme::PredictorCorrector,
        model(evolution, 0.2),
        &sobol(),
        money_market_measure(evolution),
        0,
    )
    .unwrap();
    simulate(evolver, product, 0.95, 1023).mean().unwrap()
}

#[track_caller]
fn assert_values(found: &[Real], expected: &[Real]) {
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() < TOLERANCE,
            "{found:?}, expected {expected:?}"
        );
    }
}

fn boxed(product: impl MarketModelMultiProduct) -> Box<dyn MarketModelMultiProduct> {
    Box::new(product)
}

fn swap(payer: bool) -> MultiStepSwap {
    MultiStepSwap::new(
        &rate_times(),
        accruals(),
        accruals(),
        payment_times(),
        0.045,
        payer,
    )
    .unwrap()
}
const RECEIVER: Real = 0.000_408_287_888_736_969;
const CALLED: Real = 0.012_214_322_062_890_8;
const CALLED_WITH_REBATE: Real = 0.026_280_863_732_168_1;
const TARN: Real = 0.035_272_686_701_087_3;

fn ratchet(payer: bool) -> MultiStepRatchet {
    MultiStepRatchet::new(
        &rate_times(),
        accruals(),
        payment_times(),
        RatchetTerms {
            floor_gearing: 0.9,
            fixing_gearing: 1.1,
            floor_spread: 0.001,
            fixing_spread: 0.0005,
            initial_floor: 0.041,
            payer,
        },
    )
    .unwrap()
}

fn tarn_terms(total_coupon: Real) -> TarnTerms {
    TarnTerms {
        accruals: accruals(),
        floating_accruals: accruals(),
        payment_times: payment_times(),
        floating_payment_times: payment_times(),
        total_coupon,
        strikes: vec![0.12; N],
        multipliers: vec![2.0; N],
        floating_spreads: vec![0.001; N],
    }
}
fn tarn(total_coupon: Real) -> MultiStepTarn {
    MultiStepTarn::new(&rate_times(), tarn_terms(total_coupon)).unwrap()
}

fn trigger() -> Box<dyn ExerciseStrategy> {
    Box::new(SwapRateTrigger::new(&rate_times(), vec![0.047; N], fixing_times()).unwrap())
}
fn rebate() -> MarketModelCashRebate {
    let mut amounts = Matrix::zeros(1, N);
    for i in 0..N {
        amounts[(0, i)] = 0.01 * (i + 1) as Real;
    }
    MarketModelCashRebate::new(evolution(), fixing_times(), amounts).unwrap()
}
fn called_with_rebate() -> CallSpecifiedMultiProduct {
    CallSpecifiedMultiProduct::new(boxed(swap(false)), trigger(), boxed(rebate())).unwrap()
}

#[test]
fn test_ratchet() {
    assert_values(&price(boxed(ratchet(true))), &[0.136_559_731_953_902]);
    assert_values(&price(boxed(ratchet(false))), &[-0.136_559_731_953_902]);
}

#[test]
fn test_tarn() {
    assert_values(&price(boxed(tarn(0.05))), &[TARN]);
    // not reached: the last coupon makes up the total
    assert_values(&price(boxed(tarn(0.5))), &[-0.299_220_947_012_268]);
}

#[test]
fn test_tarn_floating_payment_times() {
    // C++ pays the floating leg with the structured one whatever its own times.
    let paid_at_fixing = TarnTerms {
        floating_payment_times: fixing_times(),
        ..tarn_terms(0.05)
    };
    let early = price(boxed(
        MultiStepTarn::new(&rate_times(), paid_at_fixing).unwrap(),
    ))[0];
    // half a year's interest on floating coupons worth some 0.02 each
    assert!(early > TARN + 1e-4 && early < TARN + 5e-3, "{early}");
}

#[test]
fn test_one_step_swaps() {
    let coinitial =
        OneStepSwapStrip::coinitial(&rate_times(), accruals(), accruals(), payment_times(), 0.04)
            .unwrap();
    let coterminal =
        OneStepSwapStrip::coterminal(&rate_times(), accruals(), accruals(), payment_times(), 0.04)
            .unwrap();
    assert_values(
        &price(boxed(coinitial)),
        &[
            -1.159_961_574_166_83e-5,
            0.000_994_829_519_093_85,
            0.002_973_585_958_037_84,
            0.005_877_643_726_424_31,
            0.009_664_573_146_405_45,
            0.014_288_219_727_502,
        ],
    );
    assert_values(
        &price(boxed(coterminal)),
        &[
            0.014_288_219_727_502,
            0.014_299_819_343_243_7,
            0.013_293_390_208_408_2,
            0.011_314_633_769_464_2,
            0.008_410_576_001_077_71,
            0.004_623_646_581_096_59,
        ],
    );
}

#[test]
fn test_called_swaps() {
    let called = CallSpecifiedMultiProduct::without_rebate(boxed(swap(false)), trigger()).unwrap();
    assert_values(&price(boxed(called)), &[CALLED]);
    assert_values(&price(boxed(called_with_rebate())), &[CALLED_WITH_REBATE]);
    // on its own, the rebate pays on the first date
    assert_values(&price(boxed(rebate())), &[0.0095]);
}

#[test]
fn test_strategy_steps_pay_nothing() {
    // The strategy looks at the rates at times the swap doesn't fix at. C++ pays the
    // coupon before again, for a swap worth 0.0027.
    let never = SwapRateTrigger::new(&rate_times(), vec![1.0; 2], vec![0.75, 1.5]).unwrap();
    let product =
        CallSpecifiedMultiProduct::without_rebate(boxed(swap(false)), Box::new(never)).unwrap();
    let value = price(boxed(product))[0];
    assert!((value - RECEIVER).abs() < 1e-4, "{value}");
}

#[test]
fn test_composite_stops_finished_products() {
    // C++ pays the rebate at each step after the call (0.132), and starts the TARN's
    // coupons again (0.149).
    let mut builder = MultiProductComposite::builder();
    builder.add(boxed(called_with_rebate()), 1.0).unwrap();
    builder.add(boxed(tarn(0.05)), 1.0).unwrap();
    builder.add(boxed(swap(false)), 1.0).unwrap();
    assert_values(
        &price(boxed(builder.finalize().unwrap())),
        &[CALLED_WITH_REBATE, TARN, RECEIVER],
    );
}

#[test]
fn test_composite_goes_on_after_first_product() {
    // C++ stops everything with the cash, and the swap is worth 0.
    let cash = MarketModelCashRebate::new(
        EvolutionDescription::with_evolution_times(rate_times(), vec![0.25]).unwrap(),
        vec![0.25],
        {
            let mut amount = Matrix::zeros(1, 1);
            amount[(0, 0)] = 0.02;
            amount
        },
    )
    .unwrap();
    let mut builder = MultiProductComposite::builder();
    builder.add(boxed(swap(false)), 1.0).unwrap();
    builder.add(boxed(cash), 1.0).unwrap();
    let values = price(boxed(builder.finalize().unwrap()));
    assert!((values[0] - RECEIVER).abs() < 1e-4, "{values:?}");
    assert!((values[1] - 0.019_189_069_066_511).abs() < TOLERANCE);
}

#[test]
fn test_single_product_composite() {
    let mut builder = MultiProductComposite::builder();
    builder.add(boxed(swap(false)), 2.0).unwrap();
    builder.subtract(boxed(ratchet(true)), 0.5).unwrap();
    let single = builder.finalize_single().unwrap();
    assert_eq!(single.products().size(), 2);
    assert_values(&price(boxed(single)), &[-0.067_463_290_199_476_9]);

    // A bundle inside: C++ makes room for one cash flow a step, and writes six.
    let bundle = || {
        boxed(
            OneStepForwards::new(&rate_times(), accruals(), payment_times(), vec![0.04; N])
                .unwrap(),
        )
    };
    let mut builder = MultiProductComposite::builder();
    builder.add(bundle(), 1.0).unwrap();
    let single = builder.finalize_single().unwrap();
    assert_eq!(single.max_number_of_cash_flows_per_product_per_step(), N);
    let sum: Real = price(bundle()).iter().sum();
    assert_values(&price(boxed(single)), &[sum]);
}

fn bermudan_value() -> Box<dyn MarketModelExerciseValue> {
    let payoff: Arc<dyn Payoff> = Arc::new(PlainVanillaPayoff::new(OptionType::Call, 0.045));
    Box::new(BermudanSwaptionExerciseValue::new(&rate_times(), vec![payoff; N]).unwrap())
}

#[test]
fn test_bermudan_swaption() {
    let swap_basis = SwapBasisSystem::new(&rate_times(), &fixing_times()).unwrap();
    let forward_basis = SwapForwardBasisSystem::new(&rate_times(), &fixing_times()).unwrap();
    // The matrix of the second regression is close to singular: in QuantLib itself, noise
    // of 1e-15 in the values moves the results by up to 1e-5.
    let cases: [(Box<dyn MarketModelBasisSystem>, _, Real, Real, Real); 2] = [
        (
            Box::new(swap_basis),
            vec![3, 3, 3, 3, 3, 2],
            0.013_340_128_749_807_3,
            0.013_366_316_626_346_9,
            1e-10,
        ),
        (
            Box::new(forward_basis),
            vec![10, 10, 10, 10, 6, 3],
            0.013_817_961_124_209_4,
            0.013_948_205_496_555_2,
            2e-5,
        ),
    ];
    assert_values(
        &price(boxed(ExerciseAdapter::new(bermudan_value()))),
        &[0.007_630_319_237_052_57],
    );
    for (mut basis, functions, expected_training, expected, tolerance) in cases {
        assert_eq!(basis.number_of_data(), functions);
        let evolution = evolution();
        let numeraires = money_market_measure(&evolution);
        let mut nothing = MultiStepNothing::new(&evolution, 1, N).unwrap();
        let control = NothingExerciseValue::new(&rate_times()).unwrap();
        let mut evolver = LogNormalFwdRateEvolver::new(
            LogNormalScheme::PredictorCorrector,
            model(&evolution, 0.2),
            &sobol(),
            numeraires.clone(),
            0,
        )
        .unwrap();
        let mut data = collect_node_data(
            &mut evolver,
            &mut nothing,
            basis.as_mut(),
            bermudan_value().as_mut(),
            &mut control.clone(),
            4095,
        )
        .unwrap();
        let (training, coefficients) = generic_longstaff_schwartz_regression(&mut data).unwrap();
        let sizes: Vec<Size> = coefficients.iter().map(Vec::len).collect();
        assert_eq!(sizes, functions);
        assert!(
            (training * 0.95 - expected_training).abs() < tolerance,
            "{training}"
        );
        basis.reset();
        let strategy = LongstaffSchwartzExerciseStrategy::new(
            basis,
            coefficients,
            &evolution,
            numeraires,
            bermudan_value(),
            Box::new(control),
        )
        .unwrap();
        let swaption = CallSpecifiedMultiProduct::new(
            boxed(nothing),
            Box::new(strategy),
            boxed(ExerciseAdapter::new(bermudan_value())),
        )
        .unwrap();
        let value = price(boxed(swaption))[0];
        assert!(
            (value - expected).abs() < tolerance,
            "{value}, expected {expected}"
        );
    }
}

#[test]
fn test_swap_forward_basis_near_the_end() {
    // C++ reads past the end of the rates when there is only one.
    let mut basis = SwapForwardBasisSystem::new(&[0.5, 1.0], &[0.5]).unwrap();
    let mut state = LmmCurveState::new(vec![0.5, 1.0]).unwrap();
    state.set_on_forward_rates(&[0.04]).unwrap();
    let mut values = Vec::new();
    basis.reset();
    basis.next_step(&state);
    basis.values(&state, &mut values);
    assert_eq!(values, [1.0, 0.04, 0.04 * 0.04]);
    assert!(SwapForwardBasisSystem::new(&[0.5, 1.0], &[1.0]).is_err());
}

/// Values in the terminal measure, with one step or one for each rate.
fn terminal_stats(
    scheme: LogNormalScheme,
    model: Arc<dyn MarketModel>,
    product: Box<dyn MarketModelMultiProduct>,
    paths: Size,
) -> SequenceStatisticsInc {
    let numeraires = terminal_measure(product.evolution());
    let evolver = LogNormalFwdRateEvolver::new(scheme, model, &sobol(), numeraires, 0).unwrap();
    simulate(evolver, product, 0.8, paths)
}

#[test]
fn test_balland_schemes_in_one_step() {
    let forwards =
        OneStepForwards::new(&rate_times(), accruals(), payment_times(), forwards()).unwrap();
    for (scheme, expected) in [
        (
            LogNormalScheme::Balland,
            [
                -7.716_059_955_175_34e-6,
                -6.894_313_041_746_75e-6,
                -7.515_526_439_710_62e-6,
                -9.688_607_341_158_51e-6,
                -9.235_227_115_130_4e-6,
                -8.285_753_337_116_28e-6,
            ],
        ),
        (
            LogNormalScheme::IterativeBalland,
            [
                -7.715_477_280_169_64e-6,
                -6.892_654_842_990_35e-6,
                -7.513_147_890_623_64e-6,
                -9.686_808_732_855_31e-6,
                -9.235_227_115_130_25e-6,
                -8.285_753_337_116_28e-6,
            ],
        ),
    ] {
        let model = displaced_model(forwards.evolution(), 0.2, 0.0);
        let stats = terminal_stats(scheme, model, boxed(forwards.clone()), 1023);
        assert_values(&stats.mean().unwrap(), &expected);
    }
}

#[test]
fn test_balland_schemes_reprice_forwards() {
    // Long periods and a high volatility: C++, which averages each rate with today's, is
    // off by up to five standard errors.
    let rate_times: Vec<Time> = (1..=N + 1).map(|i| 2.0 * i as Real).collect();
    let rates: Vec<Rate> = (0..N).map(|i| 0.06 + 0.002 * i as Real).collect();
    let forwards = MultiStepForwards::new(
        &rate_times,
        vec![2.0; N],
        rate_times[1..].to_vec(),
        rates.clone(),
    )
    .unwrap();
    let correlation =
        ExponentialForwardCorrelation::new(rate_times, 0.5, 0.2, 1.0, Vec::new()).unwrap();
    for displacement in [0.0, 0.02] {
        let model = FlatVol::new(
            &[0.4; N],
            &correlation,
            forwards.evolution().clone(),
            N,
            rates.clone(),
            vec![displacement; N],
        )
        .unwrap();
        let model: Arc<dyn MarketModel> = Arc::new(model);
        for scheme in [LogNormalScheme::Balland, LogNormalScheme::IterativeBalland] {
            let stats = terminal_stats(scheme, Arc::clone(&model), boxed(forwards.clone()), 65535);
            let errors = stats.error_estimate().unwrap();
            for (mean, error) in stats.mean().unwrap().iter().zip(errors) {
                assert!(
                    mean.abs() < error,
                    "{scheme:?}, displacement {displacement}: {mean} +/- {error}"
                );
            }
        }
    }
}

#[test]
fn test_iterative_balland_needs_terminal_measure() {
    let evolution = evolution();
    let result = LogNormalFwdRateEvolver::new(
        LogNormalScheme::IterativeBalland,
        model(&evolution, 0.2),
        &sobol(),
        money_market_measure(&evolution),
        0,
    );
    assert!(result.is_err());
}

#[test]
fn test_pathwise_called_swap() {
    let swap = || -> Box<dyn MarketModelPathwiseMultiProduct> {
        Box::new(MarketModelPathwiseSwap::new(&rate_times(), vec![0.5], vec![0.045], -1.0).unwrap())
    };
    let called = CallSpecifiedPathwiseMultiProduct::without_rebate(swap(), trigger()).unwrap();
    let with_rebate = CallSpecifiedPathwiseMultiProduct::new(
        swap(),
        trigger(),
        Box::new(MarketModelPathwiseCashRebate::new(rebate())),
    )
    .unwrap();
    let cases: [(Box<dyn MarketModelPathwiseMultiProduct>, [Real; N + 1]); 3] = [
        (
            swap(),
            [
                0.000_414_069_070_980_04,
                -0.465_223_526_406_314,
                -0.454_099_639_819_976,
                -0.443_386_948_549_141,
                -0.433_144_807_132_221,
                -0.423_251_630_574_119,
                -0.413_885_828_289_656,
            ],
        ),
        (
            Box::new(called),
            [
                0.012_208_688_000_128_3,
                -0.269_642_801_122_253,
                -0.185_962_603_576_414,
                -0.140_202_779_298_058,
                -0.112_591_458_609_85,
                -0.090_516_722_212_208,
                -0.074_002_679_009_144,
            ],
        ),
        (
            Box::new(with_rebate),
            [
                0.026_275_189_683_352_9,
                -0.274_368_961_089_903,
                -0.189_273_621_073_154,
                -0.142_462_027_645_988,
                -0.114_065_553_143_164,
                -0.091_216_872_418_274,
                -0.074_002_679_009_144,
            ],
        ),
    ];
    for (product, expected) in cases {
        let evolution = evolution();
        let model = model(&evolution, 0.2);
        let evolver = LogNormalFwdRateEvolver::new(
            LogNormalScheme::Euler,
            Arc::clone(&model),
            &sobol(),
            money_market_measure(&evolution),
            0,
        )
        .unwrap();
        let mut stats = SequenceStatisticsInc::new(N + 1);
        PathwiseAccountingEngine::new(evolver, product, model, 0.95)
            .unwrap()
            .multiple_path_values(&mut stats, 1023)
            .unwrap();
        assert_values(&stats.mean().unwrap(), &expected);
    }
}

#[test]
fn test_rate_vol_differences() {
    // sqrt(0.25^2 - 0.2^2)
    let expected = 0.15;
    let quarterly: Vec<Time> = (1..=2 * N).map(|i| 0.25 * i as Real).collect();
    for times in [fixing_times(), quarterly, vec![1.5, 3.0]] {
        let evolution =
            EvolutionDescription::with_evolution_times(rate_times(), times.clone()).unwrap();
        let (high, low) = (model(&evolution, 0.25), model(&evolution, 0.2));
        // C++ finds 0.212 with two steps a period, and refuses rate 5 with two steps.
        let last = rate_inst_vol_differences(high.as_ref(), low.as_ref(), N - 1).unwrap();
        assert_eq!(last.len(), times.len());
        assert!(
            last.iter().all(|v| (v - expected).abs() < 1e-12),
            "{last:?}"
        );
        // with steps longer than the periods, rates fix within a step
        if times.len() >= N {
            let all = rate_vol_differences(high.as_ref(), low.as_ref()).unwrap();
            assert!(all.iter().all(|v| (v - expected).abs() < 1e-12), "{all:?}");
        }
        assert!(rate_inst_vol_differences(high.as_ref(), low.as_ref(), N).is_err());
    }
    let evolution = evolution();
    let (high, low) = (model(&evolution, 0.25), model(&evolution, 0.2));
    let second = rate_inst_vol_differences(high.as_ref(), low.as_ref(), 1).unwrap();
    for (step, vol) in second.iter().enumerate() {
        let expected = if step < 2 { 0.15 } else { 0.0 };
        assert!((vol - expected).abs() < 1e-12, "{second:?}");
    }
    assert!(rate_vol_differences(low.as_ref(), high.as_ref()).unwrap()[0].is_nan());
    let displaced = displaced_model(&evolution, 0.2, 0.0);
    assert!(rate_vol_differences(high.as_ref(), displaced.as_ref()).is_ok());
}

#[test]
fn test_coterminal_swap_pseudo_roots() {
    let correlation =
        ExponentialForwardCorrelation::new(rate_times(), 0.5, 0.2, 1.0, Vec::new()).unwrap();
    let variances: Vec<Arc<dyn PiecewiseConstantVariance>> = (0..N)
        .map(|i| -> Arc<dyn PiecewiseConstantVariance> {
            Arc::new(
                PiecewiseConstantAbcdVariance::new(0.02, 0.3, 0.5, 0.12, i, rate_times()).unwrap(),
            )
        })
        .collect();
    let roots = coterminal_swap_pseudo_roots(&correlation, &variances).unwrap();
    assert_eq!(roots.len(), N);
    for (step, root) in roots.iter().enumerate() {
        for i in step..N {
            for j in step..N {
                let covariance: Real = (0..N).map(|k| root[(i, k)] * root[(j, k)]).sum();
                let expected = correlation.correlation(step)[(i, j)]
                    * (variances[i].variance(step).unwrap() * variances[j].variance(step).unwrap())
                        .sqrt();
                assert!(
                    (covariance - expected).abs() < 1e-14,
                    "step {step}, rates {i} and {j}: {covariance}, expected {expected}"
                );
            }
        }
    }
    assert!(coterminal_swap_pseudo_roots(&correlation, &variances[1..]).is_err());
}

#[test]
fn test_wrong_sizes_are_errors() {
    assert!(MarketModelPathwiseSwap::new(&rate_times(), vec![0.5; 2], vec![0.045], 1.0).is_err());
    assert!(MarketModelCashRebate::new(evolution(), vec![0.5], Matrix::zeros(1, 1)).is_err());
    assert!(BermudanSwaptionExerciseValue::new(&rate_times(), Vec::new()).is_err());
    let short = TarnTerms {
        strikes: vec![0.12; N - 1],
        ..tarn_terms(0.05)
    };
    assert!(MultiStepTarn::new(&rate_times(), short).is_err());
}
