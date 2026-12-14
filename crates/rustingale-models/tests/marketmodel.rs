//! Port of `reference/QuantLib/test-suite/marketmodel.cpp` (subset; see `TEST_PARITY.md`).

mod common;

use std::sync::Arc;

use rustingale_core::CashOrNothingPayoff;
use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, QL_MAX_REAL, QL_MIN_REAL, Rate, Real, Size, Spread,
    StrikedTypePayoff, Time, Volatility,
};
use rustingale_core::{Quote, SimpleQuote};
use rustingale_math::Matrix;
use rustingale_math::integrals::{Integrator, SegmentIntegral};
use rustingale_math::interpolations::{AbcdCalibration, AbcdFunction};
use rustingale_math::optimization::{EndCriteria, Simplex};
use rustingale_math::randomnumbers::DirectionIntegers;
use rustingale_math::statistics::SequenceStatisticsInc;
use rustingale_math::statistics::Statistics;
use rustingale_methods::montecarlo::{
    generic_early_exercise_optimization, generic_longstaff_schwartz_regression,
};
use rustingale_models::equity::{
    AnalyticHestonPricer, ComplexLogFormula, FourierIntegration, HestonModel, HestonOptionPricer,
};
use rustingale_models::marketmodels::forward_forward_mappings::restrict_curve_state;
use rustingale_models::marketmodels::swap_forward_mappings::coterminal_swap_zed_matrix;
use rustingale_models::marketmodels::swap_forward_mappings::swaption_implied_volatility;
use rustingale_models::marketmodels::utilities::is_in_subset;
use rustingale_models::marketmodels::{
    AbcdVol, AccountingEngine, EvolutionDescription, FlatVol, LmmDriftCalculator,
    LogNormalFwdRateEvolver, LogNormalScheme, MarketModel, MarketModelEvolver,
    MarketModelMultiProduct, MtBrownianGeneratorFactory, MultiProductComposite, NormalFwdRatePc,
    OneStepForwards, OneStepOptionlets, PiecewiseConstantCorrelation,
    TimeHomogeneousForwardCorrelation, check_compatibility, exponential_correlations,
    is_in_money_market_measure, is_in_money_market_plus_measure, is_in_terminal_measure,
    money_market_measure, money_market_plus_measure, terminal_measure,
};
use rustingale_models::marketmodels::{
    BrownianGeneratorFactory, CurveState, InverseFloaterTerms, LmmCurveState,
    MarketModelPathwiseInverseFloater, MultiProductCompositeBuilder, MultiProductPathwiseWrapper,
    MultiStepCoterminalSwaptions, MultiStepForwards, MultiStepInverseFloater, MultiStepOptionlets,
    MultiStepSwapStrip, SobolBrownianGeneratorFactory, SobolBrownianOrdering,
};
use rustingale_models::marketmodels::{
    CallSpecifiedMultiProduct, ExerciseAdapter, ExerciseStrategy,
    LongstaffSchwartzExerciseStrategy, MultiStepNothing, MultiStepSwap, NothingExerciseValue,
    ParametricExerciseAdapter, SwapBasisSystem, SwapRateTrigger, TriggeredSwapExercise,
    UpperBoundEngine, collect_node_data,
};
use rustingale_models::marketmodels::{
    CapPseudoDerivative, MarketModelCashFlow, MarketModelPathwiseCoterminalSwaptionsDeflated,
    MarketModelPathwiseCoterminalSwaptionsNumericalDeflated, MarketModelPathwiseMultiDeflatedCap,
    OrthogonalizedBumpFinder, PathwiseCashFlow, PathwiseVegasAccountingEngine,
    PathwiseVegasOuterAccountingEngine, PseudoRootFacade, RatePseudoRootJacobian,
    RatePseudoRootJacobianAllElements, RatePseudoRootJacobianNumerical, SwaptionPseudoDerivative,
    VegaBumpCollection, VegaCap, VegaSwaption,
};
use rustingale_models::marketmodels::{
    ConstrainedEvolver, LogNormalFwdRateEulerConstrained, MarketModelPathwiseMultiCaplet,
    MarketModelPathwiseMultiDeflatedCaplet, MarketModelPathwiseMultiProduct,
    PathwiseAccountingEngine, ProxyGreekEngine, SquareRootAndersen, SvddFwdRatePc,
};
use rustingale_models::marketmodels::{
    FwdPeriodAdapter, FwdToCotSwapAdapter, MultiStepPeriodCapletSwaptions,
};
use rustingale_models::processes::HestonProcess;
use rustingale_termstructures::black_formula::{bachelier_black_formula, black_formula};
use rustingale_termstructures::black_formula::{
    black_formula_cash_itm_probability, black_formula_vol_derivative,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::DayCounter;
use rustingale_time::daycounters::Actual365Fixed;
use std::sync::RwLock;

const MKT_VOLS: [Volatility; 19] = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649, 0.24066384,
    0.24023111, 0.23900189, 0.23726699, 0.23522952, 0.23303022, 0.23076564, 0.22850101, 0.22627951,
    0.22412881, 0.22206569, 0.22009939,
];
const LONG_TERM_CORRELATION: Real = 0.5;
const BETA: Real = 0.2;
const MEASURE_OFFSET: Size = 5;
const SEED: u64 = 42;
const PATHS: Size = 32767;

/// Global data built by `setup()` in the C++ test.
struct Setup {
    rate_times: Vec<Time>,
    payment_times: Vec<Time>,
    accruals: Vec<Real>,
    todays_forwards: Vec<Rate>,
    displacement: Spread,
    todays_discounts: Vec<Real>,
    volatilities: Vec<Volatility>,
    black_vols: Vec<Volatility>,
    normal_vols: Vec<Volatility>,
}

impl Setup {
    fn new() -> Self {
        let dates = common::semiannual_dates(5);
        let rate_times = common::simple_times(&dates[1..]);
        let payment_times = rate_times[1..].to_vec();
        let accruals: Vec<Real> = rate_times.windows(2).map(|w| w[1] - w[0]).collect();
        let n = payment_times.len();
        let displacement = 0.0;
        let todays_forwards: Vec<Rate> = (0..n).map(|i| 0.03 + 0.0010 * i as Real).collect();
        let mut todays_discounts = vec![0.95; rate_times.len()];
        for i in 1..rate_times.len() {
            todays_discounts[i] =
                todays_discounts[i - 1] / (1.0 + todays_forwards[i - 1] * accruals[i - 1]);
        }
        let volatilities = (0..n)
            .map(|i| todays_forwards[i] * MKT_VOLS[i] / (todays_forwards[i] + displacement))
            .collect();
        Self {
            black_vols: MKT_VOLS[..n].to_vec(),
            normal_vols: (0..n).map(|i| MKT_VOLS[i] * todays_forwards[i]).collect(),
            volatilities,
            rate_times,
            payment_times,
            accruals,
            todays_forwards,
            displacement,
            todays_discounts,
        }
    }

    fn n(&self) -> Size {
        self.todays_forwards.len()
    }
}

#[derive(Debug, Clone, Copy)]
enum MarketModelType {
    ExponentialCorrelationFlatVolatility,
    ExponentialCorrelationAbcdVolatility,
}

const MARKET_MODEL_TYPES: [MarketModelType; 2] = [
    MarketModelType::ExponentialCorrelationFlatVolatility,
    MarketModelType::ExponentialCorrelationAbcdVolatility,
];

fn make_market_model(
    s: &Setup,
    log_normal: bool,
    evolution: &EvolutionDescription,
    factors: Size,
    kind: MarketModelType,
) -> Arc<dyn MarketModel> {
    make_bumped_market_model(s, log_normal, evolution, factors, kind, 0.0, 0.0)
}

/// C++ `makeMarketModel` with its optional forward and volatility bumps.
fn make_bumped_market_model(
    s: &Setup,
    log_normal: bool,
    evolution: &EvolutionDescription,
    factors: Size,
    kind: MarketModelType,
    forward_bump: Spread,
    vol_bump: Volatility,
) -> Arc<dyn MarketModel> {
    let base_vols = if log_normal {
        &s.volatilities
    } else {
        &s.normal_vols
    };
    let vols: Vec<Volatility> = base_vols.iter().map(|v| v + vol_bump).collect();
    let forwards: Vec<Rate> = s.todays_forwards.iter().map(|f| f + forward_bump).collect();
    let vols = &vols;
    let correlations = exponential_correlations(
        evolution.rate_times(),
        LONG_TERM_CORRELATION,
        BETA,
        1.0,
        0.0,
    )
    .unwrap();
    let corr =
        TimeHomogeneousForwardCorrelation::new(&correlations, evolution.rate_times().to_vec())
            .unwrap();
    let displacements = vec![s.displacement; s.n()];
    match kind {
        MarketModelType::ExponentialCorrelationFlatVolatility => Arc::new(
            FlatVol::new(
                vols,
                &corr,
                evolution.clone(),
                factors,
                forwards.clone(),
                displacements,
            )
            .unwrap(),
        ),
        MarketModelType::ExponentialCorrelationAbcdVolatility => Arc::new(
            AbcdVol::new(
                0.0,
                0.0,
                1.0,
                1.0,
                vols,
                &corr,
                evolution.clone(),
                factors,
                forwards,
                displacements,
            )
            .unwrap(),
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum MeasureType {
    Terminal,
    MoneyMarket,
    MoneyMarketPlus,
}

fn make_measure(product: &dyn MarketModelMultiProduct, measure: MeasureType) -> Vec<Size> {
    let evolution = product.evolution();
    let result = match measure {
        MeasureType::Terminal => {
            let r = terminal_measure(evolution);
            assert!(is_in_terminal_measure(evolution, &r));
            r
        }
        MeasureType::MoneyMarket => {
            let r = money_market_measure(evolution);
            assert!(is_in_money_market_measure(evolution, &r));
            r
        }
        MeasureType::MoneyMarketPlus => {
            let r = money_market_plus_measure(evolution, MEASURE_OFFSET).unwrap();
            assert!(is_in_money_market_plus_measure(evolution, &r, MEASURE_OFFSET).unwrap());
            r
        }
    };
    check_compatibility(evolution, &result).unwrap();
    result
}

#[derive(Debug, Clone, Copy)]
enum EvolverType {
    Ipc,
    Balland,
    Pc,
    NormalPc,
}

fn make_evolver(
    model: &Arc<dyn MarketModel>,
    numeraires: &[Size],
    factory: &dyn BrownianGeneratorFactory,
    kind: EvolverType,
) -> Box<dyn MarketModelEvolver> {
    make_evolver_at(model, numeraires, factory, kind, 0)
}

fn make_evolver_at(
    model: &Arc<dyn MarketModel>,
    numeraires: &[Size],
    factory: &dyn BrownianGeneratorFactory,
    kind: EvolverType,
    initial_step: Size,
) -> Box<dyn MarketModelEvolver> {
    let scheme = match kind {
        EvolverType::Ipc => LogNormalScheme::IterativePredictorCorrector,
        EvolverType::Balland => LogNormalScheme::Balland,
        EvolverType::Pc => LogNormalScheme::PredictorCorrector,
        EvolverType::NormalPc => {
            return Box::new(
                NormalFwdRatePc::new(
                    Arc::clone(model),
                    factory,
                    numeraires.to_vec(),
                    initial_step,
                )
                .unwrap(),
            );
        }
    };
    Box::new(
        LogNormalFwdRateEvolver::new(
            scheme,
            Arc::clone(model),
            factory,
            numeraires.to_vec(),
            initial_step,
        )
        .unwrap(),
    )
}

fn simulate(
    s: &Setup,
    evolver: Box<dyn MarketModelEvolver>,
    product: &dyn MarketModelMultiProduct,
) -> SequenceStatisticsInc {
    let initial_numeraire_value = s.todays_discounts[evolver.numeraires()[0]];
    let mut engine =
        AccountingEngine::new(evolver, product.boxed_clone(), initial_numeraire_value).unwrap();
    let mut stats = SequenceStatisticsInc::new(product.number_of_products());
    engine.multiple_path_values(&mut stats, PATHS).unwrap();
    stats
}

/// Mirrors the C++ `checkForwardsAndOptionlets` / `checkNormalForwardsAndOptionlets`,
/// including their `else if` min/max bookkeeping.
fn check_forwards_and_optionlets(
    s: &Setup,
    stats: &SequenceStatisticsInc,
    forward_strikes: &[Rate],
    expected_caplet: impl Fn(Size) -> Real,
    config: &str,
) {
    let results = stats.mean().unwrap();
    let errors = stats.error_estimate().unwrap();
    let n = s.n();
    let mut min_error = QL_MAX_REAL;
    let mut max_error = QL_MIN_REAL;
    let mut track = |sd: Real| {
        if sd > max_error {
            max_error = sd;
        } else if sd < min_error {
            min_error = sd;
        }
    };
    let mut report = Vec::new();
    for i in 0..n {
        let expected_forward =
            (s.todays_forwards[i] - forward_strikes[i]) * s.accruals[i] * s.todays_discounts[i + 1];
        let forward_sd = (results[i] - expected_forward) / errors[i];
        track(forward_sd);
        let caplet = expected_caplet(i);
        let caplet_sd = (results[i + n] - caplet) / errors[i + n];
        track(caplet_sd);
        report.push(format!(
            "{i}: fwd {} vs {expected_forward} ({forward_sd:.2} sd); caplet {} vs {caplet} ({caplet_sd:.2} sd)",
            results[i],
            results[i + n]
        ));
    }
    let threshold = 2.50;
    assert!(
        !(min_error > 0.0 || max_error < 0.0 || min_error < -threshold || max_error > threshold),
        "{config}: min {min_error}, max {max_error}\n{}",
        report.join("\n")
    );
}

fn one_step_product(s: &Setup) -> (MultiProductComposite, Vec<Rate>) {
    let n = s.n();
    let forward_strikes: Vec<Rate> = s.todays_forwards.iter().map(|f| f + 0.01).collect();
    let optionlet_payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn Payoff>)
        .collect();
    let forwards = OneStepForwards::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        forward_strikes.clone(),
    )
    .unwrap();
    let optionlets = OneStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        optionlet_payoffs,
    )
    .unwrap();
    let mut builder = MultiProductComposite::builder();
    builder.add(Box::new(forwards), 1.0).unwrap();
    builder.add(Box::new(optionlets), 1.0).unwrap();
    let product = builder.finalize().unwrap();
    assert_eq!(product.number_of_products(), 2 * n);
    (product, forward_strikes)
}

#[test]
fn one_step_forwards_and_optionlets() {
    let s = Setup::new();
    let (product, forward_strikes) = one_step_product(&s);
    let evolution = product.evolution().clone();
    for kind in MARKET_MODEL_TYPES {
        let factors = s.n();
        for measure in [MeasureType::MoneyMarket, MeasureType::Terminal] {
            let numeraires = make_measure(&product, measure);
            let model = make_market_model(&s, true, &evolution, factors, kind);
            let evolvers = [EvolverType::Pc, EvolverType::Balland, EvolverType::Ipc];
            let stop = usize::from(!is_in_terminal_measure(&evolution, &numeraires));
            for &evolver_type in &evolvers[..evolvers.len() - stop] {
                let factory = MtBrownianGeneratorFactory::new(SEED);
                let evolver = make_evolver(&model, &numeraires, &factory, evolver_type);
                let stats = simulate(&s, evolver, &product);
                let config = format!("{kind:?}, {factors} factors, {measure:?}, {evolver_type:?}");
                check_forwards_and_optionlets(
                    &s,
                    &stats,
                    &forward_strikes,
                    |i| {
                        black_formula(
                            OptionType::Call,
                            s.todays_forwards[i] + s.displacement,
                            s.todays_forwards[i] + s.displacement,
                            s.volatilities[i] * s.rate_times[i].sqrt(),
                            s.todays_discounts[i + 1] * s.accruals[i],
                            0.0,
                        )
                        .unwrap()
                    },
                    &config,
                );
            }
        }
    }
}

#[test]
fn one_step_normal_forwards_and_optionlets() {
    let s = Setup::new();
    let (product, forward_strikes) = one_step_product(&s);
    let evolution = product.evolution().clone();
    for kind in MARKET_MODEL_TYPES {
        let factors = s.n();
        for measure in [MeasureType::MoneyMarket, MeasureType::Terminal] {
            let numeraires = make_measure(&product, measure);
            let model = make_market_model(&s, false, &evolution, factors, kind);
            let evolvers = [EvolverType::NormalPc];
            let stop = usize::from(!is_in_terminal_measure(&evolution, &numeraires));
            for &evolver_type in &evolvers[..evolvers.len() - stop] {
                let factory = MtBrownianGeneratorFactory::new(SEED);
                let evolver = make_evolver(&model, &numeraires, &factory, evolver_type);
                let stats = simulate(&s, evolver, &product);
                let config = format!("{kind:?}, {factors} factors, {measure:?}, {evolver_type:?}");
                check_forwards_and_optionlets(
                    &s,
                    &stats,
                    &forward_strikes,
                    |i| {
                        bachelier_black_formula(
                            OptionType::Call,
                            s.todays_forwards[i] + s.displacement,
                            s.todays_forwards[i] + s.displacement,
                            s.normal_vols[i] * s.rate_times[i].sqrt(),
                            s.todays_discounts[i + 1] * s.accruals[i],
                        )
                        .unwrap()
                    },
                    &config,
                );
            }
        }
    }
}

#[test]
fn abcd_volatility_integration() {
    const N: Size = 10;
    let (a, b, c, d) = (-0.0597, 0.1677, 0.5403, 0.1710);
    let precision = 1e-4;
    let inst_vol = AbcdFunction::new(a, b, c, d).unwrap();
    let integrator = SegmentIntegral::new(20000).unwrap();
    for i in 0..N {
        let t1 = 0.5 * (1 + i) as Real;
        for k in 0..N - i {
            let t2 = 0.5 * (1 + k) as Real;
            for j in 0..N {
                let x_min = 0.5 * j as Real;
                for l in 0..N - j {
                    let x_max = x_min + 0.5 * l as Real;
                    let abcd2 = |t: Real| inst_vol.covariance_inst(t, t1, t2);
                    let numerical = integrator.integrate(&abcd2, x_min, x_max).unwrap();
                    let analytical = inst_vol.covariance(x_min, x_max, t1, t2).unwrap();
                    assert!(
                        (analytical - numerical).abs() <= precision,
                        "T1={t1}, T2={t2}, [{x_min},{x_max}]: analytical {analytical}, numerical {numerical}"
                    );
                    if k == i {
                        let variance = inst_vol.variance(x_min, x_max, t1).unwrap();
                        assert!(
                            (analytical - variance).abs() <= 1e-14,
                            "variance {variance} vs covariance {analytical}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn abcd_volatility_fit() {
    let s = Setup::new();
    let n = s.rate_times.len() - 1;
    let times = s.rate_times[..n].to_vec();
    let mut inst_vol = AbcdCalibration::new(
        times.clone(),
        s.black_vols.clone(),
        -0.06,
        0.17,
        0.54,
        0.17,
        false,
        false,
        false,
        false,
        false,
        None,
        None,
    )
    .unwrap();
    let (a0, b0, c0, d0) = (inst_vol.a(), inst_vol.b(), inst_vol.c(), inst_vol.d());
    let error0 = inst_vol.error().unwrap();
    inst_vol.compute().unwrap();
    let error1 = inst_vol.error().unwrap();
    assert!(
        error1 < error0,
        "a {a0}->{}, b {b0}->{}, c {c0}->{}, d {d0}->{}, error {error0}->{error1}",
        inst_vol.a(),
        inst_vol.b(),
        inst_vol.c(),
        inst_vol.d()
    );
    let k = inst_vol.k(&times, &s.black_vols).unwrap();
    for (i, ki) in k.iter().enumerate() {
        assert!(
            (ki - 1.0).abs() <= 3.0e-4,
            "fixing {}: k = {ki} (end criteria {:?})",
            s.rate_times[i],
            inst_vol.end_criteria()
        );
    }
}

#[test]
fn drift_calculator() {
    // full-factor drift equivalence between computePlain() and computeReduced()
    let s = Setup::new();
    let tolerance = 1.0e-16;
    let factors = s.n();
    let evolution_times = s.rate_times[..s.rate_times.len() - 1].to_vec();
    let evolution =
        EvolutionDescription::with_evolution_times(s.rate_times.clone(), evolution_times).unwrap();
    let numeraires = money_market_plus_measure(&evolution, MEASURE_OFFSET).unwrap();
    let alive = evolution.first_alive_rate();
    let steps = evolution.number_of_steps();
    let mut drifts = vec![0.0; steps];
    let mut drifts_reduced = vec![0.0; steps];
    for kind in MARKET_MODEL_TYPES {
        let model = make_market_model(&s, true, &evolution, factors, kind);
        let displacements = model.displacements().to_vec();
        for j in 0..steps {
            let a = model.pseudo_root(j);
            for &numeraire in &numeraires[alive[j]..] {
                let mut calc = LmmDriftCalculator::new(
                    a,
                    &displacements,
                    evolution.rate_taus(),
                    numeraire,
                    alive[j],
                )
                .unwrap();
                calc.compute_plain(&s.todays_forwards, &mut drifts);
                calc.compute_reduced(&s.todays_forwards, &mut drifts_reduced);
                for (i, (d, r)) in drifts.iter().zip(&drifts_reduced).enumerate() {
                    assert!(
                        (r - d).abs() <= tolerance,
                        "{kind:?}, step {j}, numeraire {numeraire}, drift {i}: {d} vs reduced {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn is_in_subset_function() {
    let dim: u32 = 100;
    let set: Vec<Time> = (0..dim).map(Real::from).collect();
    let subset: Vec<Time> = (0..dim).map(|i| Real::from(dim + i)).collect();
    let result = is_in_subset(&set, &subset).unwrap();
    assert!(result.iter().all(|&b| !b));
    // and a non-trivial case
    let result = is_in_subset(&[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0]).unwrap();
    assert_eq!(result, vec![false, true, false, true]);
}

#[test]
fn abcd_degenerate_cases() {
    let f1 = AbcdFunction::new(0.0, 0.0, 1.0e-15, 1.0).unwrap();
    let f2 = AbcdFunction::new(1.0, 0.0, 1.0e-50, 0.0).unwrap();
    let cov1 = f1.covariance(0.0, 1.0, 1.0, 1.0).unwrap();
    assert!(
        cov1.is_finite() && (cov1 - 1.0).abs() <= 1e-14,
        "cov1 = {cov1}"
    );
    let cov2 = f2.covariance(0.0, 1.0, 1.0, 1.0).unwrap();
    assert!(
        cov2.is_finite() && (cov2 - 1.0).abs() <= 1e-14,
        "cov2 = {cov2}"
    );
}

#[test]
fn covariance() {
    const N: Size = 10;
    let rate_times: Vec<Time> = (1..=N).map(|i| i as Time).collect();
    let evol_times: Vec<Vec<Time>> = vec![
        vec![(N - 1) as Time],
        (1..N).map(|i| i as Time).collect(),
        (1..=2 * N - 2).map(|i| 0.5 * i as Time).collect(),
        vec![0.3, 1.3, 2.0, 4.5, 8.2],
    ];
    let ks = vec![1.0; N - 1];
    let displ = vec![0.0; N - 1];
    let rates = vec![0.0; N - 1];
    let vols = vec![1.0; N - 1];
    let c = exponential_correlations(&rate_times, 0.5, 0.2, 1.0, 0.0).unwrap();
    let corr = TimeHomogeneousForwardCorrelation::new(&c, rate_times.clone()).unwrap();
    let _: &dyn PiecewiseConstantCorrelation = &corr;

    for model_name in ["FlatVol", "AbcdVol"] {
        for times in &evol_times {
            let evolution =
                EvolutionDescription::with_evolution_times(rate_times.clone(), times.clone())
                    .unwrap();
            let model: Box<dyn MarketModel> = if model_name == "FlatVol" {
                Box::new(
                    FlatVol::new(&vols, &corr, evolution, N - 1, rates.clone(), displ.clone())
                        .unwrap(),
                )
            } else {
                Box::new(
                    AbcdVol::new(
                        1.0,
                        0.0,
                        1.0e-50,
                        0.0,
                        &ks,
                        &corr,
                        evolution,
                        N - 1,
                        rates.clone(),
                        displ.clone(),
                    )
                    .unwrap(),
                )
            };
            for (i, &t) in times.iter().enumerate() {
                let cov = model.covariance(i);
                let dt = t - if i > 0 { times[i - 1] } else { 0.0 };
                for x in 0..N - 1 {
                    for y in 0..N - 1 {
                        if rate_times[x].min(rate_times[y]) >= t {
                            assert!(
                                (cov[(x, y)] - c[(x, y)] * dt).abs() <= 1.0e-14,
                                "{model_name}, evolution {times:?}, step {i}: ({x},{y}) is {} expected {}",
                                cov[(x, y)],
                                c[(x, y)] * dt
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn measures_on_multi_step_evolution() {
    let s = Setup::new();
    let payoff = Arc::new(PlainVanillaPayoff::new(OptionType::Call, 0.03));
    let product = rustingale_models::marketmodels::MultiStepSwaption::new(
        &s.rate_times,
        1,
        s.n() - 1,
        payoff,
    )
    .unwrap();
    let n = s.n();
    assert_eq!(make_measure(&product, MeasureType::Terminal), vec![n; n]);
    assert_eq!(
        make_measure(&product, MeasureType::MoneyMarket),
        (0..n).collect::<Vec<_>>()
    );
    assert_eq!(
        make_measure(&product, MeasureType::MoneyMarketPlus),
        (0..n)
            .map(|i| (i + MEASURE_OFFSET).min(n))
            .collect::<Vec<_>>()
    );
    assert_eq!(product.suggested_numeraires(), (1..=n).collect::<Vec<_>>());
}

#[test]
fn market_model_types_are_thread_safe() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<FlatVol>();
    assert_send_sync::<AbcdVol>();
    assert_send_sync::<Arc<dyn MarketModel>>();
    assert_send_sync::<TimeHomogeneousForwardCorrelation>();
    assert_send_sync::<EvolutionDescription>();
    assert_send_sync::<MultiProductComposite>();
    assert_send_sync::<Box<dyn MarketModelMultiProduct>>();
    assert_send_sync::<MultiStepSwapStrip>();
    assert_send_sync::<MultiProductPathwiseWrapper>();
    assert_send_sync::<MarketModelPathwiseMultiDeflatedCap>();
    assert_send_sync::<MarketModelPathwiseCoterminalSwaptionsNumericalDeflated>();
    assert_send_sync::<SquareRootAndersen>();
    assert_send_sync::<SwaptionPseudoDerivative>();
    assert_send_sync::<CapPseudoDerivative>();
    assert_send_sync::<RatePseudoRootJacobian>();
    assert_send_sync::<OrthogonalizedBumpFinder>();
    // Evolvers and the engine own mutable RNG state: movable to a worker thread, not shared.
    assert_send::<LogNormalFwdRateEvolver>();
    assert_send::<NormalFwdRatePc>();
    assert_send::<Box<dyn MarketModelEvolver>>();
    assert_send::<AccountingEngine>();
    assert_send::<SvddFwdRatePc>();
    assert_send::<LogNormalFwdRateEulerConstrained>();
    assert_send::<ProxyGreekEngine>();
    assert_send::<PathwiseAccountingEngine>();
    assert_send::<PathwiseVegasAccountingEngine>();
    assert_send::<PathwiseVegasOuterAccountingEngine>();
}

/// Expected values of one sub-product of a composite (C++ `SubProductExpectedValues`).
struct SubProductExpectedValues {
    description: &'static str,
    values: Vec<Real>,
    test_bias: bool,
    error_threshold: Real,
}

/// Mirrors the C++ `checkMultiProductCompositeResults`.
fn check_multi_product_composite_results(
    stats: &SequenceStatisticsInc,
    expected: &[SubProductExpectedValues],
    config: &str,
) {
    let results = stats.mean().unwrap();
    let errors = stats.error_estimate().unwrap();
    assert_eq!(
        expected.iter().map(|e| e.values.len()).sum::<Size>(),
        results.len(),
        "mismatch between the size of the result and the number of results"
    );
    let mut index = 0;
    for sub in expected {
        let mut min_error = QL_MAX_REAL;
        let mut max_error = QL_MIN_REAL;
        let mut report = Vec::with_capacity(sub.values.len());
        for (j, &value) in sub.values.iter().enumerate() {
            let sd = (results[index] - value) / errors[index];
            max_error = max_error.max(sd);
            min_error = min_error.min(sd);
            report.push(format!(
                "{}: {} {} vs {value} (err {}; {sd:.2} sd)",
                j + 1,
                sub.description,
                results[index],
                errors[index]
            ));
            index += 1;
        }
        let is_biased = min_error > 0.0 || max_error < 0.0;
        assert!(
            !(sub.test_bias && is_biased) && (-min_error).max(max_error) <= sub.error_threshold,
            "{config}: {} failed\n{}",
            sub.description,
            report.join("\n")
        );
    }
}

fn sobol_factory() -> SobolBrownianGeneratorFactory {
    sobol_factory_seeded(SEED)
}

fn sobol_factory_seeded(seed: u64) -> SobolBrownianGeneratorFactory {
    SobolBrownianGeneratorFactory::new(
        SobolBrownianOrdering::Diagonal,
        seed,
        DirectionIntegers::Jaeckel,
    )
}

fn todays_curve_state(s: &Setup) -> LmmCurveState {
    let mut cs = LmmCurveState::new(s.rate_times.clone()).unwrap();
    cs.set_on_forward_rates(&s.todays_forwards).unwrap();
    cs
}

const MULTI_STEP_FIXED_RATE: Rate = 0.04;

fn expected(
    description: &'static str,
    values: Vec<Real>,
    threshold: Real,
) -> SubProductExpectedValues {
    SubProductExpectedValues {
        description,
        values,
        test_bias: false,
        error_threshold: threshold,
    }
}

/// C++ `addForwards`.
fn add_forwards(
    s: &Setup,
    builder: &mut MultiProductCompositeBuilder,
    expected_values: &mut Vec<SubProductExpectedValues>,
) {
    let strikes: Vec<Rate> = s.todays_forwards.iter().map(|f| f + 0.01).collect();
    let values = (0..s.n())
        .map(|i| (s.todays_forwards[i] - strikes[i]) * s.accruals[i] * s.todays_discounts[i + 1])
        .collect();
    let forwards = MultiStepForwards::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        strikes,
    )
    .unwrap();
    builder.add(Box::new(forwards), 1.0).unwrap();
    expected_values.push(expected("Forward", values, 2.50));
}

/// C++ `addOptionLets`.
fn add_optionlets(
    s: &Setup,
    builder: &mut MultiProductCompositeBuilder,
    expected_values: &mut Vec<SubProductExpectedValues>,
) {
    let payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn Payoff>)
        .collect();
    let values = (0..s.n())
        .map(|i| {
            let f = s.todays_forwards[i] + s.displacement;
            black_formula(
                OptionType::Call,
                f,
                f,
                s.volatilities[i] * s.rate_times[i].sqrt(),
                s.todays_discounts[i + 1] * s.accruals[i],
                0.0,
            )
            .unwrap()
        })
        .collect();
    let optionlets = MultiStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        payoffs,
    )
    .unwrap();
    builder.add(Box::new(optionlets), 1.0).unwrap();
    expected_values.push(expected("Caplet", values, 2.50));
}

/// C++ `addCoinitialSwaps`.
fn add_coinitial_swaps(
    s: &Setup,
    builder: &mut MultiProductCompositeBuilder,
    expected_values: &mut Vec<SubProductExpectedValues>,
) {
    let values = (0..s.n())
        .scan(0.0, |acc, i| {
            *acc += (s.todays_forwards[i] - MULTI_STEP_FIXED_RATE)
                * s.accruals[i]
                * s.todays_discounts[i + 1];
            Some(*acc)
        })
        .collect();
    let swaps = MultiStepSwapStrip::coinitial(
        &s.rate_times,
        s.accruals.clone(),
        s.accruals.clone(),
        s.payment_times.clone(),
        MULTI_STEP_FIXED_RATE,
    )
    .unwrap();
    builder.add(Box::new(swaps), 1.0).unwrap();
    expected_values.push(expected("coinitial swap", values, 2.32));
}

/// First half of C++ `addCoterminalSwapsAndSwaptions`: adds both products and the swap
/// values. The swaption values depend on the finalized evolution, so
/// [`coterminal_swaption_values`] computes them afterwards.
fn add_coterminal_swaps_and_swaptions(
    s: &Setup,
    builder: &mut MultiProductCompositeBuilder,
    expected_values: &mut Vec<SubProductExpectedValues>,
) {
    let swaps = MultiStepSwapStrip::coterminal(
        &s.rate_times,
        s.accruals.clone(),
        s.accruals.clone(),
        s.payment_times.clone(),
        MULTI_STEP_FIXED_RATE,
    )
    .unwrap();
    let payoffs: Vec<Arc<dyn StrikedTypePayoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| {
            Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn StrikedTypePayoff>
        })
        .collect();
    let swaptions =
        MultiStepCoterminalSwaptions::new(&s.rate_times, s.rate_times.clone(), payoffs).unwrap();
    builder.add(Box::new(swaps), 1.0).unwrap();
    builder.add(Box::new(swaptions), 1.0).unwrap();

    let cs = todays_curve_state(s);
    let atm_rates = cs.coterminal_swap_rates();
    let values = (0..s.n())
        .map(|i| {
            cs.coterminal_swap_annuity(0, i)
                * (atm_rates[i] - MULTI_STEP_FIXED_RATE)
                * s.todays_discounts[0]
        })
        .collect();
    expected_values.push(expected("coterminal swap", values, 2.32));
}

/// Black prices of the coterminal swaptions, with swap-rate variances mapped from the
/// forward-rate covariance of a full-factor flat-vol model on `evolution`.
fn coterminal_swaption_values(s: &Setup, evolution: &EvolutionDescription) -> Vec<Real> {
    let displacement = 0.0;
    let cs = todays_curve_state(s);
    let jacobian = coterminal_swap_zed_matrix(&cs, displacement);
    let model = make_market_model(
        s,
        true,
        evolution,
        s.n(),
        MarketModelType::ExponentialCorrelationFlatVolatility,
    );
    (0..s.n())
        .map(|i| {
            let swaps_covariance: Matrix =
                &(&jacobian * model.total_covariance(i)) * &jacobian.transpose();
            black_formula(
                OptionType::Call,
                s.todays_forwards[i] + displacement,
                cs.coterminal_swap_rates()[i] + displacement,
                swaps_covariance[(i, i)].sqrt(),
                cs.coterminal_swap_annuity(0, i) * s.todays_discounts[0],
                0.0,
            )
            .unwrap()
        })
        .collect()
}

/// The C++ `testAllMultiStepProducts` composite with the expected value of every
/// sub-product.
fn multi_step_composite(s: &Setup) -> (MultiProductComposite, Vec<SubProductExpectedValues>) {
    let mut builder = MultiProductComposite::builder();
    let mut expected_values = Vec::new();
    add_forwards(s, &mut builder, &mut expected_values);
    add_optionlets(s, &mut builder, &mut expected_values);
    add_coinitial_swaps(s, &mut builder, &mut expected_values);
    add_coterminal_swaps_and_swaptions(s, &mut builder, &mut expected_values);
    let product = builder.finalize().unwrap();
    let swaptions = coterminal_swaption_values(s, product.evolution());
    expected_values.push(expected("coterminal swaption", swaptions, 2.32));
    (product, expected_values)
}

#[test]
fn all_multi_step_products() {
    let s = Setup::new();
    let (product, expected) = multi_step_composite(&s);
    let evolution = product.evolution().clone();
    for kind in MARKET_MODEL_TYPES {
        for factors in [4, 8, s.n()] {
            for measure in [
                MeasureType::Terminal,
                MeasureType::MoneyMarketPlus,
                MeasureType::MoneyMarket,
            ] {
                let numeraires = make_measure(&product, measure);
                let model = make_market_model(&s, true, &evolution, factors, kind);
                let evolvers = [EvolverType::Pc, EvolverType::Balland, EvolverType::Ipc];
                let stop = usize::from(!is_in_terminal_measure(&evolution, &numeraires));
                for &evolver_type in &evolvers[..evolvers.len() - stop] {
                    let evolver = make_evolver(&model, &numeraires, &sobol_factory(), evolver_type);
                    let stats = simulate(&s, evolver, &product);
                    let config =
                        format!("{kind:?}, {factors} factors, {measure:?}, {evolver_type:?}");
                    check_multi_product_composite_results(&stats, &expected, &config);
                }
            }
        }
    }
}

#[test]
fn inverse_floater() {
    let s = Setup::new();
    let n = s.n();
    let terms = InverseFloaterTerms {
        fixed_accruals: s.accruals.clone(),
        floating_accruals: s.accruals.clone(),
        fixed_strikes: vec![0.1; n],
        fixed_multipliers: vec![2.0; n],
        floating_spreads: vec![0.002; n],
        payment_times: s.payment_times.clone(),
        payer: true,
    };
    let product = MultiStepInverseFloater::new(&s.rate_times, terms.clone()).unwrap();
    let pathwise = MarketModelPathwiseInverseFloater::new(&s.rate_times, terms.clone()).unwrap();
    let mut builder = MultiProductComposite::builder();
    builder
        .add(Box::new(product.clone()), 1.0)
        .unwrap()
        .add(
            Box::new(MultiProductPathwiseWrapper::new(Box::new(pathwise))),
            1.0,
        )
        .unwrap();
    let composite = builder.finalize().unwrap();
    let evolution = composite.evolution().clone();

    for kind in MARKET_MODEL_TYPES {
        let factors = n.min(3);
        let numeraires = make_measure(&product, MeasureType::MoneyMarket);
        let model = make_market_model(&s, false, &evolution, factors, kind);
        let factory = MtBrownianGeneratorFactory::new(SEED);
        let evolver = make_evolver(&model, &numeraires, &factory, EvolverType::Pc);
        let stats = simulate(&s, evolver, &composite);
        let means = stats.mean().unwrap();
        let errors = stats.error_estimate().unwrap();

        let true_price: Real = (0..n)
            .map(|i| {
                let vol = model.total_covariance(i)[(i, i)].sqrt();
                let floating = terms.floating_accruals[i]
                    * (s.todays_forwards[i] + terms.floating_spreads[i])
                    * s.todays_discounts[i + 1];
                let inverse = 2.0
                    * terms.fixed_accruals[i]
                    * s.todays_discounts[i + 1]
                    * black_formula(
                        OptionType::Put,
                        terms.fixed_strikes[i] / 2.0,
                        s.todays_forwards[i],
                        vol,
                        1.0,
                        0.0,
                    )
                    .unwrap();
                floating - inverse
            })
            .sum();
        let error_in_sds = (means[0] - true_price) / errors[0];
        assert!(
            error_in_sds.abs() <= 4.0,
            "{kind:?}: inverse floater price error {error_in_sds} sds; price {true_price}, MC {}",
            means[0]
        );
        assert!(
            (means[0] - means[1]).abs() <= 1e-12,
            "{kind:?}: inverse floater and wrapped pathwise inverse floater disagree: {} vs {}",
            means[0],
            means[1]
        );
    }
}

#[test]
fn period_adapter() {
    let s = Setup::new();
    let cs = todays_curve_state(&s);
    let (period, offset) = (2, 0);
    let big_cs = restrict_curve_state(&cs, period, offset).unwrap();
    let mut payment_times = big_cs.rate_times().to_vec();
    payment_times.pop();
    let k = big_cs.number_of_rates();
    let call = |strike: Rate| {
        Arc::new(PlainVanillaPayoff::new(OptionType::Call, strike)) as Arc<dyn StrikedTypePayoff>
    };
    let product = MultiStepPeriodCapletSwaptions::new(
        &s.rate_times,
        &payment_times,
        &payment_times,
        (0..k).map(|i| call(big_cs.forward_rate(i))).collect(),
        (0..k)
            .map(|i| call(big_cs.coterminal_swap_rate(i)))
            .collect(),
        period,
        offset,
    )
    .unwrap();

    let original = make_market_model(
        &s,
        true,
        product.evolution(),
        5,
        MarketModelType::ExponentialCorrelationAbcdVolatility,
    );
    let forward_model =
        FwdPeriodAdapter::new(original.as_ref(), period, offset, Vec::new()).unwrap();
    let swap_model = FwdToCotSwapAdapter::new(&forward_model).unwrap();
    let final_forward = forward_model.total_covariance(forward_model.number_of_steps() - 1);
    let final_swap = swap_model.total_covariance(swap_model.number_of_steps() - 1);
    let d = s.displacement;
    let approx_caplets: Vec<Real> = (0..k)
        .map(|j| {
            let annuity =
                s.todays_discounts[0] * big_cs.discount_ratio(j + 1, 0) * big_cs.rate_taus()[j];
            let f = big_cs.forward_rate(j) + d;
            black_formula(
                OptionType::Call,
                f,
                f,
                final_forward[(j, j)].sqrt(),
                annuity,
                0.0,
            )
            .unwrap()
        })
        .collect();
    let approx_swaptions: Vec<Real> = (0..k)
        .map(|j| {
            let annuity = s.todays_discounts[0] * big_cs.coterminal_swap_annuity(0, j);
            let r = big_cs.coterminal_swap_rate(j) + d;
            black_formula(
                OptionType::Call,
                r,
                r,
                final_swap[(j, j)].sqrt(),
                annuity,
                0.0,
            )
            .unwrap()
        })
        .collect();

    let evolver = make_evolver(
        &original,
        &product.suggested_numeraires(),
        &sobol_factory(),
        EvolverType::Pc,
    );
    let stats = simulate(&s, evolver, &product);
    let results = stats.mean().unwrap();
    let errors = stats.error_estimate().unwrap();
    assert_eq!(results.len(), 2 * k);
    let tolerance = 4.0;
    for (i, approx) in approx_caplets.iter().chain(&approx_swaptions).enumerate() {
        let error_in_sds = (results[i] - approx) / errors[i];
        assert!(
            error_in_sds.abs() <= tolerance,
            "{} {}: approx price {approx}, simulation price {}, error in sds {error_in_sds}",
            if i < k { "caplet" } else { "swaption" },
            i % k + 1,
            results[i]
        );
    }
}

const TRAINING_PATHS: Size = 8191;
const CALLABLE_FIXED_RATE: Rate = 0.04;

/// The payer and receiver swaps, null rebate and naive trigger strategy shared by the
/// C++ callable-swap tests.
struct CallableSwapSetup {
    payer: MultiStepSwap,
    receiver: MultiStepSwap,
    exercise_times: Vec<Time>,
    null_rebate: NothingExerciseValue,
    naif_strategy: SwapRateTrigger,
    evolution: EvolutionDescription,
}

impl CallableSwapSetup {
    fn new(s: &Setup) -> Self {
        let swap = |payer| {
            MultiStepSwap::new(
                &s.rate_times,
                s.accruals.clone(),
                s.accruals.clone(),
                s.payment_times.clone(),
                CALLABLE_FIXED_RATE,
                payer,
            )
            .unwrap()
        };
        let exercise_times = s.rate_times[..s.rate_times.len() - 1].to_vec();
        let naif_strategy = SwapRateTrigger::new(
            &s.rate_times,
            vec![CALLABLE_FIXED_RATE; exercise_times.len()],
            exercise_times.clone(),
        )
        .unwrap();
        let null_rebate = NothingExerciseValue::new(&s.rate_times).unwrap();
        let receiver = swap(false);
        let dummy = CallSpecifiedMultiProduct::new(
            Box::new(receiver.clone()),
            Box::new(naif_strategy.clone()),
            Box::new(ExerciseAdapter::new(Box::new(null_rebate.clone()))),
        )
        .unwrap();
        Self {
            payer: swap(true),
            receiver,
            exercise_times,
            null_rebate,
            naif_strategy,
            evolution: dummy.evolution().clone(),
        }
    }

    fn dummy_product(&self) -> CallSpecifiedMultiProduct {
        CallSpecifiedMultiProduct::new(
            Box::new(self.receiver.clone()),
            Box::new(self.naif_strategy.clone()),
            Box::new(ExerciseAdapter::new(Box::new(self.null_rebate.clone()))),
        )
        .unwrap()
    }

    /// Payer, receiver, Bermudan into the payer and callable receiver, all exercised by
    /// `strategy`.
    fn all_products(&self, strategy: &dyn ExerciseStrategy) -> MultiProductComposite {
        let bermudan = CallSpecifiedMultiProduct::new(
            // C++ leaves the number of steps at its default, after which the swaption
            // is finished at the first one, but its composite goes on with it.
            Box::new(
                MultiStepNothing::new(&self.evolution, 1, self.evolution.number_of_steps())
                    .unwrap(),
            ),
            strategy.boxed_clone(),
            Box::new(self.payer.clone()),
        )
        .unwrap();
        let callable = CallSpecifiedMultiProduct::new(
            Box::new(self.receiver.clone()),
            strategy.boxed_clone(),
            Box::new(ExerciseAdapter::new(Box::new(self.null_rebate.clone()))),
        )
        .unwrap();
        let mut builder = MultiProductComposite::builder();
        builder
            .add(Box::new(self.payer.clone()), 1.0)
            .unwrap()
            .add(Box::new(self.receiver.clone()), 1.0)
            .unwrap()
            .add(Box::new(bermudan), 1.0)
            .unwrap()
            .add(Box::new(callable), 1.0)
            .unwrap();
        builder.finalize().unwrap()
    }
}

/// Mirrors the C++ `checkCallableSwap`.
fn check_callable_swap(stats: &SequenceStatisticsInc, config: &str) {
    let mean = stats.mean().unwrap();
    let (payer, receiver, bermudan, callable) = (mean[0], mean[1], mean[2], mean[3]);
    let tolerance = 1.1e-15;
    let swap_error = (receiver + payer).abs();
    let callable_error = (receiver + bermudan - callable).abs();
    assert!(
        swap_error <= tolerance,
        "{config}: payer {payer} and receiver {receiver} swaps disagree by {swap_error}"
    );
    assert!(
        bermudan >= 0.0,
        "{config}: negative bermudan value {bermudan}"
    );
    assert!(
        callable >= receiver,
        "{config}: callable {callable} worth less than receiver {receiver}"
    );
    assert!(
        callable_error <= tolerance,
        "{config}: receiver {receiver} + bermudan {bermudan} != callable {callable} \
         (error {callable_error})"
    );
}

/// The lower-bound check and the (unchecked, as in C++) upper-bound simulation shared by
/// the callable-swap tests, for one model/measure/evolver configuration.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per C++ loop variable"
)]
fn check_callable_swap_bounds(
    s: &Setup,
    c: &CallableSwapSetup,
    model: &Arc<dyn MarketModel>,
    numeraires: &[Size],
    evolver_type: EvolverType,
    evolver: Box<dyn MarketModelEvolver>,
    strategy: &dyn ExerciseStrategy,
    config: &str,
) {
    let stats = simulate(s, evolver, &c.all_products(strategy));
    check_callable_swap(&stats, config);

    let outer = make_evolver(
        model,
        numeraires,
        &sobol_factory_seeded(SEED + 142),
        evolver_type,
    );
    let is_exercise_time =
        is_in_subset(c.evolution.evolution_times(), &strategy.exercise_times()).unwrap();
    let inner: Vec<Box<dyn MarketModelEvolver>> = is_exercise_time
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e)
        .map(|(step, _)| {
            let factory = MtBrownianGeneratorFactory::new(SEED + step as u64);
            make_evolver_at(model, numeraires, &factory, evolver_type, step)
        })
        .collect();
    let initial_numeraire_value = s.todays_discounts[outer.numeraires()[0]];
    let mut engine = UpperBoundEngine::new(
        outer,
        inner,
        &c.receiver,
        &c.null_rebate,
        &c.receiver,
        &c.null_rebate,
        strategy,
        initial_numeraire_value,
    )
    .unwrap();
    let mut upper = Statistics::new();
    engine.multiple_path_values(&mut upper, 255, 256).unwrap();
    let (delta, delta_error) = (upper.mean().unwrap(), upper.error_estimate().unwrap());
    assert!(
        delta.is_finite() && delta_error.is_finite(),
        "{config}: upper bound {delta} +- {delta_error}"
    );
}

#[test]
fn callable_swap_naif() {
    let s = Setup::new();
    let c = CallableSwapSetup::new(&s);
    let dummy = c.dummy_product();
    for kind in MARKET_MODEL_TYPES {
        for factors in [4, s.n()] {
            let numeraires = make_measure(&dummy, MeasureType::MoneyMarketPlus);
            let model = make_market_model(&s, true, &c.evolution, factors, kind);
            let evolvers = [EvolverType::Pc, EvolverType::Balland, EvolverType::Ipc];
            let stop = usize::from(!is_in_terminal_measure(&c.evolution, &numeraires));
            for &evolver_type in &evolvers[..evolvers.len() - stop] {
                let evolver = make_evolver(&model, &numeraires, &sobol_factory(), evolver_type);
                let config = format!("naif, {kind:?}, {factors} factors, {evolver_type:?}");
                check_callable_swap_bounds(
                    &s,
                    &c,
                    &model,
                    &numeraires,
                    evolver_type,
                    evolver,
                    &c.naif_strategy,
                    &config,
                );
            }
        }
    }
}

#[test]
fn callable_swap_ls() {
    let s = Setup::new();
    let c = CallableSwapSetup::new(&s);
    let dummy = c.dummy_product();
    let basis_system = SwapBasisSystem::new(&s.rate_times, &c.exercise_times).unwrap();
    let control = NothingExerciseValue::new(&s.rate_times).unwrap();
    for kind in MARKET_MODEL_TYPES {
        for factors in [4, s.n()] {
            let numeraires = make_measure(&dummy, MeasureType::MoneyMarket);
            let model = make_market_model(&s, true, &c.evolution, factors, kind);
            let evolvers = [EvolverType::Pc, EvolverType::Balland, EvolverType::Ipc];
            let stop = usize::from(!is_in_terminal_measure(&c.evolution, &numeraires));
            for &evolver_type in &evolvers[..evolvers.len() - stop] {
                let mut evolver = make_evolver(&model, &numeraires, &sobol_factory(), evolver_type);
                let mut collected = collect_node_data(
                    evolver.as_mut(),
                    &mut c.receiver.clone(),
                    &mut basis_system.clone(),
                    &mut c.null_rebate.clone(),
                    &mut control.clone(),
                    TRAINING_PATHS,
                )
                .unwrap();
                let (_, coefficients) =
                    generic_longstaff_schwartz_regression(&mut collected).unwrap();
                let strategy = LongstaffSchwartzExerciseStrategy::new(
                    Box::new(basis_system.clone()),
                    coefficients,
                    &c.evolution,
                    numeraires.clone(),
                    Box::new(c.null_rebate.clone()),
                    Box::new(control.clone()),
                )
                .unwrap();
                let config = format!("LS, {kind:?}, {factors} factors, {evolver_type:?}");
                check_callable_swap_bounds(
                    &s,
                    &c,
                    &model,
                    &numeraires,
                    evolver_type,
                    evolver,
                    &strategy,
                    &config,
                );
            }
        }
    }
}

/// C++ `testCallableSwapAnderson`, a template over six (model, factors) slices.
#[test]
fn callable_swap_anderson() {
    let s = Setup::new();
    let c = CallableSwapSetup::new(&s);
    let dummy = c.dummy_product();
    let control = NothingExerciseValue::new(&s.rate_times).unwrap();
    let parametric_form = TriggeredSwapExercise::new(
        &s.rate_times,
        &c.exercise_times,
        vec![CALLABLE_FIXED_RATE; c.exercise_times.len()],
    )
    .unwrap();
    for kind in MARKET_MODEL_TYPES {
        for factors in [4, 8, s.n()] {
            let numeraires = make_measure(&dummy, MeasureType::Terminal);
            let model = make_market_model(&s, true, &c.evolution, factors, kind);
            let evolvers = [EvolverType::Pc, EvolverType::Balland, EvolverType::Ipc];
            let stop = usize::from(!is_in_terminal_measure(&c.evolution, &numeraires));
            for &evolver_type in &evolvers[..evolvers.len() - stop] {
                let mut evolver = make_evolver(&model, &numeraires, &sobol_factory(), evolver_type);
                let mut collected = collect_node_data(
                    evolver.as_mut(),
                    &mut c.receiver.clone(),
                    &mut parametric_form.clone(),
                    &mut c.null_rebate.clone(),
                    &mut control.clone(),
                    TRAINING_PATHS,
                )
                .unwrap();
                let end_criteria =
                    EndCriteria::new(1000, Some(100), 1e-8, 1e-16, Some(1e-8)).unwrap();
                let (_, parameters) = generic_early_exercise_optimization(
                    &mut collected,
                    &parametric_form,
                    &end_criteria,
                    &mut Simplex::new(0.01),
                )
                .unwrap();
                let strategy =
                    ParametricExerciseAdapter::new(Box::new(parametric_form.clone()), parameters);
                let config = format!("Anderson, {kind:?}, {factors} factors, {evolver_type:?}");
                check_callable_swap_bounds(
                    &s,
                    &c,
                    &model,
                    &numeraires,
                    evolver_type,
                    evolver,
                    &strategy,
                    &config,
                );
            }
        }
    }
}

/// Multi-step forwards struck at `forward_strikes` and ATM caplets, in one composite.
fn multi_step_forwards_and_optionlets(
    s: &Setup,
    forward_strikes: &[Rate],
) -> MultiProductComposite {
    let optionlet_payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn Payoff>)
        .collect();
    let mut builder = MultiProductComposite::builder();
    builder
        .add(
            Box::new(
                MultiStepForwards::new(
                    &s.rate_times,
                    s.accruals.clone(),
                    s.payment_times.clone(),
                    forward_strikes.to_vec(),
                )
                .unwrap(),
            ),
            1.0,
        )
        .unwrap()
        .add(
            Box::new(
                MultiStepOptionlets::new(
                    &s.rate_times,
                    s.accruals.clone(),
                    s.payment_times.clone(),
                    optionlet_payoffs,
                )
                .unwrap(),
            ),
            1.0,
        )
        .unwrap();
    builder.finalize().unwrap()
}

/// Heston prices of the ATM caplets, with zero rates so the spot is the forward
/// (C++ `AnalyticHestonEngine::priceVanillaPayoff`, Gatheral, Gauss–Laguerre 128).
fn heston_caplet_values(
    s: &Setup,
    mean_level: Real,
    reversion_speed: Real,
    vol_var: Real,
    v0: Real,
) -> Vec<Real> {
    let today = common::today();
    let dc = DayCounter::new(Actual365Fixed::new());
    let zero: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.0, dc).unwrap());
    (0..s.n())
        .map(|i| {
            let vol = s.volatilities[i];
            let spot = s.todays_forwards[i] + s.displacement;
            let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
            let process = Arc::new(HestonProcess::new(
                Arc::clone(&zero),
                Arc::clone(&zero),
                s0,
                v0 * vol * vol,
                reversion_speed,
                vol * vol * mean_level,
                vol * vol_var,
                0.0,
            ));
            let model = Arc::new(RwLock::new(HestonModel::new(process).unwrap()));
            let pricer = AnalyticHestonPricer::with_formula(
                model,
                ComplexLogFormula::Gatheral,
                FourierIntegration::GaussLaguerre(128),
                1e-25,
                -0.5,
            )
            .unwrap();
            pricer
                .npv(OptionType::Call, spot, today, s.rate_times[i])
                .unwrap()
                * s.accruals[i]
                * s.todays_discounts[i + 1]
        })
        .collect()
}

#[test]
fn stoch_vol_forwards_and_optionlets() {
    let s = Setup::new();
    let n = s.n();
    let forward_strikes: Vec<Rate> = s.todays_forwards.iter().map(|f| f + 0.01).collect();
    let product = multi_step_forwards_and_optionlets(&s, &forward_strikes);
    let evolution = product.evolution().clone();

    let (first_volatility_factor, volatility_factor_step) = (2, 2);
    let (mean_level, reversion_speed, vol_var, v0) = (1.0, 1.0, 1.0, 1.0);
    let vol_process = SquareRootAndersen::new(
        mean_level,
        reversion_speed,
        vol_var,
        v0,
        evolution.evolution_times(),
        8,
        0.5,
        0.5,
        1.5,
    )
    .unwrap();

    let heston_caplets = heston_caplet_values(&s, mean_level, reversion_speed, vol_var, v0);

    for factors in [1, 2, n] {
        for measure in [MeasureType::MoneyMarket, MeasureType::Terminal] {
            let numeraires = make_measure(&product, measure);
            let model = make_market_model(
                &s,
                true,
                &evolution,
                factors,
                MarketModelType::ExponentialCorrelationFlatVolatility,
            );
            let evolver = SvddFwdRatePc::new(
                model,
                &MtBrownianGeneratorFactory::new(SEED),
                Box::new(vol_process.clone()),
                first_volatility_factor,
                volatility_factor_step,
                numeraires,
                0,
            )
            .unwrap();
            let stats = simulate(&s, Box::new(evolver), &product);
            let results = stats.mean().unwrap();
            let errors = stats.error_estimate().unwrap();
            let config = format!("{factors} factors, {measure:?}");
            for i in 0..n {
                let true_value = s.todays_discounts[i]
                    - s.todays_discounts[i + 1] * (1.0 + forward_strikes[i] * s.accruals[i]);
                let error_sds = (results[i] - true_value) / errors[i];
                assert!(
                    error_sds.abs() <= 3.5,
                    "{config}: forward {i} error {error_sds} sds; true {true_value}, MC {}",
                    results[i]
                );
            }
            for i in 0..n {
                // QuantLib scales the caplet error by the forward's standard error; kept.
                let error_sds = (results[i + n] - heston_caplets[i]) / errors[i];
                assert!(
                    error_sds.abs() <= 4.0,
                    "{config}: caplet {i} error {error_sds} sds; true {}, MC {}",
                    heston_caplets[i],
                    results[i + n]
                );
            }
        }
    }
}

/// Black price of a cash-or-nothing caplet (C++ `BlackCalculator` on a
/// `CashOrNothingPayoff`).
fn digital_caplet(strike: Rate, forward: Rate, std_dev: Real, discount: Real, cash: Real) -> Real {
    cash * discount
        * black_formula_cash_itm_probability(OptionType::Call, strike, forward, std_dev, 0.0)
            .unwrap()
}

/// Black prices of the cash-or-nothing caplets with all forwards bumped by `bump` (the
/// C++ `pricePlus`/`price0`/`priceMinus`).
fn bumped_digital_caplets(s: &Setup, cash: Real, bump: Spread) -> Vec<Real> {
    let mut disc = s.todays_discounts[0];
    (0..s.n())
        .map(|i| {
            let tau = s.rate_times[i + 1] - s.rate_times[i];
            let fwd = s.todays_forwards[i] + bump;
            disc /= 1.0 + fwd * tau;
            digital_caplet(
                s.todays_forwards[i] + s.displacement,
                fwd,
                s.volatilities[i] * s.rate_times[i].sqrt(),
                disc * tau,
                cash,
            )
        })
        .collect()
}

/// The C++ `testGreeks` proxy engine: delta/gamma from forward-bumped and vega from
/// vol-bumped constrained Euler evolvers.
fn proxy_greek_engine(
    s: &Setup,
    product: &MultiStepOptionlets,
    evolver: LogNormalFwdRateEvolver,
    numeraires: &[Size],
    factors: Size,
    (forward_bump, vol_bump): (Spread, Volatility),
) -> ProxyGreekEngine {
    let evolution = product.evolution();
    let kind = MarketModelType::ExponentialCorrelationAbcdVolatility;
    let steps = evolution.evolution_times().len();
    let start_index: Vec<Size> = (0..steps).collect();
    let end_index: Vec<Size> = (1..=steps).collect();
    let factory = sobol_factory();
    let constrained = |forward: Spread, vol: Volatility| -> Box<dyn ConstrainedEvolver> {
        let model = make_bumped_market_model(s, true, evolution, factors, kind, forward, vol);
        let mut e =
            LogNormalFwdRateEulerConstrained::new(model, &factory, numeraires.to_vec(), 0).unwrap();
        e.set_constraint_type(&start_index, &end_index).unwrap();
        Box::new(e)
    };
    let delta_gamma = vec![
        constrained(-forward_bump, 0.0),
        constrained(forward_bump, 0.0),
    ];
    let vega = vec![constrained(0.0, -vol_bump), constrained(0.0, vol_bump)];
    let h2 = forward_bump * forward_bump;
    let delta_gamma_weights = vec![
        vec![0.0, -1.0 / (2.0 * forward_bump), 1.0 / (2.0 * forward_bump)],
        vec![-2.0 / h2, 1.0 / h2, 1.0 / h2],
    ];
    let vega_weights = vec![vec![0.0, -1.0 / (2.0 * vol_bump), 1.0 / (2.0 * vol_bump)]];
    ProxyGreekEngine::new(
        Box::new(evolver),
        vec![delta_gamma, vega],
        vec![delta_gamma_weights, vega_weights],
        start_index,
        end_index,
        product.boxed_clone(),
        s.todays_discounts[numeraires[0]],
    )
    .unwrap()
}

#[test]
fn greeks() {
    let s = Setup::new();
    let n = s.n();
    let cash = 0.01;
    let payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(CashOrNothingPayoff::new(OptionType::Call, f, cash)) as Arc<dyn Payoff>)
        .collect();
    let product = MultiStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        payoffs,
    )
    .unwrap();
    let evolution = product.evolution().clone();
    let kind = MarketModelType::ExponentialCorrelationAbcdVolatility;
    let (forward_bump, vol_bump) = (1.0e-6, 1.0e-4);

    let price_with = |bump: Spread| bumped_digital_caplets(&s, cash, bump);
    let (price_plus, price0, price_minus) = (
        price_with(forward_bump),
        price_with(0.0),
        price_with(-forward_bump),
    );

    for factors in [4, 8, n] {
        let numeraires = make_measure(&product, MeasureType::MoneyMarket);
        let factory = sobol_factory();
        let model = make_market_model(&s, true, &evolution, factors, kind);
        let evolver = LogNormalFwdRateEvolver::new(
            LogNormalScheme::Euler,
            model,
            &factory,
            numeraires.clone(),
            0,
        )
        .unwrap();
        let mut engine = proxy_greek_engine(
            &s,
            &product,
            evolver,
            &numeraires,
            factors,
            (forward_bump, vol_bump),
        );
        let products = product.number_of_products();
        let mut stats = SequenceStatisticsInc::new(products);
        let mut greek_stats = vec![
            vec![SequenceStatisticsInc::new(products); 2],
            vec![SequenceStatisticsInc::new(products)],
        ];
        engine
            .multiple_path_values(&mut stats, &mut greek_stats, PATHS)
            .unwrap();
        let values = stats.mean().unwrap();
        let errors = stats.error_estimate().unwrap();
        let deltas = greek_stats[0][0].mean().unwrap();
        let delta_errors = greek_stats[0][0].error_estimate().unwrap();
        let gammas = greek_stats[0][1].mean().unwrap();
        let gamma_errors = greek_stats[0][1].error_estimate().unwrap();
        let vegas = greek_stats[1][0].mean().unwrap();
        let vega_errors = greek_stats[1][0].error_estimate().unwrap();
        for i in 0..products {
            let num_delta = (price_plus[i] - price_minus[i]) / (2.0 * forward_bump);
            let num_gamma =
                (price_plus[i] - 2.0 * price0[i] + price_minus[i]) / (forward_bump * forward_bump);
            // QuantLib only reports these; we check them at the 4 s.e. used elsewhere here.
            for (what, mc, se, expected) in [
                ("value", values[i], errors[i], price0[i]),
                ("delta", deltas[i], delta_errors[i], num_delta),
                ("gamma", gammas[i], gamma_errors[i], num_gamma),
            ] {
                let error_in_sds = (mc - expected) / se;
                assert!(
                    error_in_sds.abs() <= 4.0,
                    "{factors} factors, caplet {i}: {what} {mc} +- {se} vs {expected} \
                     ({error_in_sds:.2} s.e.)"
                );
            }
            assert!(
                vegas[i].is_finite() && vega_errors[i].is_finite(),
                "{factors} factors, caplet {i}: vega {} +- {}",
                vegas[i],
                vega_errors[i]
            );
        }
    }
}

/// Black price of the ATM caplet on rate `k` given `forwards` and the discount factor to
/// its payment (C++ `BlackCalculator` on the displaced payoff).
fn black_caplet(s: &Setup, k: Size, forward: Rate, discount: Real) -> Real {
    let tau = s.rate_times[k + 1] - s.rate_times[k];
    black_formula(
        OptionType::Call,
        s.todays_forwards[k] + s.displacement,
        forward,
        s.volatilities[k] * s.rate_times[k].sqrt(),
        discount * tau,
        0.0,
    )
    .unwrap()
}

/// Central-difference Black deltas of each caplet to each initial forward:
/// `result[(caplet, rate)]`.
fn black_caplet_deltas(s: &Setup, forward_bump: Spread) -> Matrix {
    let n = s.n();
    let mut deltas = Matrix::zeros(n, n);
    let curve = |bumped: Size, bump: Spread| -> (Vec<Rate>, Vec<Real>) {
        let fwds: Vec<Rate> = (0..n)
            .map(|j| s.todays_forwards[j] + if j == bumped { bump } else { 0.0 })
            .collect();
        let mut disc = vec![s.todays_discounts[0]; n + 1];
        for j in 0..n {
            disc[j + 1] = disc[j] / (1.0 + fwds[j] * (s.rate_times[j + 1] - s.rate_times[j]));
        }
        (fwds, disc)
    };
    for i in 0..n {
        let (fwd_plus, disc_plus) = curve(i, forward_bump);
        let (fwd_minus, disc_minus) = curve(i, -forward_bump);
        for k in 0..n {
            let up = black_caplet(s, k, fwd_plus[k], disc_plus[k + 1]);
            let down = black_caplet(s, k, fwd_minus[k], disc_minus[k + 1]);
            deltas[(k, i)] = (up - down) / (2.0 * forward_bump);
        }
    }
    deltas
}

#[test]
fn pathwise_greeks() {
    let s = Setup::new();
    let n = s.n();
    let payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn Payoff>)
        .collect();
    let product_dummy = MultiStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        payoffs,
    )
    .unwrap();
    let forward_bump = 1.0e-6;
    let model_deltas = black_caplet_deltas(&s, forward_bump);
    let model_prices: Vec<Real> = (0..n)
        .map(|i| black_caplet(&s, i, s.todays_forwards[i], s.todays_discounts[i + 1]))
        .collect();
    let caplets: [Box<dyn MarketModelPathwiseMultiProduct>; 2] = [
        Box::new(
            MarketModelPathwiseMultiCaplet::new(
                &s.rate_times,
                s.accruals.clone(),
                s.payment_times.clone(),
                s.todays_forwards.clone(),
            )
            .unwrap(),
        ),
        Box::new(
            MarketModelPathwiseMultiDeflatedCaplet::new(
                &s.rate_times,
                s.accruals.clone(),
                s.payment_times.clone(),
                s.todays_forwards.clone(),
            )
            .unwrap(),
        ),
    ];
    for product in caplets {
        let evolution = product.evolution().clone();
        let factors = 2;
        let numeraires = make_measure(&product_dummy, MeasureType::MoneyMarket);
        let model = make_market_model(
            &s,
            true,
            &evolution,
            factors,
            MarketModelType::ExponentialCorrelationAbcdVolatility,
        );
        let evolver = LogNormalFwdRateEvolver::new(
            LogNormalScheme::Euler,
            Arc::clone(&model),
            &MtBrownianGeneratorFactory::new(SEED),
            numeraires.clone(),
            0,
        )
        .unwrap();
        let p = product.number_of_products();
        let deflated = product.already_deflated();
        let mut engine = PathwiseAccountingEngine::new(
            evolver,
            product,
            model,
            s.todays_discounts[numeraires[0]],
        )
        .unwrap();
        let mut stats = SequenceStatisticsInc::new(p * (n + 1));
        engine.multiple_path_values(&mut stats, PATHS).unwrap();
        let values = stats.mean().unwrap();
        let errors = stats.error_estimate().unwrap();
        let threshold = 3.5;
        for i in 0..p {
            let price_sds = (values[i] - model_prices[i]) / errors[i];
            assert!(
                price_sds.abs() <= threshold,
                "deflated {deflated}: caplet {i} price {} vs {} ({price_sds:.2} s.e.)",
                values[i],
                model_prices[i]
            );
            for j in 0..n {
                let (delta, delta_error) = (values[(i + 1) * p + j], errors[(i + 1) * p + j]);
                let model_delta = model_deltas[(i, j)];
                let delta_sds = if delta_error > 0.0 {
                    (delta - model_delta) / delta_error
                } else if (model_delta - delta).abs() < 1e-10 {
                    0.0 // zero over zero
                } else {
                    100.0
                };
                assert!(
                    delta_sds.abs() <= threshold,
                    "deflated {deflated}: caplet {i} delta {j} {delta} +- {delta_error} vs \
                     {model_delta} ({delta_sds:.2} s.e.)"
                );
            }
        }
    }
}

// testPathwiseVegas is split into one Rust test per check block of the C++ case.

/// Pseudo-root bump size for the numerical pseudo-derivative checks.
const PSEUDO_BUMP: Real = 1e-7;

/// The C++ `testPathwiseVegas` setup: ATM optionlets give the evolution.
fn vegas_setup() -> (Setup, EvolutionDescription) {
    let s = Setup::new();
    let payoffs: Vec<Arc<dyn Payoff>> = s
        .todays_forwards
        .iter()
        .map(|&f| Arc::new(PlainVanillaPayoff::new(OptionType::Call, f)) as Arc<dyn Payoff>)
        .collect();
    let product = MultiStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        payoffs,
    )
    .unwrap();
    let evolution = product.evolution().clone();
    (s, evolution)
}

fn abcd_model(s: &Setup, evolution: &EvolutionDescription, factors: Size) -> Arc<dyn MarketModel> {
    make_market_model(
        s,
        true,
        evolution,
        factors,
        MarketModelType::ExponentialCorrelationAbcdVolatility,
    )
}

/// Calls `f(step, rate, factor, up, down)` with `model` rebuilt with pseudo-root element
/// `(step, rate, factor)` moved up and down by [`PSEUDO_BUMP`].
fn for_each_pseudo_bump(
    s: &Setup,
    model: &dyn MarketModel,
    mut f: impl FnMut(Size, Size, Size, &PseudoRootFacade, &PseudoRootFacade),
) {
    let mut roots: Vec<Matrix> = (0..model.number_of_steps())
        .map(|k| model.pseudo_root(k).clone())
        .collect();
    let facade = |roots: &[Matrix]| {
        PseudoRootFacade::new(
            roots.to_vec(),
            s.rate_times.clone(),
            model.initial_rates().to_vec(),
            model.displacements().to_vec(),
        )
        .unwrap()
    };
    for step in 0..model.number_of_steps() {
        for l in 0..model.number_of_rates() {
            for factor in 0..model.number_of_factors() {
                roots[step][(l, factor)] += PSEUDO_BUMP;
                let up = facade(&roots);
                roots[step][(l, factor)] -= 2.0 * PSEUDO_BUMP;
                let down = facade(&roots);
                roots[step][(l, factor)] += PSEUDO_BUMP;
                f(step, l, factor, &up, &down);
            }
        }
    }
}

/// Every cap `start..end` the C++ pseudo-derivative checks cover.
fn cap_ranges(n: Size) -> impl Iterator<Item = (Size, Size)> {
    (1..n - 1).flat_map(move |start| (start + 1..n).map(move |end| (start, end)))
}

fn mean_forward(s: &Setup) -> Rate {
    s.todays_forwards.iter().sum::<Rate>() / s.n() as Real
}

#[test]
fn pathwise_vegas_swaption_pseudo_derivative() {
    let (s, evolution) = vegas_setup();
    let n = evolution.number_of_rates();
    let model = abcd_model(&s, &evolution, 3.min(n));
    let (start, end) = (1.min(n - 2), n - 1);
    let derivative = SwaptionPseudoDerivative::new(model.as_ref(), start, end).unwrap();
    let mut failures = Vec::new();
    for_each_pseudo_bump(&s, model.as_ref(), |step, l, f, up, down| {
        let up_vol = swaption_implied_volatility(up, start, end).unwrap();
        let down_vol = swaption_implied_volatility(down, start, end).unwrap();
        let numerical = (up_vol - down_vol) / (2.0 * PSEUDO_BUMP);
        let analytic = derivative.volatility_derivative(step)[(l, f)];
        if (numerical - analytic).abs() > 1e-8 {
            failures.push((step, l, f, numerical, analytic));
        }
    });
    assert!(
        failures.is_empty(),
        "swaption pseudo test failed: {failures:?}"
    );
}

#[test]
fn pathwise_vegas_cap_pseudo_derivative() {
    let (s, evolution) = vegas_setup();
    let n = evolution.number_of_rates();
    let model = abcd_model(&s, &evolution, 3.min(n));
    let cap_strike = mean_forward(&s);
    let first_df = 0.95;
    let last = model.number_of_steps() - 1;
    let caplet = |k: Size, sd: Real| {
        black_formula(
            OptionType::Call,
            cap_strike,
            s.todays_forwards[k],
            sd,
            s.todays_discounts[k + 1] * evolution.rate_taus()[k],
            model.displacements()[k],
        )
        .unwrap()
    };
    let caps: Vec<((Size, Size), CapPseudoDerivative)> = cap_ranges(n)
        .map(|(a, b)| {
            let d = CapPseudoDerivative::new(model.as_ref(), cap_strike, a, b, first_df).unwrap();
            ((a, b), d)
        })
        .collect();

    // Price and implied-volatility derivatives against bumped models; each bumped
    // model is built once and reused for every cap.
    let (mut price_failures, mut vol_failures) = (0, 0);
    for_each_pseudo_bump(&s, model.as_ref(), |step, l, f, up, down| {
        let (cov_up, cov_down) = (up.total_covariance(last), down.total_covariance(last));
        for &((start, end), ref derivative) in &caps {
            let numerical: Real = (start..end)
                .map(|k| {
                    (caplet(k, cov_up[(k, k)].sqrt()) - caplet(k, cov_down[(k, k)].sqrt()))
                        / (2.0 * PSEUDO_BUMP)
                })
                .sum();
            if (numerical - derivative.price_derivative(step)[(l, f)]).abs() > 1e-8 {
                price_failures += 1;
            }
            let vol = |m: &PseudoRootFacade| {
                CapPseudoDerivative::new(m, cap_strike, start, end, first_df)
                    .unwrap()
                    .implied_volatility()
            };
            let vol_derivative = (vol(up) - vol(down)) / (2.0 * PSEUDO_BUMP);
            if (vol_derivative - derivative.volatility_derivative(step)[(l, f)]).abs() > 1e-4 {
                vol_failures += 1;
            }
        }
    });
    assert_eq!(price_failures, 0, "cap pseudo test failed for prices");
    assert_eq!(
        vol_failures, 0,
        "cap pseudo test failed for implied vol derivatives"
    );

    // The flat implied volatility reprices the cap.
    let total = model.total_covariance(last);
    for ((start, end), derivative) in &caps {
        let vol = derivative.implied_volatility();
        let (constant, variable): (Real, Real) = (*start..*end)
            .map(|m| {
                (
                    caplet(m, vol * s.rate_times[m].sqrt()),
                    caplet(m, total[(m, m)].sqrt()),
                )
            })
            .fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
        assert!(
            (variable - constant).abs() <= 1e-5,
            "cap {start}..{end}: implied vol {vol} prices {constant} vs {variable}"
        );
    }
}

/// One-factor bumps of every pseudo-root element of size `h`: `bumps[k · factors + f]`.
fn elementary_pseudo_bumps(n: Size, factors: Size, h: Real) -> Vec<Matrix> {
    (0..n)
        .flat_map(|k| {
            (0..factors).map(move |f| {
                let mut m = Matrix::zeros(n, factors);
                m[(k, f)] = h;
                m
            })
        })
        .collect()
}

/// Combines all-elements Jacobians into directional ones: `b4[(bump, rate)]`. As in
/// QuantLib, the first alive rate is looked up by bump index.
fn compose_all_elements(bumps: &[Matrix], global_b: &[Matrix], alive: &[Size], b4: &mut Matrix) {
    let n = b4.columns();
    for (i1, bump) in bumps.iter().enumerate() {
        for j1 in 0..n {
            b4[(i1, j1)] = if j1 < alive[i1] {
                0.0
            } else {
                (alive[i1]..n)
                    .flat_map(|k1| (0..bump.columns()).map(move |f1| (k1, f1)))
                    .map(|(k1, f1)| bump[(k1, f1)] * global_b[j1][(k1, f1)])
                    .sum()
            };
        }
    }
}

/// Entries where the analytic Jacobian `b / h` differs from the central difference of
/// the up and down revaluations by more than `multiplier · h²`.
fn count_jacobian_failures(
    b: &Matrix,
    up: &Matrix,
    down: &Matrix,
    h: Real,
    multiplier: Real,
) -> Size {
    let mut failures = 0;
    for j in 0..b.rows() {
        for k in 0..b.columns() {
            let numerical = (up[(j, k)] - down[(j, k)]) / (2.0 * h);
            if ((b[(j, k)] / h - numerical) / (h * h)).abs() > multiplier {
                failures += 1;
            }
        }
    }
    failures
}

#[test]
fn pathwise_vegas_rate_pseudo_root_jacobian() {
    let (s, evolution) = vegas_setup();
    let (n, steps) = (evolution.number_of_rates(), evolution.number_of_steps());
    let factors = 1;
    let h = 1e-6;
    let multiplier = 50.0;
    let pseudo_bumps = elementary_pseudo_bumps(n, factors, h);
    let pseudo_bumps_down = elementary_pseudo_bumps(n, factors, -h);
    let model = abcd_model(&s, &evolution, factors);
    let numeraires = money_market_measure(&evolution);
    let alive = evolution.first_alive_rate();
    let taus = evolution.rate_taus();
    let d = model.displacements();
    let (mut testees, mut testees2, mut testers, mut testers_down) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for l in 0..steps {
        let a = model.pseudo_root(l);
        let (al, nl) = (alive[l], numeraires[l]);
        testees.push(RatePseudoRootJacobian::new(a, al, nl, taus, &pseudo_bumps, d).unwrap());
        testees2.push(RatePseudoRootJacobianAllElements::new(a, al, nl, taus, d).unwrap());
        testers
            .push(RatePseudoRootJacobianNumerical::new(a, al, nl, taus, &pseudo_bumps, d).unwrap());
        testers_down.push(
            RatePseudoRootJacobianNumerical::new(a, al, nl, taus, &pseudo_bumps_down, d).unwrap(),
        );
    }
    let factory = MtBrownianGeneratorFactory::new(SEED);
    let mut generator = factory.create(factors, steps).unwrap();
    let mut evolver = LogNormalFwdRateEvolver::new(
        LogNormalScheme::Euler,
        Arc::clone(&model),
        &factory,
        numeraires.clone(),
        0,
    )
    .unwrap();
    let mut product = MultiStepOptionlets::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        vec![Arc::new(PlainVanillaPayoff::new(OptionType::Call, 0.0)) as Arc<dyn Payoff>; n],
    )
    .unwrap();
    let mut sizes = vec![0; product.number_of_products()];
    let mut flows = vec![
        vec![
            MarketModelCashFlow::default();
            product.max_number_of_cash_flows_per_product_per_step()
        ];
        product.number_of_products()
    ];
    let bumps = pseudo_bumps.len();
    let [mut b, mut b2, mut b3, mut b4] = std::array::from_fn(|_| Matrix::zeros(bumps, n));
    let mut global_b = vec![Matrix::zeros(n, factors); steps];
    let mut one_step_dfs = vec![1.0; n + 1];
    let mut gaussians = vec![0.0; factors];
    let (mut failures, mut failures2) = (0, 0);
    // Exact path by path, so ten paths are a strict test.
    for _ in 0..10 {
        evolver.start_new_path().unwrap();
        product.reset();
        generator.next_path().unwrap();
        let mut new_rates = model.initial_rates().to_vec();
        for step in 0.. {
            let old_rates = new_rates.clone();
            evolver.advance_step().unwrap();
            let done = product.next_time_step(evolver.current_state(), &mut sizes, &mut flows);
            new_rates = evolver.current_state().forward_rates().to_vec();
            for i in 1..=n {
                one_step_dfs[i] = 1.0 / (1.0 + old_rates[i - 1] * taus[i - 1]);
            }
            generator.next_step(&mut gaussians).unwrap();
            let args = (&old_rates, &one_step_dfs, &new_rates, &gaussians);
            testees[step]
                .get_bumps(args.0, args.1, args.2, args.3, &mut b)
                .unwrap();
            testees2[step]
                .get_bumps(args.0, args.1, args.2, args.3, &mut global_b)
                .unwrap();
            testers[step]
                .get_bumps(args.0, args.1, args.2, args.3, &mut b2)
                .unwrap();
            testers_down[step]
                .get_bumps(args.0, args.1, args.2, args.3, &mut b3)
                .unwrap();
            compose_all_elements(&pseudo_bumps, &global_b, alive, &mut b4);
            failures += count_jacobian_failures(&b, &b2, &b3, h, multiplier);
            failures2 += count_jacobian_failures(&b4, &b2, &b3, h, multiplier);
            if done {
                break;
            }
        }
    }
    assert_eq!(failures, 0, "pathwise rate pseudoroot jacobian test fails");
    assert_eq!(
        failures2, 0,
        "pathwise rate pseudoroot jacobian all elements test fails"
    );
}

/// The C++ vega bumps: for each step `l`, a bump of `size` to element `(k, f)` of that
/// step's pseudo-root for every `k ≥ l` on a grid of spacing `increment` and every
/// tested factor, padded with zero bumps so every step has the same count.
fn caplet_vega_bumps(
    evolution: &EvolutionDescription,
    factors: Size,
    factors_to_test: Size,
    size: Real,
) -> Vec<Vec<Matrix>> {
    let (n, steps) = (evolution.number_of_rates(), evolution.number_of_steps());
    let increment = 1 + steps / 3;
    (0..steps)
        .map(|l| {
            let mut bumps = Vec::new();
            for k in (0..n).step_by(increment) {
                for f in 0..factors_to_test {
                    for m in 0..steps {
                        let mut bump = Matrix::zeros(n, factors);
                        if l == m && k >= l {
                            bump[(k, f)] = size;
                        }
                        bumps.push(bump);
                    }
                }
            }
            bumps
        })
        .collect()
}

/// Black caplet prices from `variances`, struck at `strike(r)`.
fn caplet_prices(s: &Setup, strike: impl Fn(Size) -> Rate, variances: &[Real]) -> Vec<Real> {
    variances
        .iter()
        .enumerate()
        .map(|(r, v)| {
            black_formula(
                OptionType::Call,
                strike(r) + s.displacement,
                s.todays_forwards[r],
                v.sqrt(),
                s.todays_discounts[r + 1] * (s.rate_times[r + 1] - s.rate_times[r]),
                0.0,
            )
            .unwrap()
        })
        .collect()
}

/// Finite-size Black caplet vegas for each vega bump: `result[bump][caplet]`.
fn analytic_caplet_vegas(
    s: &Setup,
    model: &dyn MarketModel,
    vega_bumps: &[Vec<Matrix>],
    strike: impl Fn(Size) -> Rate + Copy,
) -> Vec<Vec<Real>> {
    let (n, steps) = (model.number_of_rates(), model.number_of_steps());
    let total = model.total_covariance(steps - 1);
    let base = caplet_prices(
        s,
        strike,
        &(0..n).map(|r| total[(r, r)]).collect::<Vec<_>>(),
    );
    (0..vega_bumps[0].len())
        .map(|b| {
            let mut variances = vec![0.0; n];
            for (step, bumps) in vega_bumps.iter().enumerate() {
                let a = model.pseudo_root(step);
                for (rate, v) in variances.iter_mut().enumerate().skip(step) {
                    *v += (0..model.number_of_factors())
                        .map(|f| (a[(rate, f)] + bumps[b][(rate, f)]).powi(2))
                        .sum::<Real>();
                }
            }
            caplet_prices(s, strike, &variances)
                .iter()
                .zip(&base)
                .map(|(p, q)| p - q)
                .collect()
        })
        .collect()
}

fn euler_evolver(model: &Arc<dyn MarketModel>, numeraires: &[Size]) -> LogNormalFwdRateEvolver {
    LogNormalFwdRateEvolver::new(
        LogNormalScheme::Euler,
        Arc::clone(model),
        &MtBrownianGeneratorFactory::new(SEED),
        numeraires.to_vec(),
        0,
    )
    .unwrap()
}

#[test]
fn pathwise_vegas_caplets() {
    let (s, evolution) = vegas_setup();
    let n = evolution.number_of_rates();
    let factors = 1;
    let vega_bumps = caplet_vega_bumps(&evolution, factors, 1, 1e-2);
    let bumps = vega_bumps[0].len();
    let model = abcd_model(&s, &evolution, factors);
    let numeraires = money_market_measure(&evolution);
    let initial_numeraire_value = s.todays_discounts[numeraires[0]];
    let analytic = analytic_caplet_vegas(&s, model.as_ref(), &vega_bumps, |r| s.todays_forwards[r]);
    let caplet = |deflated: bool| -> Box<dyn MarketModelPathwiseMultiProduct> {
        let (rt, acc, pay, k) = (
            &s.rate_times,
            s.accruals.clone(),
            s.payment_times.clone(),
            s.todays_forwards.clone(),
        );
        if deflated {
            Box::new(MarketModelPathwiseMultiDeflatedCaplet::new(rt, acc, pay, k).unwrap())
        } else {
            Box::new(MarketModelPathwiseMultiCaplet::new(rt, acc, pay, k).unwrap())
        }
    };
    let entries = 1 + n + bumps;
    let mut vega_failures = Vec::new();
    for deflated in [false, true] {
        let (values, errors) = PathwiseVegasAccountingEngine::new(
            euler_evolver(&model, &numeraires),
            caplet(deflated),
            Arc::clone(&model),
            &vega_bumps,
            initial_numeraire_value,
        )
        .unwrap()
        .multiple_path_values(PATHS)
        .unwrap();
        for (b, vegas) in analytic.iter().enumerate() {
            for (i, &expected) in vegas.iter().enumerate() {
                let index = i * entries + n + 1 + b;
                let error = values[index] - expected;
                if error != 0.0 && (error / errors[index]).abs() > 4.5 {
                    vega_failures.push((deflated, i, b, error / errors[index]));
                }
            }
        }

        // The delta-only engine sees the same paths.
        let mut stats = SequenceStatisticsInc::new(n * (n + 1));
        PathwiseAccountingEngine::new(
            euler_evolver(&model, &numeraires),
            caplet(deflated),
            Arc::clone(&model),
            initial_numeraire_value,
        )
        .unwrap()
        .multiple_path_values(&mut stats, PATHS)
        .unwrap();
        let (values2, errors2) = (stats.mean().unwrap(), stats.error_estimate().unwrap());
        for i in 0..n {
            let price = values[i * entries];
            assert!(
                (values2[i] - price).abs() <= 5.0 * errors2[i],
                "deflated {deflated}, product {i}: vega-engine price {price} vs {}",
                values2[i]
            );
            for j in 0..n {
                let (delta, delta2) = (values[i * entries + 1 + j], values2[(i + 1) * n + j]);
                assert!(
                    (delta2 - delta).abs() <= 5.0 * errors2[(i + 1) * n + j],
                    "deflated {deflated}, product {i}, rate {j}: delta {delta} vs {delta2}"
                );
            }
        }
    }
    assert!(
        vega_failures.is_empty(),
        "caplet vega failures: {vega_failures:?}"
    );
}

#[test]
fn pathwise_vegas_caps() {
    let (s, evolution) = vegas_setup();
    let n = evolution.number_of_rates();
    let factors = 1;
    let vega_bumps = caplet_vega_bumps(&evolution, factors, 1, 1e-2);
    let bumps = vega_bumps[0].len();
    let cap_strike = s.todays_forwards[0];
    let caps: Vec<(Size, Size)> = (0..)
        .step_by(3)
        .take_while(|i| i + 2 < n)
        .map(|i| (i + 2, i + 3))
        .collect();
    let product = MarketModelPathwiseMultiDeflatedCap::new(
        &s.rate_times,
        s.accruals.clone(),
        s.payment_times.clone(),
        cap_strike,
        caps.clone(),
    )
    .unwrap();
    let model = abcd_model(&s, &evolution, factors);
    let numeraires = money_market_measure(&evolution);
    let initial_numeraire_value = s.todays_discounts[numeraires[0]];
    let (values2, _) = PathwiseVegasOuterAccountingEngine::new(
        euler_evolver(&model, &numeraires),
        product.boxed_clone(),
        Arc::clone(&model),
        vega_bumps.clone(),
        initial_numeraire_value,
    )
    .unwrap()
    .multiple_path_values(PATHS)
    .unwrap();
    let (values, errors) = PathwiseVegasAccountingEngine::new(
        euler_evolver(&model, &numeraires),
        product.boxed_clone(),
        Arc::clone(&model),
        &vega_bumps,
        initial_numeraire_value,
    )
    .unwrap()
    .multiple_path_values(PATHS)
    .unwrap();
    let mismatches = values
        .iter()
        .zip(&values2)
        .filter(|(a, b)| (*a - *b).abs() > 1e-8)
        .count();
    assert_eq!(
        mismatches,
        0,
        "vegas and outer vegas engines disagree on {mismatches} of {} entries",
        values.len()
    );

    let caplet_vegas = analytic_caplet_vegas(&s, model.as_ref(), &vega_bumps, |_| cap_strike);
    let entries = 1 + n + bumps;
    let mut failures = Vec::new();
    for (b, vegas) in caplet_vegas.iter().enumerate() {
        for (c, &(start, end)) in caps.iter().enumerate() {
            let expected: Real = vegas[start..end].iter().sum();
            let index = c * entries + n + 1 + b;
            let error = values[index] - expected;
            if error != 0.0 && (error / errors[index]).abs() > 4.0 {
                failures.push((c, b, error / errors[index]));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "caps pathwise vega failures: {failures:?}"
    );
}

// testPathwiseMarketVegas is split into one Rust test per check block of the C++ case.

/// The C++ `testPathwiseMarketVegas` instruments: every coterminal swaption and
/// three-caplet caps at the first forward.
struct MarketVegasSetup {
    s: Setup,
    cs: LmmCurveState,
    evolution: EvolutionDescription,
    swaptions: Vec<VegaSwaption>,
    caps: Vec<VegaCap>,
}

impl MarketVegasSetup {
    fn new() -> Self {
        let s = Setup::new();
        let n = s.n();
        let mut cs = LmmCurveState::new(s.rate_times.clone()).unwrap();
        cs.set_on_forward_rates(&s.todays_forwards).unwrap();
        let evolution = EvolutionDescription::with_evolution_times(
            s.rate_times.clone(),
            s.rate_times[..n].to_vec(),
        )
        .unwrap();
        let swaptions = (0..n)
            .map(|i| VegaSwaption {
                start_index: i,
                end_index: n,
            })
            .collect();
        let caps = (0..)
            .step_by(3)
            .take_while(|i| i + 2 < n)
            .map(|i| VegaCap {
                start_index: i,
                end_index: i + 3,
                strike: s.todays_forwards[0],
            })
            .collect();
        Self {
            s,
            cs,
            evolution,
            swaptions,
            caps,
        }
    }

    fn model(&self, factors: Size) -> Arc<dyn MarketModel> {
        abcd_model(&self.s, &self.evolution, factors)
    }

    fn coterminal_strikes(&self) -> Vec<Rate> {
        self.cs.coterminal_swap_rates().to_vec()
    }

    /// Orthogonalised one-percent bumps of every instrument, `result[step][bump]`.
    fn bumps(&self, model: &Arc<dyn MarketModel>) -> Vec<Vec<Matrix>> {
        OrthogonalizedBumpFinder::new(
            VegaBumpCollection::new(Arc::clone(model), true),
            &self.swaptions,
            &self.caps,
            50.0,
            1e-6,
        )
        .unwrap()
        .vega_bumps()
    }

    fn caps_product(&self) -> MarketModelPathwiseMultiDeflatedCap {
        MarketModelPathwiseMultiDeflatedCap::new(
            &self.s.rate_times,
            self.s.accruals.clone(),
            self.s.payment_times.clone(),
            self.caps[0].strike,
            self.caps
                .iter()
                .map(|c| (c.start_index, c.end_index))
                .collect(),
        )
        .unwrap()
    }
}

/// Directional derivative of a volatility along each bump: `Σ bump · ∂vol/∂pseudo`.
fn vol_change_along_bumps(bumps: &[Vec<Matrix>], derivative: impl Fn(Size) -> Matrix) -> Vec<Real> {
    (0..bumps[0].len())
        .map(|j| {
            bumps
                .iter()
                .enumerate()
                .map(|(k, step_bumps)| {
                    let d = derivative(k);
                    let b = &step_bumps[j];
                    (0..b.rows())
                        .flat_map(|l| (0..b.columns()).map(move |m| (l, m)))
                        .map(|(l, m)| b[(l, m)] * d[(l, m)])
                        .sum::<Real>()
                })
                .sum()
        })
        .collect()
}

#[test]
fn pathwise_market_vegas_bumps_hit_one_instrument() {
    let m = MarketVegasSetup::new();
    let model = m.model(1);
    let bumps = m.bumps(&model);
    let instruments = m.swaptions.len() + m.caps.len();
    assert_eq!(
        bumps[0].len(),
        instruments,
        "every instrument should keep its bump"
    );
    let mut rows: Vec<Vec<Real>> = m
        .swaptions
        .iter()
        .map(|sw| {
            let d = SwaptionPseudoDerivative::new(model.as_ref(), sw.start_index, sw.end_index)
                .unwrap();
            vol_change_along_bumps(&bumps, |k| d.volatility_derivative(k).clone())
        })
        .collect();
    rows.extend(m.caps.iter().map(|c| {
        let d =
            CapPseudoDerivative::new(model.as_ref(), c.strike, c.start_index, c.end_index, 0.95)
                .unwrap();
        vol_change_along_bumps(&bumps, |k| d.volatility_derivative(k).clone())
    }));
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            let expected = if i == j { 0.01 } else { 0.0 };
            assert!(
                (v - expected).abs() <= 1e-8,
                "instrument {i}, bump {j}: volatility moves by {v}, expected {expected}"
            );
        }
    }
}

#[test]
fn pathwise_market_vegas_swaption_derivatives() {
    let m = MarketVegasSetup::new();
    let n = m.s.n();
    let mut analytic = MarketModelPathwiseCoterminalSwaptionsDeflated::new(
        &m.s.rate_times,
        m.coterminal_strikes(),
    )
    .unwrap();
    let mut numerical = MarketModelPathwiseCoterminalSwaptionsNumericalDeflated::new(
        &m.s.rate_times,
        m.coterminal_strikes(),
        1e-6,
    )
    .unwrap();
    let model = m.model(1);
    let numeraires = analytic.suggested_numeraires();
    let (mut evolver1, mut evolver2) = (
        euler_evolver(&model, &numeraires),
        euler_evolver(&model, &numeraires),
    );
    let flow = PathwiseCashFlow {
        time_index: 0,
        amount: vec![0.0; n + 1],
    };
    let (mut sizes1, mut sizes2) = (vec![0; n], vec![0; n]);
    let (mut flows1, mut flows2) = (vec![vec![flow.clone()]; n], vec![vec![flow]; n]);
    for _ in 0..10 {
        evolver1.start_new_path().unwrap();
        analytic.reset();
        evolver2.start_new_path().unwrap();
        numerical.reset();
        loop {
            evolver1.advance_step().unwrap();
            let done = analytic.next_time_step(evolver1.current_state(), &mut sizes1, &mut flows1);
            evolver2.advance_step().unwrap();
            let done2 =
                numerical.next_time_step(evolver2.current_state(), &mut sizes2, &mut flows2);
            assert_eq!(done, done2, "swaptions disagree on termination");
            assert_eq!(
                sizes1, sizes2,
                "swaptions disagree on the number of cash flows"
            );
            for (p, &size) in sizes1.iter().enumerate() {
                for cf in 0..size {
                    for (rate, (a, b)) in flows1[p][cf]
                        .amount
                        .iter()
                        .zip(&flows2[p][cf].amount)
                        .enumerate()
                    {
                        assert!(
                            (a - b).abs() <= 1e-6,
                            "product {p}, entry {rate}: analytic {a} vs numerical {b}"
                        );
                    }
                }
            }
            if done {
                break;
            }
        }
    }
}

/// Checks Monte Carlo vegas against analytic ones: `diagonal[i]` is the expected vega of
/// product `i` to bump `i + offset`, all other vegas are zero.
fn check_market_vegas(
    values: &[Real],
    errors: &[Real],
    n: Size,
    bumps: Size,
    offset: Size,
    diagonal: &[Real],
) {
    let entries = 1 + n + bumps;
    for (i, &expected) in diagonal.iter().enumerate() {
        for j in 0..bumps {
            let index = i * entries + n + 1 + j;
            // QuantLib adds 1e-6 so tiny standard errors are not penalised.
            let (target, threshold) = if j == i + offset {
                (expected, 4.0)
            } else {
                (0.0, 3.5)
            };
            let error_in_sds = (values[index] - target) / (errors[index] + 1e-6);
            assert!(
                error_in_sds.abs() <= threshold,
                "product {i}, bump {j}: vega {} +- {} vs {target} ({error_in_sds:.2} s.e.)",
                values[index],
                errors[index]
            );
        }
    }
}

#[test]
fn pathwise_market_vegas_swaptions() {
    let m = MarketVegasSetup::new();
    let n = m.s.n();
    let product = MarketModelPathwiseCoterminalSwaptionsDeflated::new(
        &m.s.rate_times,
        m.coterminal_strikes(),
    )
    .unwrap();
    let model = m.model(1);
    let numeraires = product.suggested_numeraires();
    let initial_numeraire_value = m.s.todays_discounts[numeraires[0]];
    let bumps = m.bumps(&model);
    let (values, errors) = PathwiseVegasAccountingEngine::new(
        euler_evolver(&model, &numeraires),
        product.boxed_clone(),
        Arc::clone(&model),
        &bumps,
        initial_numeraire_value,
    )
    .unwrap()
    .multiple_path_values(PATHS)
    .unwrap();
    let analytic: Vec<Real> = m
        .swaptions
        .iter()
        .map(|sw| {
            let i = sw.start_index;
            let vol = swaption_implied_volatility(model.as_ref(), i, sw.end_index).unwrap();
            let swap_rate = m.cs.coterminal_swap_rates()[i];
            let annuity = m.cs.coterminal_swap_annuity(0, i) * initial_numeraire_value;
            let expiry = m.s.rate_times[i];
            black_formula_vol_derivative(
                swap_rate,
                swap_rate,
                vol * expiry.sqrt(),
                expiry,
                annuity,
                0.0,
            )
            .unwrap()
                * 0.01
        })
        .collect();
    check_market_vegas(&values, &errors, n, bumps[0].len(), 0, &analytic);
}

#[test]
fn pathwise_market_vegas_caps() {
    let m = MarketVegasSetup::new();
    let n = m.s.n();
    let product = m.caps_product();
    let model = m.model(2);
    let numeraires = product.suggested_numeraires();
    let initial_numeraire_value = m.s.todays_discounts[numeraires[0]];
    let bumps = m.bumps(&model);
    let (values, errors) = PathwiseVegasAccountingEngine::new(
        euler_evolver(&model, &numeraires),
        product.boxed_clone(),
        Arc::clone(&model),
        &bumps,
        initial_numeraire_value,
    )
    .unwrap()
    .multiple_path_values(PATHS)
    .unwrap();
    let analytic: Vec<Real> = m
        .caps
        .iter()
        .map(|c| {
            let vol = CapPseudoDerivative::new(
                model.as_ref(),
                c.strike,
                c.start_index,
                c.end_index,
                initial_numeraire_value,
            )
            .unwrap()
            .implied_volatility();
            (c.start_index..c.end_index)
                .map(|j| {
                    let annuity =
                        m.cs.discount_ratio(j + 1, 0) * initial_numeraire_value * m.s.accruals[j];
                    let expiry = m.s.rate_times[j];
                    black_formula_vol_derivative(
                        c.strike,
                        m.cs.forward_rates()[j],
                        vol * expiry.sqrt(),
                        expiry,
                        annuity,
                        0.0,
                    )
                    .unwrap()
                })
                .sum::<Real>()
                * 0.01
        })
        .collect();
    check_market_vegas(
        &values,
        &errors,
        n,
        bumps[0].len(),
        m.swaptions.len(),
        &analytic,
    );
}
