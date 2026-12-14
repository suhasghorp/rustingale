//! Prices a callable inverse floater in the Libor market model for several levels of the
//! rates: a lower bound by least-squares Monte Carlo, deltas and vegas pathwise, and an
//! upper bound by nested simulation (QuantLib's `MarketModels` example).

use std::sync::Arc;

use rustingale::math::Matrix;
use rustingale::math::randomnumbers::DirectionIntegers;
use rustingale::math::statistics::{SequenceStatisticsInc, Statistics};
use rustingale::methods::montecarlo::generic_longstaff_schwartz_regression;
use rustingale::models::marketmodels::utilities::is_in_subset;
use rustingale::models::marketmodels::{
    AccountingEngine, BrownianGeneratorFactory, CallSpecifiedMultiProduct,
    CallSpecifiedPathwiseMultiProduct, ExerciseAdapter, ExerciseStrategy,
    ExponentialForwardCorrelation, FlatVol, InverseFloaterTerms, LogNormalFwdRateEvolver,
    LogNormalScheme, LongstaffSchwartzExerciseStrategy, MarketModel, MarketModelEvolver,
    MarketModelMultiProduct, MarketModelPathwiseInverseFloater, MtBrownianGeneratorFactory,
    MultiProductComposite, MultiStepInverseFloater, NothingExerciseValue, OrthogonalizedBumpFinder,
    PathwiseVegasOuterAccountingEngine, SobolBrownianGeneratorFactory, SobolBrownianOrdering,
    SwapForwardBasisSystem, UpperBoundEngine, VegaBumpCollection, VegaCap, VegaSwaption,
    collect_node_data, money_market_measure,
};
use rustingale::{Rate, Result};

const NUMBER_RATES: usize = 20;
const ACCRUAL: f64 = 0.5;
const FIRST_TIME: f64 = 0.5;
const STRIKE: f64 = 0.15;
const FIXED_MULTIPLIER: f64 = 2.0;

const SEED: u64 = 12332;
const TRAINING_PATHS: usize = 65536;
const PATHS: usize = 65536;
const VEGA_PATHS: usize = 16384;
const OUTER_PATHS: usize = 256;
const INNER_PATHS: usize = 255;

const INITIAL_NUMERAIRE_VALUE: f64 = 0.95;
const VOLATILITY: f64 = 0.11;
const DISPLACEMENT: f64 = 0.02;
const NUMBER_OF_FACTORS: usize = 5;

/// Changes of the pseudo-roots that move the implied volatility of one coterminal
/// swaption, or caplet, at a time by 1%.
fn vega_bumps(
    factorwise_bumping: bool,
    model: &Arc<dyn MarketModel>,
    do_caps: bool,
) -> Result<Vec<Vec<Matrix>>> {
    let rates = model.number_of_rates();
    let caps: Vec<VegaCap> = if do_caps {
        (0..rates - 1)
            .map(|i| VegaCap {
                start_index: i,
                end_index: i + 1,
                strike: model.initial_rates()[0],
            })
            .collect()
    } else {
        Vec::new()
    };
    let swaptions: Vec<VegaSwaption> = (0..rates)
        .map(|i| VegaSwaption {
            start_index: i,
            end_index: rates,
        })
        .collect();
    let bumps = VegaBumpCollection::new(Arc::clone(model), factorwise_bumping);
    // Discard a bump if it grows by more than 50 times, or if less than 1e-4 is left of
    // it, when it is made independent of the other instruments.
    let finder = OrthogonalizedBumpFinder::new(bumps, &swaptions, &caps, 50.0, 1e-4)?;
    Ok(finder.vega_bumps())
}

fn print_greeks(values: &[f64], errors: &[f64]) {
    println!(" price estimate, {:.6}", values[0]);
    let lines = values.iter().zip(errors).skip(1);
    for (i, (value, error)) in lines.clone().take(NUMBER_RATES).enumerate() {
        // six digits
        let decimals = if value.abs() < 1.0 { 6 } else { 5 };
        println!(" Delta, {i}, {value:.decimals$}, {error:.8}");
    }
    for (i, (value, error)) in lines.skip(NUMBER_RATES).enumerate() {
        println!(" vega, {i}, {value:.10} ,{error}");
    }
    let total_vega: f64 = values[1 + NUMBER_RATES..].iter().sum();
    println!(" total Vega, {total_vega:.8}");
}

fn inverse_floater(rate_level: Rate) -> Result<()> {
    let rate_times: Vec<f64> = (0u32..)
        .take(NUMBER_RATES + 1)
        .map(|i| FIRST_TIME + f64::from(i) * ACCRUAL)
        .collect();
    let terms = InverseFloaterTerms {
        fixed_accruals: vec![ACCRUAL; NUMBER_RATES],
        floating_accruals: vec![ACCRUAL; NUMBER_RATES],
        fixed_strikes: vec![STRIKE; NUMBER_RATES],
        fixed_multipliers: vec![FIXED_MULTIPLIER; NUMBER_RATES],
        floating_spreads: vec![0.0; NUMBER_RATES],
        payment_times: rate_times[1..].to_vec(),
        payer: true,
    };
    let inverse_floater = MultiStepInverseFloater::new(&rate_times, terms.clone())?;

    // It can be called at any rate time except the last one, for nothing.
    let exercise_times = &rate_times[..NUMBER_RATES];
    let evolution = inverse_floater.evolution().clone();
    let mut basis_system = SwapForwardBasisSystem::new(&rate_times, exercise_times)?;
    let mut null_rebate = NothingExerciseValue::new(&rate_times)?;
    let mut control = NothingExerciseValue::new(&rate_times)?;

    println!(" inverse floater ");
    println!(" fixed strikes :  {STRIKE}");
    println!(" number rates :  {NUMBER_RATES}");
    println!("training paths, {TRAINING_PATHS}");
    println!("paths, {PATHS}");
    println!("vega Paths, {VEGA_PATHS}");
    println!(" rate level {rate_level}");

    // A calibration would typically give these.
    let correlations =
        ExponentialForwardCorrelation::new(rate_times.clone(), VOLATILITY, 0.2, 1.0, Vec::new())?;
    let market_model: Arc<dyn MarketModel> = Arc::new(FlatVol::new(
        &[VOLATILITY; NUMBER_RATES],
        &correlations,
        evolution.clone(),
        NUMBER_OF_FACTORS,
        vec![rate_level; NUMBER_RATES],
        vec![DISPLACEMENT; NUMBER_RATES],
    )?);
    let numeraires = money_market_measure(&evolution);
    let evolver = |scheme, factory: &dyn BrownianGeneratorFactory, first_step| {
        LogNormalFwdRateEvolver::new(
            scheme,
            Arc::clone(&market_model),
            factory,
            numeraires.clone(),
            first_step,
        )
    };
    let sobol = SobolBrownianGeneratorFactory::new(
        SobolBrownianOrdering::Diagonal,
        SEED,
        DirectionIntegers::Jaeckel,
    );

    // The exercise strategy, from a first set of paths.
    let mut main_evolver = evolver(LogNormalScheme::PredictorCorrector, &sobol, 0)?;
    let mut collected_data = collect_node_data(
        &mut main_evolver,
        &mut inverse_floater.clone(),
        &mut basis_system,
        &mut null_rebate,
        &mut control,
        TRAINING_PATHS,
    )?;
    let (_, basis_coefficients) = generic_longstaff_schwartz_regression(&mut collected_data)?;
    let exercise_strategy = LongstaffSchwartzExerciseStrategy::new(
        Box::new(basis_system),
        basis_coefficients,
        &evolution,
        numeraires.clone(),
        Box::new(null_rebate.clone()),
        Box::new(control),
    )?;

    // The lower bound: the floater, and the callable one, on the paths that follow.
    let callable = CallSpecifiedMultiProduct::new(
        Box::new(inverse_floater.clone()),
        exercise_strategy.boxed_clone(),
        Box::new(ExerciseAdapter::new(Box::new(null_rebate.clone()))),
    )?;
    let mut all_products = MultiProductComposite::builder();
    all_products
        .add(Box::new(inverse_floater.clone()), 1.0)?
        .add(Box::new(callable), 1.0)?;
    let mut stats = SequenceStatisticsInc::new(2);
    AccountingEngine::new(
        Box::new(main_evolver),
        Box::new(all_products.finalize()?),
        INITIAL_NUMERAIRE_VALUE,
    )?
    .multiple_path_values(&mut stats, PATHS)?;
    for mean in stats.mean()? {
        println!("{mean:.7}");
    }

    // Deltas and vegas, for each choice of bumps.
    for (do_caps, factorwise_bumping) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let callable = CallSpecifiedPathwiseMultiProduct::without_rebate(
            Box::new(MarketModelPathwiseInverseFloater::new(
                &rate_times,
                terms.clone(),
            )?),
            exercise_strategy.boxed_clone(),
        )?;
        let (values, errors) = PathwiseVegasOuterAccountingEngine::new(
            evolver(LogNormalScheme::Euler, &sobol, 0)?,
            Box::new(callable),
            Arc::clone(&market_model),
            vega_bumps(factorwise_bumping, &market_model, do_caps)?,
            INITIAL_NUMERAIRE_VALUE,
        )?
        .multiple_path_values(VEGA_PATHS)?;
        println!("vega output ");
        println!(" factorwise bumping {}", u8::from(factorwise_bumping));
        println!(" doCaps {}", u8::from(do_caps));
        print_greeks(&values, &errors);
    }

    // The upper bound.
    let mersenne = MtBrownianGeneratorFactory::new(SEED + 142);
    let is_exercise_time = is_in_subset(
        evolution.evolution_times(),
        &exercise_strategy.exercise_times(),
    )?;
    let mut inner_evolvers: Vec<Box<dyn MarketModelEvolver>> = Vec::new();
    for step in (0..is_exercise_time.len()).filter(|&step| is_exercise_time[step]) {
        inner_evolvers.push(Box::new(evolver(
            LogNormalScheme::PredictorCorrector,
            &mersenne,
            step,
        )?));
    }
    let mut upper_stats = Statistics::new();
    UpperBoundEngine::new(
        Box::new(evolver(LogNormalScheme::PredictorCorrector, &mersenne, 0)?),
        inner_evolvers,
        &inverse_floater,
        &null_rebate,
        &inverse_floater,
        &null_rebate,
        &exercise_strategy,
        INITIAL_NUMERAIRE_VALUE,
    )?
    .multiple_path_values(&mut upper_stats, OUTER_PATHS, INNER_PATHS)?;
    println!(
        " Upper - lower is, {:.8}, with standard error {:.10}",
        upper_stats.mean()?,
        upper_stats.error_estimate()?
    );
    Ok(())
}

fn main() -> Result<()> {
    for rate_level in [0.05, 0.06, 0.07, 0.08, 0.09] {
        inverse_floater(rate_level)?;
    }
    Ok(())
}
