//! Port of `test-suite/marketmodel_cms.cpp`: exact repricing of multi-step
//! coterminal swaps and swaptions in a displaced-lognormal constant-maturity swap
//! market model evolved with `LogNormalSwapRatePc::constant_maturity` (`LogNormalCmSwapRatePc`).
//!
//! The C++ `makeMarketModel` also builds a legacy `LmExtLinearExponentialVolModel`
//! and `LmLinearExponentialCorrelationModel`, but only for a commented-out
//! calibrated model; they are never used and are left out here.

mod common;

use std::sync::Arc;

use rustingale_core::{
    OptionType, PlainVanillaPayoff, Rate, Real, Result, Size, Spread, StrikedTypePayoff, Time,
    Volatility,
};
use rustingale_math::randomnumbers::DirectionIntegers;
use rustingale_math::statistics::SequenceStatisticsInc;
use rustingale_models::marketmodels::{
    AbcdVol, AccountingEngine, CurveState, EvolutionDescription, FlatVol, LmmCurveState,
    LogNormalSwapRatePc, MarketModel, MarketModelEvolver, MarketModelMultiProduct,
    MultiProductCompositeBuilder, MultiStepCoterminalSwaps, MultiStepCoterminalSwaptions,
    SobolBrownianGeneratorFactory, SobolBrownianOrdering, TimeHomogeneousForwardCorrelation,
    check_compatibility, exponential_correlations, is_in_money_market_measure,
    is_in_terminal_measure, money_market_measure, terminal_measure,
};
use rustingale_termstructures::black_formula::black_formula;

const SEED: u64 = 42;
const PATHS: Size = 32767;
const DISPLACEMENT: Spread = 0.02;
const LONG_TERM_CORRELATION: Real = 0.5;
const BETA: Real = 0.2;
const FIXED_RATE: Rate = 0.04;

const MKT_VOLS: [Volatility; 19] = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649, 0.24066384,
    0.24023111, 0.23900189, 0.23726699, 0.23522952, 0.23303022, 0.23076564, 0.22850101, 0.22627951,
    0.22412881, 0.22206569, 0.22009939,
];

/// Global data built by `setup()` in the C++ test.
struct Setup {
    rate_times: Vec<Time>,
    accruals: Vec<Real>,
    todays_forwards: Vec<Rate>,
    /// CMS rates spanning every remaining period, i.e. the coterminal swap rates.
    todays_cm_swap_rates: Vec<Rate>,
    todays_discounts: Vec<Real>,
    /// Displaced-lognormal volatilities of the CMS rates.
    volatilities: Vec<Volatility>,
    /// Number of forwards each CMS rate spans (all of them, until
    /// `ConstantMaturitySwap` is ready in C++).
    spanning_forwards: Size,
}

impl Setup {
    fn new() -> Result<Self> {
        let dates = common::semiannual_dates(10);
        let rate_times = common::simple_times(&dates[1..]);
        let accruals: Vec<Real> = rate_times.windows(2).map(|w| w[1] - w[0]).collect();
        let n = accruals.len();
        let todays_forwards: Vec<Rate> = (0..n).map(|i| 0.03 + 0.0010 * i as Real).collect();

        let spanning_forwards = n;
        let todays_cm_swap_rates = lmm_curve_state(&rate_times, &todays_forwards)?
            .cm_swap_rates(spanning_forwards)
            .into_owned();

        let mut todays_discounts = vec![0.95; rate_times.len()];
        for i in 1..rate_times.len() {
            todays_discounts[i] =
                todays_discounts[i - 1] / (1.0 + todays_forwards[i - 1] * accruals[i - 1]);
        }

        let volatilities = todays_cm_swap_rates
            .iter()
            .zip(MKT_VOLS)
            .map(|(r, vol)| r * vol / (r + DISPLACEMENT))
            .collect();

        Ok(Self {
            rate_times,
            accruals,
            todays_forwards,
            todays_cm_swap_rates,
            todays_discounts,
            volatilities,
            spanning_forwards,
        })
    }

    fn n(&self) -> Size {
        self.todays_forwards.len()
    }
}

fn lmm_curve_state(rate_times: &[Time], forwards: &[Rate]) -> Result<LmmCurveState> {
    let mut cs = LmmCurveState::new(rate_times.to_vec())?;
    cs.set_on_forward_rates(forwards)?;
    Ok(cs)
}

#[derive(Debug, Clone, Copy)]
enum MarketModelType {
    ExponentialCorrelationFlatVolatility,
    ExponentialCorrelationAbcdVolatility,
}

/// C++ `makeMarketModel` without its (zero) rate and volatility bumps: the model's
/// initial rates are today's CMS rates.
fn make_market_model(
    s: &Setup,
    evolution: &EvolutionDescription,
    factors: Size,
    kind: MarketModelType,
) -> Result<Arc<dyn MarketModel>> {
    let correlations = exponential_correlations(
        evolution.rate_times(),
        LONG_TERM_CORRELATION,
        BETA,
        1.0,
        0.0,
    )?;
    let corr =
        TimeHomogeneousForwardCorrelation::new(&correlations, evolution.rate_times().to_vec())?;
    let rates = s.todays_cm_swap_rates.clone();
    let displacements = vec![DISPLACEMENT; rates.len()];
    Ok(match kind {
        MarketModelType::ExponentialCorrelationFlatVolatility => Arc::new(FlatVol::new(
            &s.volatilities,
            &corr,
            evolution.clone(),
            factors,
            rates,
            displacements,
        )?),
        MarketModelType::ExponentialCorrelationAbcdVolatility => Arc::new(AbcdVol::new(
            0.0,
            0.0,
            1.0,
            1.0,
            &s.volatilities,
            &corr,
            evolution.clone(),
            factors,
            rates,
            displacements,
        )?),
    })
}

#[derive(Debug, Clone, Copy)]
enum MeasureType {
    Terminal,
    MoneyMarket,
}

fn make_measure(product: &dyn MarketModelMultiProduct, measure: MeasureType) -> Result<Vec<Size>> {
    let evolution = product.evolution();
    let result = match measure {
        MeasureType::Terminal => {
            let r = terminal_measure(evolution);
            assert!(
                is_in_terminal_measure(evolution, &r),
                "failure in verifying Terminal measure"
            );
            r
        }
        MeasureType::MoneyMarket => {
            let r = money_market_measure(evolution);
            assert!(
                is_in_money_market_measure(evolution, &r),
                "failure in verifying MoneyMarket measure"
            );
            r
        }
    };
    check_compatibility(evolution, &result)?;
    Ok(result)
}

fn simulate(
    s: &Setup,
    evolver: Box<dyn MarketModelEvolver>,
    product: &dyn MarketModelMultiProduct,
) -> Result<SequenceStatisticsInc> {
    let initial_numeraire_value = s.todays_discounts[evolver.numeraires()[0]];
    let mut engine =
        AccountingEngine::new(evolver, product.boxed_clone(), initial_numeraire_value)?;
    let mut stats = SequenceStatisticsInc::new(product.number_of_products());
    engine.multiple_path_values(&mut stats, PATHS)?;
    Ok(stats)
}

/// C++ `checkCMSAndSwaptions`: swap NPVs within 0.5 standard errors of
/// `annuity · (S − K)`, swaptions within 2 standard errors of Black on the displaced
/// CMS rate.
fn check_cms_and_swaptions(s: &Setup, stats: &SequenceStatisticsInc, config: &str) -> Result<()> {
    let results = stats.mean()?;
    let errors = stats.error_estimate()?;
    let n = s.n();
    let cs = lmm_curve_state(&s.rate_times, &s.todays_forwards)?;
    let annuity = |i: Size| cs.cm_swap_annuity(i, i, s.spanning_forwards) * s.todays_discounts[i];

    for i in 0..n {
        let expected = annuity(i) * (s.todays_cm_swap_rates[i] - FIXED_RATE);
        let discrepancy = (results[i] - expected) / errors[i];
        assert!(
            discrepancy.abs() <= 0.5,
            "{config}: CMS swap {i} NPV {} ± {}, expected {expected}: {discrepancy} standard errors",
            results[i],
            errors[i]
        );
    }

    for i in 0..n {
        let expected = black_formula(
            OptionType::Call,
            FIXED_RATE + DISPLACEMENT,
            s.todays_cm_swap_rates[i] + DISPLACEMENT,
            s.volatilities[i] * s.rate_times[i].sqrt(),
            annuity(i),
            0.0,
        )?;
        let discrepancy = (results[n + i] - expected) / errors[n + i];
        assert!(
            discrepancy.abs() <= 2.0,
            "{config}: swaption {i} NPV {} ± {}, expected {expected}: {discrepancy} standard errors",
            results[n + i],
            errors[n + i]
        );
    }
    Ok(())
}

#[test]
fn test_multi_step_cm_swaps_and_swaptions() -> Result<()> {
    let s = Setup::new()?;

    let payment_times = s.rate_times[1..].to_vec();
    let swaps = MultiStepCoterminalSwaps::new(
        &s.rate_times,
        s.accruals.clone(),
        s.accruals.clone(),
        payment_times,
        FIXED_RATE,
    )?;
    let swaption_payment_times = s.rate_times[..s.rate_times.len() - 1].to_vec();
    let payoffs: Vec<Arc<dyn StrikedTypePayoff>> = (0..s.n())
        .map(|_| {
            Arc::new(PlainVanillaPayoff::new(OptionType::Call, FIXED_RATE))
                as Arc<dyn StrikedTypePayoff>
        })
        .collect();
    let swaptions =
        MultiStepCoterminalSwaptions::new(&s.rate_times, swaption_payment_times, payoffs)?;

    let mut builder = MultiProductCompositeBuilder::new();
    builder.add(Box::new(swaps), 1.0)?;
    builder.add(Box::new(swaptions), 1.0)?;
    let product = builder.finalize()?;
    let evolution = product.evolution().clone();

    let factors = s.n();
    for kind in [
        MarketModelType::ExponentialCorrelationFlatVolatility,
        MarketModelType::ExponentialCorrelationAbcdVolatility,
    ] {
        for measure in [MeasureType::Terminal, MeasureType::MoneyMarket] {
            let numeraires = make_measure(&product, measure)?;
            let model = make_market_model(&s, &evolution, factors, kind)?;

            // The C++ test's only evolver is skipped outside the terminal measure
            // (`stop = 1`), so the money-market measure is built and verified but
            // never simulated.
            if !is_in_terminal_measure(&evolution, &numeraires) {
                continue;
            }
            let factory = SobolBrownianGeneratorFactory::new(
                SobolBrownianOrdering::Diagonal,
                SEED,
                DirectionIntegers::Jaeckel,
            );
            let evolver = LogNormalSwapRatePc::constant_maturity(
                s.spanning_forwards,
                model,
                &factory,
                numeraires,
                0,
            )?;
            let stats = simulate(&s, Box::new(evolver), &product)?;
            let config = format!("{kind:?}, {factors} (full) factors, {measure:?}, Pc");
            check_cms_and_swaptions(&s, &stats, &config)?;
        }
    }
    Ok(())
}

#[test]
fn cms_market_model_types_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<LogNormalSwapRatePc>();
    assert_send::<MultiStepCoterminalSwaps>();
}
