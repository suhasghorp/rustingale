//! Port of `reference/QuantLib/test-suite/swapforwardmappings.cpp`.

mod common;

use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Rate, Real, Size, Time, Volatility};
use rustingale_math::Matrix;
use rustingale_math::statistics::SequenceStatisticsInc;
use rustingale_models::marketmodels::swap_forward_mappings::{
    cm_swap_forward_jacobian, coinitial_swap_forward_jacobian, coterminal_swap_zed_matrix,
    swaption_implied_volatility,
};
use rustingale_models::marketmodels::{
    AccountingEngine, CurveState, FlatVol, LmmCurveState, LogNormalFwdRateEvolver, LogNormalScheme,
    MarketModel, MarketModelMultiProduct, MultiStepSwaption, SobolBrownianGeneratorFactory,
    SobolBrownianOrdering, TimeHomogeneousForwardCorrelation, exponential_correlations,
};
use rustingale_termstructures::black_formula::black_formula;

const MKT_VOLS: [Volatility; 19] = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649, 0.24066384,
    0.24023111, 0.23900189, 0.23726699, 0.23522952, 0.23303022, 0.23076564, 0.22850101, 0.22627951,
    0.22412881, 0.22206569, 0.22009939,
];
const PATHS: usize = 32767;

struct MarketModelData {
    rate_times: Vec<Time>,
    forwards: Vec<Rate>,
    discount_factors: Vec<Real>,
    volatilities: Vec<Volatility>,
    displacements: Vec<Real>,
    nb_rates: Size,
}

impl MarketModelData {
    fn new() -> Self {
        let dates = common::semiannual_dates(9);
        let nb_rates = dates.len() - 2;
        let rate_times = common::simple_times(&dates[1..]);
        let forwards: Vec<Rate> = (0..nb_rates).map(|i| 0.03 + 0.0010 * i as Real).collect();
        let mut discount_factors = vec![1.0; nb_rates + 1];
        for i in 0..nb_rates {
            let accrual = rate_times[i + 1] - rate_times[i];
            discount_factors[i + 1] = discount_factors[i] / (1.0 + forwards[i] * accrual);
        }
        Self {
            volatilities: MKT_VOLS[..nb_rates].to_vec(),
            displacements: vec![0.0; nb_rates],
            discount_factors,
            rate_times,
            forwards,
            nb_rates,
        }
    }
}

/// Central-difference Jacobian of `rate(cs, i)` with respect to each forward.
fn bumped_jacobian(
    data: &MarketModelData,
    cs: &mut LmmCurveState,
    rate: impl Fn(&LmmCurveState, Size) -> Rate,
) -> Matrix {
    const BUMP: Real = 1e-8;
    let n = data.nb_rates;
    let mut jacobian = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut bumped = data.forwards.clone();
            bumped[j] += BUMP;
            cs.set_on_forward_rates(&bumped).unwrap();
            let up = rate(cs, i);
            bumped[j] -= 2.0 * BUMP;
            cs.set_on_forward_rates(&bumped).unwrap();
            let down = rate(cs, i);
            jacobian[(i, j)] = (up - down) / (2.0 * BUMP);
        }
    }
    cs.set_on_forward_rates(&data.forwards).unwrap();
    jacobian
}

fn assert_close(model: &Matrix, bumped: &Matrix, what: &str) {
    const TOL: Real = 1e-5;
    for i in 0..model.rows() {
        for j in 0..model.columns() {
            assert!(
                (model[(i, j)] - bumped[(i, j)]).abs() <= TOL,
                "{what}: rate {i}, sensitivity {j}, formula {} vs bumped {}",
                model[(i, j)],
                bumped[(i, j)]
            );
        }
    }
}

#[test]
fn forward_coinitial_swap_jacobian() {
    let data = MarketModelData::new();
    let mut cs = LmmCurveState::new(data.rate_times.clone()).unwrap();
    cs.set_on_forward_rates(&data.forwards).unwrap();
    let bumped = bumped_jacobian(&data, &mut cs, |cs, i| cs.cm_swap_rate(0, i + 1));
    let model = coinitial_swap_forward_jacobian(&cs);
    assert_close(&model, &bumped, "coinitial");
}

#[test]
fn forward_cm_swap_jacobian() {
    let data = MarketModelData::new();
    let mut cs = LmmCurveState::new(data.rate_times.clone()).unwrap();
    cs.set_on_forward_rates(&data.forwards).unwrap();
    for spanning in 1..data.nb_rates {
        let bumped = bumped_jacobian(&data, &mut cs, |cs, i| cs.cm_swap_rate(i, spanning));
        let model = cm_swap_forward_jacobian(&cs, spanning);
        assert_close(&model, &bumped, &format!("cms spanning {spanning}"));
    }
}

#[test]
fn swaption_implied_volatility_matches_monte_carlo() {
    let data = MarketModelData::new();
    let nb_rates = data.nb_rates;
    let mut cs = LmmCurveState::new(data.rate_times.clone()).unwrap();
    cs.set_on_forward_rates(&data.forwards).unwrap();
    let (long_term_corr, beta, strike) = (0.5, 0.2, 0.03);
    let displacement = data.displacements[0];

    let mut start_index = 1;
    while start_index + 2 < nb_rates {
        let end_index = nb_rates - 2;
        let payoff = Arc::new(PlainVanillaPayoff::new(OptionType::Call, strike));
        let product =
            MultiStepSwaption::new(&data.rate_times, start_index, end_index, payoff).unwrap();
        let evolution = product.evolution().clone();
        // computed (but unused) in the C++ test as well
        let _jacobian = coterminal_swap_zed_matrix(&cs, displacement);

        let correlations =
            exponential_correlations(evolution.rate_times(), long_term_corr, beta, 1.0, 0.0)
                .unwrap();
        let corr =
            TimeHomogeneousForwardCorrelation::new(&correlations, data.rate_times.clone()).unwrap();
        let model: Arc<dyn MarketModel> = Arc::new(
            FlatVol::new(
                &data.volatilities,
                &corr,
                evolution,
                nb_rates,
                cs.forward_rates().to_vec(),
                data.displacements.clone(),
            )
            .unwrap(),
        );
        let factory = SobolBrownianGeneratorFactory::with_ordering(SobolBrownianOrdering::Diagonal);
        let numeraires = vec![nb_rates; nb_rates];
        let evolver = LogNormalFwdRateEvolver::new(
            LogNormalScheme::PredictorCorrector,
            Arc::clone(&model),
            &factory,
            numeraires.clone(),
            0,
        )
        .unwrap();

        let initial_numeraire_value = data.discount_factors[numeraires[0]];
        let mut engine = AccountingEngine::new(
            Box::new(evolver),
            Box::new(product),
            initial_numeraire_value,
        )
        .unwrap();
        let mut stats = SequenceStatisticsInc::new(1);
        engine.multiple_path_values(&mut stats, PATHS).unwrap();
        let result = stats.mean().unwrap()[0];
        let error = stats.error_estimate().unwrap()[0];

        let implied_vol =
            swaption_implied_volatility(model.as_ref(), start_index, end_index).unwrap();
        let swap_rate = cs.cm_swap_rate(start_index, end_index - start_index);
        let swap_annuity = cs.cm_swap_annuity(start_index, start_index, end_index - start_index)
            * data.discount_factors[start_index];
        let expected = black_formula(
            OptionType::Call,
            strike + displacement,
            swap_rate + displacement,
            implied_vol * data.rate_times[start_index].sqrt(),
            swap_annuity,
            0.0,
        )
        .unwrap();

        assert!(
            result > 0.0 && error > 0.0,
            "degenerate simulation: {result} +- {error}"
        );
        let error_in_sds = (expected - result) / error;
        assert!(
            error_in_sds.abs() <= 3.5,
            "start {start_index}: expected {expected}, LMM {result}, stdev {error}, {error_in_sds} sds"
        );
        start_index += 5;
    }
}
