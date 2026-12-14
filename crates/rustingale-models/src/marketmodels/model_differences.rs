//! Comparing market models, and swap-rate pseudo-roots from variances and correlations
//! (`ql/models/marketmodels/marketmodeldifferences.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Result, Size, Volatility, ql_require};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::{SalvagingAlgorithm, pseudo_sqrt};

use super::correlations::PiecewiseConstantCorrelation;
use super::market_model::MarketModel;
use super::piecewise_variance::PiecewiseConstantVariance;

fn check_comparable(model1: &dyn MarketModel, model2: &dyn MarketModel) -> Result<()> {
    ql_require!(
        model1.initial_rates() == model2.initial_rates(),
        "initialRates do not match"
    );
    ql_require!(
        model1.evolution().evolution_times() == model2.evolution().evolution_times(),
        "Evolution times do not match"
    );
    Ok(())
}

/// Volatility of each rate that `model1` has beyond `model2`: the square root of the
/// difference between their variances per year, up to the rate's fixing or the end of the
/// evolution (`QuantLib::rateVolDifferences`).
///
/// It is NaN where `model2` has the larger variance. C++ divides the variance by the
/// `i`-th evolution time, which is the rate's fixing only if there is a step for each
/// rate.
///
/// # Errors
/// Returns an error if the models differ in their rates or evolution times.
pub fn rate_vol_differences(
    model1: &dyn MarketModel,
    model2: &dyn MarketModel,
) -> Result<Vec<Volatility>> {
    check_comparable(model1, model2)?;
    let evolution = model1.evolution();
    let last = evolution.number_of_steps() - 1;
    let (c1, c2) = (model1.total_covariance(last), model2.total_covariance(last));
    Ok((0..model1.number_of_rates())
        .map(|i| {
            let maturity = evolution.rate_times()[i].min(evolution.evolution_times()[last]);
            ((c1[(i, i)] - c2[(i, i)]) / maturity).sqrt()
        })
        .collect())
}

/// Volatility of rate `index` that `model1` has beyond `model2` in each evolution step,
/// as in [`rate_vol_differences`] (`QuantLib::rateInstVolDifferences`).
///
/// # Errors
/// Returns an error if the models differ in their rates or evolution times, or if there
/// is no such rate. C++ checks `index` against the number of steps.
pub fn rate_inst_vol_differences(
    model1: &dyn MarketModel,
    model2: &dyn MarketModel,
    index: Size,
) -> Result<Vec<Volatility>> {
    check_comparable(model1, model2)?;
    ql_require!(
        index < model1.number_of_rates(),
        "rate index {index} for {} rates",
        model1.number_of_rates()
    );
    let mut previous = 0.0;
    Ok(model1
        .evolution()
        .evolution_times()
        .iter()
        .enumerate()
        .map(|(step, &time)| {
            let excess =
                model1.covariance(step)[(index, index)] - model2.covariance(step)[(index, index)];
            let dt = time - previous;
            previous = time;
            (excess / dt).sqrt()
        })
        .collect())
}

/// Pseudo-root of each step of a coterminal swap market model whose swap rate `j` has the
/// variances `variances[j]`, correlated by `correlation`
/// (`QuantLib::coterminalSwapPseudoRoots`).
///
/// The steps end at each rate time but the last. The C++ function can't be called: it is
/// declared with other arguments than it is defined with. It also takes each step's
/// figures from the next one, and the correlation matrix for its own root.
///
/// # Errors
/// Returns an error unless the correlation and all the variances are on the same rate
/// times, with one variance for each rate, or if a correlation matrix has no root.
pub fn coterminal_swap_pseudo_roots(
    correlation: &dyn PiecewiseConstantCorrelation,
    variances: &[Arc<dyn PiecewiseConstantVariance>],
) -> Result<Vec<Matrix>> {
    let n = correlation.number_of_rates();
    let rate_times = correlation.rate_times();
    ql_require!(
        variances.len() == n,
        "{n} variances needed, {} given",
        variances.len()
    );
    ql_require!(
        correlation.times() == &rate_times[..n]
            && variances.iter().all(|v| v.rate_times() == rate_times),
        "correlations and variances on different times"
    );
    (0..n)
        .map(|step| {
            let mut root = pseudo_sqrt(correlation.correlation(step), SalvagingAlgorithm::None)?;
            for (j, variance) in variances.iter().enumerate() {
                let deviation = variance.variance(step)?.sqrt();
                for k in 0..n {
                    root[(j, k)] *= deviation;
                }
            }
            Ok(root)
        })
        .collect()
}
