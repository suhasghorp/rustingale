//! Latent-variable default model with constant recoveries
//! (`ql/experimental/credit/{defaultprobability,constantloss}latentmodel.hpp`).

use rustingale_core::{Probability, Real, Result, Size, ql_require};
use rustingale_time::Date;

use super::basket::{Basket, DefaultCountModel};
use super::conditional_loss_model::ConditionalLossModel;
use crate::math::{Copula, LatentModel};

/// Defaults driven by a [`LatentModel`], with constant recoveries
/// (`QuantLib::ConstantLossModel`, `ConstantLossLatentmodel` and
/// `DefaultLatentModel`).
///
/// A name has defaulted by a date if its latent variable is below the
/// quantile of the probability of it.
#[derive(Debug, Clone)]
pub struct ConstantLossModel<C> {
    latent: LatentModel<C>,
    recoveries: Vec<Real>,
}

impl<C: Copula> ConstantLossModel<C> {
    /// Model with the given variable and recovery rate for each name.
    ///
    /// # Errors
    /// Returns an error if the numbers of variables and recoveries differ or
    /// a recovery is not in `[0, 1]`.
    pub fn new(latent: LatentModel<C>, recoveries: Vec<Real>) -> Result<Self> {
        ql_require!(
            latent.size() == recoveries.len(),
            "{} recovery rates given for {} latent variables",
            recoveries.len(),
            latent.size()
        );
        check_recoveries(&recoveries)?;
        Ok(Self { latent, recoveries })
    }

    /// The correlation of the defaults of the names `i` and `j` of `basket`
    /// by `date` (`defaultCorrelation`).
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket, there is no
    /// such name, a curve cannot be evaluated, or a name is sure to default
    /// or not to.
    pub fn default_correlation(
        &self,
        basket: &Basket,
        date: Date,
        i: Size,
        j: Size,
    ) -> Result<Real> {
        let thresholds = self.default_thresholds(basket, date)?;
        ql_require!(
            i < thresholds.len() && j < thresholds.len(),
            "no names {i} and {j} in a basket of {}",
            thresholds.len()
        );
        if i == j {
            return Ok(1.0);
        }
        let (p_i, p_j) = (
            basket.names()[i].default_probability(date)?,
            basket.names()[j].default_probability(date)?,
        );
        let variance = p_i * (1.0 - p_i) * p_j * (1.0 - p_j);
        ql_require!(variance > 0.0, "default is certain or impossible");
        let joint = self.latent.expected_value(|factors| {
            self.conditional_default_probability(i, thresholds[i], factors)
                * self.conditional_default_probability(j, thresholds[j], factors)
        })?;
        Ok((joint - p_i * p_j) / variance.sqrt())
    }
}

impl<C: Copula> ConditionalLossModel for ConstantLossModel<C> {
    type Copula = C;

    fn latent_model(&self) -> &LatentModel<C> {
        &self.latent
    }

    fn recovery_rates(&self) -> &[Real] {
        &self.recoveries
    }

    fn conditional_recovery(
        &self,
        name: Size,
        _threshold: Option<Real>,
        _factors: &[Real],
    ) -> Real {
        self.recoveries[name]
    }
}

impl<C: Copula> DefaultCountModel for ConstantLossModel<C> {
    /// Integrates over the systemic factors, given which the names are
    /// independent. C++ adds up the probability of each of the `2^size`
    /// combinations of defaults; the recursion over the names used here gives
    /// the same number and takes baskets of any size.
    fn probability_of_at_least(&self, basket: &Basket, n: Size, date: Date) -> Result<Probability> {
        let thresholds = self.default_thresholds(basket, date)?;
        let mut counts = Vec::with_capacity(thresholds.len() + 1);
        self.latent.expected_value(|factors| {
            default_count_probabilities(
                thresholds.iter().enumerate().map(|(name, &threshold)| {
                    self.conditional_default_probability(name, threshold, factors)
                }),
                &mut counts,
            );
            // from the smallest terms
            counts.iter().skip(n).rev().sum()
        })
    }

    fn recoveries(&self) -> &[Real] {
        &self.recoveries
    }
}

/// Fills `counts` with the probabilities of 0, 1, ... defaults among
/// independent names with the given default `probabilities`
/// (`LossDist::probabilityOfNEvents`).
pub(super) fn default_count_probabilities(
    probabilities: impl Iterator<Item = Probability>,
    counts: &mut Vec<Probability>,
) {
    counts.clear();
    counts.push(1.0);
    for p in probabilities {
        counts.push(0.0);
        for k in (1..counts.len()).rev() {
            counts[k] = counts[k] * (1.0 - p) + counts[k - 1] * p;
        }
        counts[0] *= 1.0 - p;
    }
}

/// Checks that the `recoveries` are rates.
pub(super) fn check_recoveries(recoveries: &[Real]) -> Result<()> {
    ql_require!(
        recoveries.iter().all(|r| (0.0..=1.0).contains(r)),
        "recovery rates must be in [0, 1]"
    );
    Ok(())
}
