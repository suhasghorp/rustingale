//! What the loss models need to know of each name given the systemic factors.

use std::fmt::Debug;

use rustingale_core::{Probability, Real, Result, Size};
use rustingale_time::Date;

use super::basket::Basket;
use crate::math::{Copula, LatentModel};

/// Below this a default probability counts as zero and is not inverted, as
/// in C++.
const NEGLIGIBLE_PROBABILITY: Probability = 1.0e-10;

/// Defaults and recoveries of the names of a basket, which are independent
/// given the systemic factors of a [`LatentModel`] (the interface that C++'s
/// loss models expect from their `LLM` template parameter).
///
/// A name has defaulted by a date if its latent variable is below its
/// threshold: the quantile of the probability of it, or `None` if that is
/// negligible.
pub trait ConditionalLossModel: Debug + Send + Sync {
    /// The distributions of the factors.
    type Copula: Copula;

    /// The latent variables, of which the first ones are those of the
    /// defaults.
    fn latent_model(&self) -> &LatentModel<Self::Copula>;

    /// The expected recovery rate of each name on default.
    fn recovery_rates(&self) -> &[Real];

    /// The expected recovery rate of `name` given the `factors` and a default
    /// by the date of the `threshold`.
    fn conditional_recovery(&self, name: Size, threshold: Option<Real>, factors: &[Real]) -> Real;

    /// The thresholds of the names of `basket` at `date`.
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket, a curve cannot
    /// be evaluated or a default is certain.
    fn default_thresholds(&self, basket: &Basket, date: Date) -> Result<Vec<Option<Real>>> {
        basket.check_size(self.recovery_rates().len())?;
        basket
            .default_probabilities(date)?
            .into_iter()
            .enumerate()
            .map(|(name, p)| {
                (p >= NEGLIGIBLE_PROBABILITY)
                    .then(|| {
                        self.latent_model()
                            .copula()
                            .inverse_cumulative_latent(p, name)
                    })
                    .transpose()
            })
            .collect()
    }

    /// The probability that `name` has defaulted by the date of the
    /// `threshold` given the `factors`
    /// (`conditionalDefaultProbabilityInvP`).
    fn conditional_default_probability(
        &self,
        name: Size,
        threshold: Option<Real>,
        factors: &[Real],
    ) -> Probability {
        threshold.map_or(0.0, |y| {
            self.latent_model().conditional_cumulative(name, y, factors)
        })
    }
}
