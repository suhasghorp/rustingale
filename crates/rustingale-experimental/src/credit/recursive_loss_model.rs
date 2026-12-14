//! Recursive loss distribution
//! (`ql/experimental/credit/recursivelossmodel.hpp`).

use std::sync::Arc;

use rustingale_core::{Probability, Real, Result, Size, ql_require};
use rustingale_time::Date;

use super::basket::{Basket, TrancheLossModel};
use super::conditional_loss_model::ConditionalLossModel;
use super::constant_loss_model::ConstantLossModel;
use super::loss_distribution::LossDistribution;
use super::loss_distribution_model::LossDistributionModel;
use crate::math::Copula;

/// Losses of a portfolio whose names lose whole numbers of a common unit on
/// default, adding the names one by one
/// (`QuantLib::RecursiveLossModel`).
///
/// The unit is the smallest of the losses given default divided by a number
/// of buckets, and the others are rounded to multiples of it: the more
/// buckets, the more accurate and the slower. See L. Andersen, J. Sidenius
/// and S. Basu, "All your hedges in one basket", Risk (November 2003),
/// 67-72.
#[derive(Debug, Clone)]
pub struct RecursiveLossModel<C> {
    model: Arc<ConstantLossModel<C>>,
    buckets: Size,
}

/// The losses given default, in units.
struct Units {
    size: Real,
    /// Of each name.
    losses: Vec<Size>,
}

impl Units {
    /// The number of losses from zero to that of all the names.
    fn count(&self) -> Size {
        self.losses.iter().sum::<Size>() + 1
    }
}

impl<C: Copula> RecursiveLossModel<C> {
    /// Losses of the defaults given by `model`, with the smallest loss given
    /// default split in a number of `buckets` (1 in C++ by default).
    ///
    /// # Errors
    /// Returns an error if there are no buckets.
    pub fn new(model: Arc<ConstantLossModel<C>>, buckets: Size) -> Result<Self> {
        ql_require!(buckets > 0, "no loss buckets");
        Ok(Self { model, buckets })
    }

    fn units(&self, basket: &Basket) -> Units {
        let losses: Vec<_> = basket
            .names()
            .iter()
            .zip(self.model.recovery_rates())
            .map(|(name, recovery)| name.notional() * (1.0 - recovery))
            .collect();
        let smallest = losses
            .iter()
            .copied()
            .filter(|&loss| loss > 0.0)
            .fold(Real::INFINITY, Real::min);
        if smallest.is_infinite() {
            return Units {
                size: 0.0,
                losses: vec![0; losses.len()],
            };
        }
        let size = smallest / self.buckets as Real;
        Units {
            size,
            losses: losses
                .iter()
                .map(|loss| (loss / size).round() as Size)
                .collect(),
        }
    }

    /// Fills `distribution` with the probability of losing each number of
    /// units given the factors (`conditionalLossProb`).
    fn conditional_distribution(
        &self,
        units: &Units,
        thresholds: &[Option<Real>],
        factors: &[Real],
        distribution: &mut [Probability],
    ) {
        distribution.fill(0.0);
        distribution[0] = 1.0;
        let mut largest = 0;
        for (name, (&loss, &threshold)) in units.losses.iter().zip(thresholds).enumerate() {
            if loss == 0 {
                continue;
            }
            let p = self
                .model
                .conditional_default_probability(name, threshold, factors);
            largest += loss;
            for k in (0..=largest).rev() {
                let defaulted = if k >= loss {
                    distribution[k - loss]
                } else {
                    0.0
                };
                distribution[k] = distribution[k] * (1.0 - p) + defaulted * p;
            }
        }
    }
}

impl<C: Copula> TrancheLossModel for RecursiveLossModel<C> {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        let thresholds = self.model.default_thresholds(basket, date)?;
        let units = self.units(basket);
        let mut distribution = vec![0.0; units.count()];
        self.model.latent_model().expected_value(|factors| {
            self.conditional_distribution(&units, &thresholds, factors, &mut distribution);
            distribution
                .iter()
                .enumerate()
                .map(|(loss, p)| p * basket.tranche_loss(loss as Real * units.size))
                .sum()
        })
    }
}

impl<C: Copula> LossDistributionModel for RecursiveLossModel<C> {
    fn loss_distribution(&self, basket: &Basket, date: Date) -> Result<LossDistribution> {
        let thresholds = self.model.default_thresholds(basket, date)?;
        let units = self.units(basket);
        let probabilities =
            self.model
                .latent_model()
                .expected_values(units.count(), |factors, distribution| {
                    self.conditional_distribution(&units, &thresholds, factors, distribution);
                })?;
        Ok(LossDistribution::from_points(
            probabilities
                .into_iter()
                .enumerate()
                .map(|(loss, p)| (loss as Real * units.size, p))
                .collect(),
        ))
    }
}
