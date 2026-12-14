//! Loss distribution of a finite pool
//! (`ql/experimental/credit/{homogeneous,inhomogeneous}pooldef.hpp` and
//! `lossdistribution.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Probability, Real, Result, Size, ql_require};
use rustingale_time::Date;

use super::basket::{Basket, TrancheLossModel};
use super::conditional_loss_model::ConditionalLossModel;
use super::constant_loss_model::{ConstantLossModel, default_count_probabilities};
use super::loss_distribution::LossDistribution;
use super::loss_distribution_model::LossDistributionModel;
use crate::math::Copula;

/// Slack that puts a loss on the edge of two buckets in the upper one.
const EDGE: Real = 1.0e-9;

/// How the losses of the names are added up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pool {
    /// All the names lose the same amount: count the defaults.
    Homogeneous,
    /// The names lose different amounts: Hull and White's buckets.
    Inhomogeneous,
}

/// Losses of a pool of names, distributed over buckets given the systemic
/// factor and then integrated over it (`QuantLib::HomogeneousPoolLossModel`
/// and `InhomogeneousPoolLossModel`).
///
/// See J. Hull and A. White, "Valuation of a CDO and an nth to default CDS
/// without Monte Carlo simulation", Journal of Derivatives 12 (2004), 8-23.
///
/// For the expected loss of a tranche the buckets split the losses up to its
/// detachment point. As in C++, each loss counts as the upper edge of its
/// bucket, the last bucket is left out, and the factor is cut off at the ends
/// of the integration range; the errors vanish with more buckets and a wider
/// range, but with 100 buckets the first can reach several percent. Unlike in C++, an attachment point inside a
/// bucket is not moved to its lower edge, which overstates the losses of
/// senior tranches. The [`LossDistribution`] of the portfolio keeps the
/// average loss in each bucket and has neither of the errors of the buckets.
#[derive(Debug, Clone)]
pub struct PoolLossModel<C> {
    model: Arc<ConstantLossModel<C>>,
    pool: Pool,
    buckets: Size,
    range: (Real, Real),
    steps: Size,
}

impl<C: Copula> PoolLossModel<C> {
    /// Pool whose names all lose the same amount on default, with the losses
    /// in the given number of `buckets`.
    ///
    /// A basket in which they do not is refused when pricing; C++ silently
    /// uses the loss of the first name for all.
    ///
    /// # Errors
    /// Returns an error if the model has more than one systemic factor or
    /// there are no buckets.
    pub fn homogeneous(model: Arc<ConstantLossModel<C>>, buckets: Size) -> Result<Self> {
        Self::new(model, Pool::Homogeneous, buckets)
    }

    /// Pool whose names may lose different amounts on default, with the
    /// losses in the given number of `buckets`.
    ///
    /// # Errors
    /// Returns an error if the model has more than one systemic factor or
    /// there are no buckets.
    pub fn inhomogeneous(model: Arc<ConstantLossModel<C>>, buckets: Size) -> Result<Self> {
        Self::new(model, Pool::Inhomogeneous, buckets)
    }

    fn new(model: Arc<ConstantLossModel<C>>, pool: Pool, buckets: Size) -> Result<Self> {
        ql_require!(
            model.latent_model().factor_count() == 1,
            "pool loss models need a single systemic factor"
        );
        ql_require!(buckets > 0, "no loss buckets");
        Ok(Self {
            model,
            pool,
            buckets,
            range: (-5.0, 5.0),
            steps: 50,
        })
    }

    /// Integrates over the systemic factor from `min` to `max` in `steps`
    /// (from -5 to 5 in 50 by default).
    ///
    /// # Errors
    /// Returns an error if the range is empty or there are no steps.
    pub fn with_integration(mut self, min: Real, max: Real, steps: Size) -> Result<Self> {
        ql_require!(min < max, "empty integration range: {min} to {max}");
        ql_require!(steps > 0, "no integration steps");
        self.range = (min, max);
        self.steps = steps;
        Ok(self)
    }

    /// The amount each name of `basket` loses on default.
    fn losses_given_default(&self, basket: &Basket) -> Result<Vec<Real>> {
        let losses: Vec<_> = basket
            .names()
            .iter()
            .zip(self.model.recovery_rates())
            .map(|(name, recovery)| name.notional() * (1.0 - recovery))
            .collect();
        if self.pool == Pool::Homogeneous {
            let first = losses[0];
            ql_require!(
                losses
                    .iter()
                    .all(|loss| (loss - first).abs() <= EDGE * first),
                "the names of a homogeneous pool must lose the same amount"
            );
        }
        Ok(losses)
    }
}

impl<C: Copula> PoolLossModel<C> {
    /// The average loss in each bucket up to `maximum`, and the probability
    /// of a loss there.
    fn integrated(
        &self,
        basket: &Basket,
        date: Date,
        losses: &[Real],
        maximum: Real,
    ) -> Result<Vec<(Real, Probability)>> {
        let thresholds = self.model.default_thresholds(basket, date)?;
        let width = maximum / self.buckets as Real;

        // the probability and the loss times the probability
        let mut buckets = vec![(0.0, 0.0); self.buckets];
        let mut scratch = Scratch::default();
        let mut conditional = vec![0.0; thresholds.len()];
        let step = (self.range.1 - self.range.0) / self.steps as Real;
        for i in 0..self.steps {
            let factor = [self.range.0 + (i as Real + 0.5) * step];
            for (name, (p, &threshold)) in conditional.iter_mut().zip(&thresholds).enumerate() {
                *p = self
                    .model
                    .conditional_default_probability(name, threshold, &factor);
            }
            match self.pool {
                Pool::Homogeneous => {
                    scratch.homogeneous(losses[0], &conditional, width, self.buckets);
                }
                Pool::Inhomogeneous => {
                    scratch.inhomogeneous(losses, &conditional, width, self.buckets);
                }
            }
            let weight = step * self.model.latent_model().copula().density(&factor);
            for (total, (p, average)) in buckets
                .iter_mut()
                .zip(scratch.buckets.iter().zip(&scratch.averages))
            {
                total.0 += weight * p;
                total.1 += weight * p * average;
            }
        }
        Ok(buckets
            .into_iter()
            .map(|(p, loss)| (if p > 0.0 { loss / p } else { 0.0 }, p))
            .collect())
    }
}

impl<C: Copula> LossDistributionModel for PoolLossModel<C> {
    /// The buckets split here all that the portfolio can lose, so that they
    /// are wider than those of the expected loss of a tranche; C++ lumps
    /// together the losses past the detachment point.
    ///
    /// C++ leaves out the probability of the factors outside of the
    /// integration range; here it goes to the greatest loss.
    fn loss_distribution(&self, basket: &Basket, date: Date) -> Result<LossDistribution> {
        let losses = self.losses_given_default(basket)?;
        let maximum: Real = losses.iter().sum();
        if maximum <= 0.0 {
            return Ok(LossDistribution::from_points(Vec::new()));
        }
        let mut points = self.integrated(basket, date, &losses, maximum)?;
        let inside: Probability = points.iter().map(|(_, p)| p).sum();
        points.push((maximum, 1.0 - inside));
        Ok(LossDistribution::from_points(points))
    }
}

impl<C: Copula> TrancheLossModel for PoolLossModel<C> {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        let losses = self.losses_given_default(basket)?;
        let buckets = self.integrated(basket, date, &losses, basket.detachment_amount())?;
        let width = basket.detachment_amount() / self.buckets as Real;

        // integrate the probability of losing more
        let attachment = basket.attachment_amount();
        let mut excess = 1.0;
        let mut expected = 0.0;
        for (i, (_, p)) in buckets[..self.buckets - 1].iter().enumerate() {
            let above = ((i + 1) as Real * width - attachment).clamp(0.0, width);
            expected += excess * above;
            excess -= p;
        }
        Ok(expected)
    }
}

/// Buffers for the distribution of the losses given the systemic factor.
#[derive(Default)]
pub(super) struct Scratch {
    counts: Vec<Probability>,
    buckets: Vec<Probability>,
    averages: Vec<Real>,
}

impl Scratch {
    /// The probability of a loss in each of the `count` buckets when each
    /// default loses `loss` (`LossDistHomogeneous`).
    fn homogeneous(&mut self, loss: Real, probabilities: &[Probability], width: Real, count: Size) {
        default_count_probabilities(probabilities.iter().copied(), &mut self.counts);
        self.buckets.clear();
        self.buckets.resize(count, 0.0);
        self.averages.clear();
        self.averages.resize(count, 0.0);
        for (defaults, p) in self.counts.iter().enumerate() {
            let total_loss = loss * defaults as Real;
            let bucket = (total_loss / width + EDGE) as Size;
            let Some(total) = self.buckets.get_mut(bucket) else {
                break;
            };
            *total += p;
            if *total > 0.0 {
                let average = &mut self.averages[bucket];
                *average += p / *total * (total_loss - *average);
            }
        }
    }

    /// The same when the names lose different amounts
    /// (`LossDistBucketing`): the names are added one by one, moving the
    /// probability of a default between buckets and keeping the average loss
    /// in each.
    pub(super) fn inhomogeneous(
        &mut self,
        losses: &[Real],
        probabilities: &[Probability],
        width: Real,
        count: Size,
    ) {
        let Self {
            buckets, averages, ..
        } = self;
        buckets.clear();
        buckets.resize(count, 0.0);
        buckets[0] = 1.0;
        averages.clear();
        averages.extend((0..count).map(|k| (k as Real + 0.5) * width));
        averages[0] = 0.0;
        for (&loss, &p) in losses.iter().zip(probabilities) {
            if p == 0.0 {
                continue;
            }
            for k in (0..count).rev() {
                if buckets[k] <= 0.0 {
                    continue;
                }
                let moved_average = averages[k] + loss;
                let target = ((moved_average / width + EDGE) as Size).max(k);
                if target == k {
                    averages[k] += p * loss;
                    continue;
                }
                let moved = buckets[k] * p;
                // what goes past the last bucket is above the tranche
                if target < count && moved > 0.0 {
                    let total = buckets[target] + moved;
                    averages[target] += moved / total * (moved_average - averages[target]);
                    buckets[target] = total;
                }
                buckets[k] -= moved;
            }
        }
    }

    /// The average loss in each bucket of the last
    /// [`Self::inhomogeneous`] distribution with its probability, and what is
    /// left of it at `maximum`.
    pub(super) fn points(&self, maximum: Real) -> Vec<(Real, Probability)> {
        let inside: Probability = self.buckets.iter().sum();
        self.averages
            .iter()
            .copied()
            .zip(self.buckets.iter().copied())
            .chain([(maximum, 1.0 - inside)])
            .collect()
    }
}
