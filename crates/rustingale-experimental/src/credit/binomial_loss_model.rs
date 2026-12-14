//! Adjusted binomial loss distribution
//! (`ql/experimental/credit/binomiallossmodel.hpp`).

use std::sync::Arc;

use rustingale_core::{Probability, QL_EPSILON, Real, Result};
use rustingale_time::Date;

use super::basket::{Basket, CreditName, TrancheLossModel};
use super::conditional_loss_model::ConditionalLossModel;
use super::loss_distribution::LossDistribution;
use super::loss_distribution_model::LossDistributionModel;

/// Losses with the number of defaults given the systemic factors taken for
/// binomial, adjusted to have the mean and the variance of the true
/// distribution (`QuantLib::BinomialLossModel`).
///
/// The names may have different notionals, probabilities and recoveries: each
/// default is taken to lose their average. See D. O'Kane, "Approximating
/// independent loss distributions with an adjusted binomial distribution",
/// EDHEC (2007), and "Modelling single-name and multi-name credit
/// derivatives", Wiley (2008), section 18.5.2. C++ gets the variance wrong
/// unless the names are all equal, and leaves it nearly that of the binomial.
///
/// With a recovery that depends on the factors, the loss per default is the
/// one that keeps the expected loss of the portfolio. C++ averages it over
/// the factors without regard to when the defaults happen, and loses the
/// expected loss.
#[derive(Debug, Clone)]
pub struct BinomialLossModel<M> {
    model: Arc<M>,
}

/// What does not depend on the factors.
struct Portfolio {
    notionals: Vec<Real>,
    thresholds: Vec<Option<Real>>,
}

/// The moments of the losses given the factors.
struct Conditional {
    average_loss: Real,
    average_probability: Probability,
    /// Of the sum of the losses, over the square of the average loss.
    variance: Real,
}

impl<M: ConditionalLossModel> BinomialLossModel<M> {
    /// Losses of the defaults and recoveries given by `model`.
    pub const fn new(model: Arc<M>) -> Self {
        Self { model }
    }

    fn portfolio(&self, basket: &Basket, date: Date) -> Result<Portfolio> {
        Ok(Portfolio {
            notionals: basket.names().iter().map(CreditName::notional).collect(),
            thresholds: self.model.default_thresholds(basket, date)?,
        })
    }

    fn conditional(&self, portfolio: &Portfolio, factors: &[Real]) -> Conditional {
        let size = portfolio.notionals.len() as Real;
        let (mut total, mut expected, mut variance) = (0.0, 0.0, 0.0);
        for (name, (notional, &threshold)) in portfolio
            .notionals
            .iter()
            .zip(&portfolio.thresholds)
            .enumerate()
        {
            let p = self
                .model
                .conditional_default_probability(name, threshold, factors);
            let loss = notional * (1.0 - self.model.conditional_recovery(name, threshold, factors));
            total += loss;
            expected += p * loss;
            variance += p * (1.0 - p) * loss * loss;
        }
        let average_loss = total / size;
        if average_loss <= QL_EPSILON {
            return Conditional {
                average_loss: 0.0,
                average_probability: 0.0,
                variance: 0.0,
            };
        }
        Conditional {
            average_loss,
            average_probability: expected / total,
            variance: variance / (average_loss * average_loss),
        }
    }

    /// The loss per default, which keeps the expected loss.
    fn loss_unit(&self, portfolio: &Portfolio) -> Result<Real> {
        let moments = self
            .model
            .latent_model()
            .expected_values(2, |factors, out| {
                let given = self.conditional(portfolio, factors);
                out[0] = given.average_probability * given.average_loss;
                out[1] = given.average_probability;
            })?;
        Ok(if moments[1] > 0.0 {
            moments[0] / moments[1]
        } else {
            0.0
        })
    }

    /// Fills `counts` with the probability of each number of defaults given
    /// the factors (`lossProbability`).
    fn count_probabilities(
        &self,
        portfolio: &Portfolio,
        factors: &[Real],
        counts: &mut [Probability],
    ) {
        let names = counts.len() - 1;
        let size = names as Real;
        let given = self.conditional(portfolio, factors);
        let p = given.average_probability;
        counts.fill(0.0);
        if p >= 1.0 - QL_EPSILON {
            counts[names] = 1.0;
            return;
        }
        if p <= QL_EPSILON {
            counts[0] = 1.0;
            return;
        }
        binomial_probabilities(p, counts);

        // mix it with the two numbers next to the mean
        let mean = p * size;
        let floor = mean.floor().min(size - 1.0);
        let above = floor + 1.0 - mean;
        let least_variance = above * (1.0 - above);
        let excess = mean * (1.0 - p) - least_variance;
        // a single name leaves nothing to adjust
        let alpha = if excess > QL_EPSILON * mean {
            ((given.variance - least_variance) / excess).max(0.0)
        } else {
            1.0
        };
        for count in &mut *counts {
            *count *= alpha;
        }
        let floor = floor as usize;
        counts[floor] += (1.0 - alpha) * above;
        counts[floor + 1] += (1.0 - alpha) * (1.0 - above);
    }
}

/// Fills `counts` with the binomial distribution, starting from its mode:
/// C++ starts from zero, which underflows for many names with a high
/// probability.
fn binomial_probabilities(p: Probability, counts: &mut [Probability]) {
    let names = counts.len() - 1;
    let size = names as Real;
    let ratio = p / (1.0 - p);
    let mode = (((size + 1.0) * p) as usize).min(names);
    counts[mode] = 1.0;
    for k in mode + 1..=names {
        counts[k] = counts[k - 1] * ratio * (size - k as Real + 1.0) / k as Real;
    }
    for k in (0..mode).rev() {
        counts[k] = counts[k + 1] * (k as Real + 1.0) / (ratio * (size - k as Real));
    }
    let total: Real = counts.iter().sum();
    for count in counts {
        *count /= total;
    }
}

impl<M: ConditionalLossModel> TrancheLossModel for BinomialLossModel<M> {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        let portfolio = self.portfolio(basket, date)?;
        let unit = self.loss_unit(&portfolio)?;
        let mut counts = vec![0.0; basket.size() + 1];
        self.model.latent_model().expected_value(|factors| {
            self.count_probabilities(&portfolio, factors, &mut counts);
            counts
                .iter()
                .enumerate()
                .map(|(defaults, p)| p * basket.tranche_loss(defaults as Real * unit))
                .sum()
        })
    }
}

impl<M: ConditionalLossModel> LossDistributionModel for BinomialLossModel<M> {
    fn loss_distribution(&self, basket: &Basket, date: Date) -> Result<LossDistribution> {
        let portfolio = self.portfolio(basket, date)?;
        let unit = self.loss_unit(&portfolio)?;
        let counts =
            self.model
                .latent_model()
                .expected_values(basket.size() + 1, |factors, counts| {
                    self.count_probabilities(&portfolio, factors, counts);
                })?;
        Ok(LossDistribution::from_points(
            counts
                .into_iter()
                .enumerate()
                .map(|(defaults, p)| (defaults as Real * unit, p))
                .collect(),
        ))
    }
}
