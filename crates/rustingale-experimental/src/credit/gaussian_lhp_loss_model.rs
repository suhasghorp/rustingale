//! Large homogeneous pool with a Gaussian copula
//! (`ql/experimental/credit/gaussianlhplossmodel.{hpp,cpp}`).

use rustingale_core::{Probability, QL_EPSILON, Real, Result, ql_require};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistribution, CumulativeNormalDistribution, InverseCumulativeNormal,
};
use rustingale_time::Date;

use super::basket::{Basket, TrancheLossModel, TrancheRiskModel};
use super::constant_loss_model::check_recoveries;
use super::loss_distribution::check_probability;
use super::loss_distribution_model::loss_from_fraction;

/// Closed-form tranche losses of an infinitely large pool of equal names with
/// a one-factor Gaussian copula (`QuantLib::GaussianLHPLossModel`).
///
/// The names of the basket are replaced by their average default probability,
/// weighted by notional, and their average recovery rate, weighted by
/// expected default. See A. Kalemanova, B. Schmid and R. Werner, "The normal
/// inverse Gaussian distribution for synthetic CDO pricing", Journal of
/// Derivatives 14 (2007), 80-93.
#[derive(Debug, Clone)]
pub struct GaussianLhpLossModel {
    /// The square roots of the correlation and of one less it.
    beta: Real,
    idiosyncratic_weight: Real,
    recoveries: Vec<Real>,
    bivariate: BivariateCumulativeNormalDistribution,
}

impl GaussianLhpLossModel {
    /// Model with the pairwise `correlation` and the recovery rate of each
    /// name.
    ///
    /// # Errors
    /// Returns an error if the correlation is not strictly between 0 and 1,
    /// where the formula does not hold, or a recovery is not in `[0, 1]`.
    pub fn new(correlation: Real, recoveries: Vec<Real>) -> Result<Self> {
        ql_require!(
            correlation > 0.0 && correlation < 1.0,
            "correlation ({correlation}) must be strictly between 0 and 1"
        );
        check_recoveries(&recoveries)?;
        let beta = correlation.sqrt();
        Ok(Self {
            beta,
            idiosyncratic_weight: (1.0 - correlation).sqrt(),
            recoveries,
            bivariate: BivariateCumulativeNormalDistribution::new(-beta)?,
        })
    }
}

/// The pool that replaces the names of a basket.
struct LargePool<'a> {
    model: &'a GaussianLhpLossModel,
    /// The quantile of the average default probability.
    threshold: Real,
    loss_given_default: Real,
}

impl GaussianLhpLossModel {
    /// The pool for `basket` at `date`, or `None` if it cannot lose anything.
    fn pool(&self, basket: &Basket, date: Date) -> Result<Option<LargePool<'_>>> {
        basket.check_size(self.recoveries.len())?;
        let (mut defaulted, mut recovered) = (0.0, 0.0);
        for (name, recovery) in basket.names().iter().zip(&self.recoveries) {
            let expected = name.notional() * name.default_probability(date)?;
            defaulted += expected;
            recovered += expected * recovery;
        }
        let probability = defaulted / basket.notional();
        if probability <= 0.0 || recovered >= defaulted {
            return Ok(None);
        }
        Ok(Some(LargePool {
            model: self,
            threshold: InverseCumulativeNormal::try_standard_value(probability)?,
            loss_given_default: 1.0 - recovered / defaulted,
        }))
    }
}

impl LargePool<'_> {
    /// The factor below which the loss exceeds a `fraction` of the pool.
    fn critical_factor(&self, fraction: Real) -> Result<Real> {
        let defaults = (fraction / self.loss_given_default).min(1.0 - 1.0e-12) + QL_EPSILON;
        Ok((self.threshold
            - self.model.idiosyncratic_weight
                * InverseCumulativeNormal::try_standard_value(defaults)?)
            / self.model.beta)
    }

    /// The expected loss up to a `fraction` of the pool.
    fn capped_loss(&self, fraction: Real) -> Result<Real> {
        let m = self.critical_factor(fraction)?;
        Ok(fraction * CumulativeNormalDistribution::standard().value(m)
            + self.loss_given_default * self.model.bivariate.value(self.threshold, -m))
    }

    /// The fraction of the pool that is not lost with the given
    /// `probability` (`percentilePortfolioLossFraction`).
    fn percentile(&self, probability: Probability) -> Result<Real> {
        if probability <= 0.0 {
            return Ok(0.0);
        }
        if probability >= 1.0 {
            return Ok(self.loss_given_default);
        }
        let factor = InverseCumulativeNormal::try_standard_value(probability)?;
        Ok(self.loss_given_default
            * CumulativeNormalDistribution::standard().value(
                (self.threshold + self.model.beta * factor) / self.model.idiosyncratic_weight,
            ))
    }
}

impl TrancheLossModel for GaussianLhpLossModel {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        let Some(pool) = self.pool(basket, date)? else {
            return Ok(0.0);
        };
        let notional = basket.notional();
        let attachment = basket.attachment_amount() / notional;
        let detachment = basket.detachment_amount() / notional;
        Ok(notional * (pool.capped_loss(detachment)? - pool.capped_loss(attachment)?))
    }
}

impl TrancheRiskModel for GaussianLhpLossModel {
    fn probability_over_loss(
        &self,
        basket: &Basket,
        date: Date,
        fraction: Real,
    ) -> Result<Probability> {
        let loss = loss_from_fraction(basket, fraction)? / basket.notional();
        match self.pool(basket, date)? {
            Some(pool) if loss < pool.loss_given_default => {
                Ok(CumulativeNormalDistribution::standard().value(pool.critical_factor(loss)?))
            }
            _ => Ok(0.0),
        }
    }

    fn percentile(&self, basket: &Basket, date: Date, probability: Probability) -> Result<Real> {
        check_probability(probability)?;
        let Some(pool) = self.pool(basket, date)? else {
            return Ok(0.0);
        };
        Ok(basket.tranche_loss(basket.notional() * pool.percentile(probability)?))
    }

    fn expected_shortfall(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
    ) -> Result<Real> {
        let percentile = self.percentile(basket, date, probability)?;
        let Some(pool) = self.pool(basket, date)? else {
            return Ok(0.0);
        };
        if probability >= 1.0 {
            return Ok(percentile);
        }
        // the percentile plus the expected loss of what is above it
        let notional = basket.notional();
        let from = (basket.attachment_amount() + percentile) / notional;
        let to = basket.detachment_amount() / notional;
        let above = notional * (pool.capped_loss(to)? - pool.capped_loss(from)?);
        Ok((percentile + above / (1.0 - probability)).min(basket.tranche_notional()))
    }
}
