//! Risk statistics of the models that have a distribution of losses.

use std::fmt::Debug;

use rustingale_core::{Probability, Real, Result, ql_require};
use rustingale_time::Date;

use super::basket::{Basket, TrancheRiskModel};
use super::loss_distribution::LossDistribution;

/// A model of the distribution of the losses of a portfolio
/// (`lossDistribution` of `QuantLib::DefaultLossModel`), from which those of
/// its tranches follow.
pub trait LossDistributionModel: Debug + Send + Sync {
    /// The distribution of the losses of the whole portfolio up to `date`.
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    fn loss_distribution(&self, basket: &Basket, date: Date) -> Result<LossDistribution>;
}

/// The percentiles are those of [`LossDistribution`].
impl<M: LossDistributionModel> TrancheRiskModel for M {
    fn probability_over_loss(
        &self,
        basket: &Basket,
        date: Date,
        fraction: Real,
    ) -> Result<Probability> {
        let loss = loss_from_fraction(basket, fraction)?;
        Ok(self.loss_distribution(basket, date)?.probability_over(loss))
    }

    fn percentile(&self, basket: &Basket, date: Date, probability: Probability) -> Result<Real> {
        Ok(basket.tranche_loss(
            self.loss_distribution(basket, date)?
                .percentile(probability)?,
        ))
    }

    fn expected_shortfall(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
    ) -> Result<Real> {
        self.loss_distribution(basket, date)?
            .tranche_expected_shortfall(
                basket.attachment_amount(),
                basket.detachment_amount(),
                probability,
            )
    }
}

/// The loss of the portfolio that takes `fraction` of the tranche.
pub(super) fn loss_from_fraction(basket: &Basket, fraction: Real) -> Result<Real> {
    ql_require!(
        (0.0..=1.0).contains(&fraction),
        "loss fraction ({fraction}) must be in [0, 1]"
    );
    Ok(basket.attachment_amount() + fraction * basket.tranche_notional())
}
