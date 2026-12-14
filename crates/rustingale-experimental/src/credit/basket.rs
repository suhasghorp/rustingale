//! Credit baskets and the loss models on them
//! (`ql/experimental/credit/{basket,pool,issuer,defaultlossmodel}.{hpp,cpp}`).

use std::collections::HashSet;
use std::fmt::Debug;
use std::sync::Arc;

use rustingale_core::{Probability, QlError, Real, Result, Size, Time, ql_require};
use rustingale_instruments::{Claim, FaceValueClaim};
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_time::Date;

use super::credit_event::{DefaultEvent, DefaultKey, triggering_events};

/// A name of a [`Basket`]: what it is called, how much it weighs and when it
/// might default.
///
/// C++ finds the curve of a name in a `Pool` of `Issuer`s, by event type,
/// currency and seniority; here the caller gives the curve that applies, or
/// takes the name from an [`Issuer`](super::Issuer).
#[derive(Clone)]
pub struct CreditName {
    name: String,
    notional: Real,
    probability: Arc<dyn DefaultProbabilityTermStructure>,
    /// The contract and the events that might have triggered it.
    history: Option<(DefaultKey, Vec<DefaultEvent>)>,
}

impl CreditName {
    /// Exposure of `notional` to the default of `name`, with the given
    /// default `probability`.
    ///
    /// # Errors
    /// Returns an error if the notional is not positive.
    pub fn new(
        name: impl Into<String>,
        notional: Real,
        probability: Arc<dyn DefaultProbabilityTermStructure>,
    ) -> Result<Self> {
        ql_require!(
            notional > 0.0 && notional.is_finite(),
            "notional ({notional}) must be positive"
        );
        Ok(Self {
            name: name.into(),
            notional,
            probability,
            history: None,
        })
    }

    /// The name with the past `events` of its issuer, those that trigger
    /// `contract` being defaults.
    #[must_use]
    pub fn with_events(mut self, contract: DefaultKey, mut events: Vec<DefaultEvent>) -> Self {
        events.sort_by_key(DefaultEvent::date);
        self.history = Some((contract, events));
        self
    }

    /// The first default after `start` and up to `end`, if any.
    pub fn default_between(&self, start: Date, end: Date) -> Option<&DefaultEvent> {
        let (contract, events) = self.history.as_ref()?;
        triggering_events(events, contract, start, end).next()
    }

    /// The name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The notional.
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// The probability of defaulting by `date`.
    ///
    /// # Errors
    /// Returns an error if the curve cannot be evaluated.
    pub fn default_probability(&self, date: Date) -> Result<Probability> {
        self.probability.default_probability(date, true)
    }

    /// The time from the start of the curve at which the name reaches the
    /// cumulative default probability `level`, which it does by `horizon`.
    pub(super) fn default_time(&self, level: Probability, horizon: Date) -> Result<Time> {
        let end = self.probability.time_from_reference(horizon);
        let (mut low, mut high) = (0.0, 1.0);
        // more accurate than a minute in a hundred years
        for _ in 0..30 {
            let middle = Real::midpoint(low, high);
            if self
                .probability
                .default_probability_time(middle * end, true)?
                < level
            {
                low = middle;
            } else {
                high = middle;
            }
        }
        Ok(high * end)
    }
}

impl Debug for CreditName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreditName")
            .field("name", &self.name)
            .field("notional", &self.notional)
            .finish_non_exhaustive()
    }
}

/// A tranche of a portfolio of credit names (`QuantLib::Basket`).
///
/// The tranche bears the losses of the portfolio between its attachment and
/// its detachment points.
///
/// The loss models take all the names for alive. If some have defaulted, use
/// them on what [`Self::remaining`] is left of the basket, or let
/// [`Self::expected_tranche_loss`] do it.
#[derive(Debug, Clone)]
pub struct Basket {
    inception_date: Date,
    names: Vec<CreditName>,
    attachment: Real,
    detachment: Real,
    claim: Arc<dyn Claim>,
}

impl Basket {
    /// The whole portfolio of `names`, existing since `inception_date`, with
    /// a claim on the face value.
    ///
    /// # Errors
    /// Returns an error if there are no names or they are not distinct.
    pub fn new(inception_date: Date, names: Vec<CreditName>) -> Result<Self> {
        ql_require!(!names.is_empty(), "basket is empty");
        let mut seen = HashSet::with_capacity(names.len());
        for name in &names {
            ql_require!(
                seen.insert(name.name()),
                "{} is in the basket more than once",
                name.name()
            );
        }
        Ok(Self {
            inception_date,
            attachment: 0.0,
            detachment: names.iter().map(CreditName::notional).sum(),
            names,
            claim: Arc::new(FaceValueClaim),
        })
    }

    /// The tranche of the portfolio between `attachment_ratio` and
    /// `detachment_ratio`, fractions of its notional.
    ///
    /// # Errors
    /// Returns an error unless `0 <= attachment < detachment <= 1`.
    pub fn with_tranche(mut self, attachment_ratio: Real, detachment_ratio: Real) -> Result<Self> {
        ql_require!(
            0.0 <= attachment_ratio
                && attachment_ratio < detachment_ratio
                && detachment_ratio <= 1.0,
            "invalid attachment/detachment ratio: {attachment_ratio}, {detachment_ratio}"
        );
        let notional = self.notional();
        self.attachment = attachment_ratio * notional;
        self.detachment = detachment_ratio * notional;
        Ok(self)
    }

    /// Pays `claim` on a default. Only the nth-to-default engine uses it; the
    /// tranche loss models lose the notional less the recovery, as in C++.
    #[must_use]
    pub fn with_claim(mut self, claim: Arc<dyn Claim>) -> Self {
        self.claim = claim;
        self
    }

    /// The date the basket exists from.
    pub const fn inception_date(&self) -> Date {
        self.inception_date
    }

    /// The names.
    pub fn names(&self) -> &[CreditName] {
        &self.names
    }

    /// The number of names.
    pub fn size(&self) -> Size {
        self.names.len()
    }

    /// The claim on default.
    pub fn claim(&self) -> &dyn Claim {
        self.claim.as_ref()
    }

    /// The notional of the whole portfolio.
    pub fn notional(&self) -> Real {
        self.names.iter().map(CreditName::notional).sum()
    }

    /// The loss from which the tranche is hit.
    pub const fn attachment_amount(&self) -> Real {
        self.attachment
    }

    /// The loss that wipes out the tranche.
    pub const fn detachment_amount(&self) -> Real {
        self.detachment
    }

    /// The notional of the tranche.
    pub fn tranche_notional(&self) -> Real {
        self.detachment_amount() - self.attachment_amount()
    }

    /// The part of a portfolio `loss` that the tranche bears.
    pub fn tranche_loss(&self, loss: Real) -> Real {
        (loss - self.attachment_amount()).clamp(0.0, self.tranche_notional())
    }

    /// The probability of each name of defaulting by `date`.
    ///
    /// # Errors
    /// Returns an error if a curve cannot be evaluated.
    pub fn default_probabilities(&self, date: Date) -> Result<Vec<Probability>> {
        self.names
            .iter()
            .map(|name| name.default_probability(date))
            .collect()
    }

    /// The defaults up to `date`, with the positions of the names.
    pub fn defaults(&self, date: Date) -> impl Iterator<Item = (Size, &DefaultEvent)> {
        self.names.iter().enumerate().filter_map(move |(i, name)| {
            Some((i, name.default_between(self.inception_date, date)?))
        })
    }

    /// What the portfolio has lost on the defaults up to `date` whose
    /// settlement is known (`settledLoss`, the same as `cumulatedLoss`).
    ///
    /// As in C++, a default not settled yet adds nothing: give it a
    /// settlement at the recovery you expect, or its loss is missed.
    ///
    /// # Errors
    /// Returns an error if a settlement has no recovery for the seniority of
    /// the contract, or the claim cannot be evaluated.
    pub fn settled_loss(&self, date: Date) -> Result<Real> {
        let mut loss = 0.0;
        for (i, event) in self.defaults(date) {
            let Some(settlement) = event.settlement() else {
                continue;
            };
            let name = &self.names[i];
            let covered = name
                .history
                .as_ref()
                .and_then(|(contract, _)| contract.seniority());
            let recovery = covered
                .or(event.seniority())
                .and_then(|seniority| settlement.recovery_rate(seniority))
                .ok_or_else(|| {
                    QlError::MissingData(format!(
                        "no recovery rate for the seniority of the contract on {}",
                        name.name()
                    ))
                })?;
            loss += self.claim.amount(event.date(), name.notional, recovery)?;
        }
        Ok(loss)
    }

    /// What is left of the basket after the defaults up to `date`: the names
    /// alive, with the tranche between what is left of the attachment and
    /// detachment amounts after the settled losses. `None` if there is
    /// nothing left to lose.
    ///
    /// This is what the `remaining...` methods and `liveList` of C++ describe
    /// piece by piece. C++ raises the attachment amount to the settled loss
    /// and keeps the detachment, and then sets the losses of the live names
    /// alone against them, counting from zero: losses settled below the
    /// attachment point bring the tranche no closer to being hit, and those
    /// above it push it away.
    ///
    /// # Errors
    /// See [`Self::settled_loss`].
    pub fn remaining(&self, date: Date) -> Result<Option<Self>> {
        let names: Vec<_> = self
            .names
            .iter()
            .filter(|name| name.default_between(self.inception_date, date).is_none())
            .cloned()
            .collect();
        if names.len() == self.names.len() {
            return Ok(Some(self.clone()));
        }
        let loss = self.settled_loss(date)?;
        let detachment = self.detachment - loss;
        // the rounding left by subtracting the losses
        let rounding = 1.0e-12 * self.notional();
        if names.is_empty() || detachment <= rounding {
            return Ok(None);
        }
        Ok(Some(Self {
            inception_date: self.inception_date,
            names,
            attachment: (self.attachment - loss).max(0.0),
            detachment,
            claim: Arc::clone(&self.claim),
        }))
    }

    /// The expected loss of the tranche up to `date`: what it has lost on
    /// `as_of` plus what the `model` of the remaining names expects
    /// (`expectedTrancheLoss`).
    ///
    /// C++ adds up the settled loss of the whole portfolio instead of what of
    /// it hits the tranche.
    ///
    /// # Errors
    /// Returns an error if the model does not fit the remaining names or
    /// cannot be evaluated.
    pub fn expected_tranche_loss(
        &self,
        model: &dyn TrancheLossModel,
        as_of: Date,
        date: Date,
    ) -> Result<Real> {
        let settled = self.tranche_loss(self.settled_loss(as_of)?);
        let expected = match self.remaining(as_of)? {
            Some(basket) => model.expected_tranche_loss(&basket, date)?,
            None => 0.0,
        };
        Ok(settled + expected)
    }

    /// Checks that a model of `size` names fits the basket.
    pub(super) fn check_size(&self, size: Size) -> Result<()> {
        ql_require!(
            self.size() == size,
            "the loss model has {size} names and the basket {}",
            self.size()
        );
        Ok(())
    }
}

/// A model of the losses of a tranche (the part of
/// `QuantLib::DefaultLossModel` that CDOs need).
///
/// C++'s interface has every statistic of every model, most of which throw.
pub trait TrancheLossModel: Debug + Send + Sync {
    /// The expected loss of the `basket`'s tranche up to `date`, as an
    /// amount.
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real>;
}

/// The distribution of the losses of a tranche (the part of
/// `QuantLib::DefaultLossModel` for risk management).
///
/// As [`TrancheLossModel`], the models take all the names for alive: see
/// [`Basket::remaining`].
pub trait TrancheRiskModel: Debug + Send + Sync {
    /// The probability that the `basket`'s tranche loses more than `fraction`
    /// of its notional up to `date` (`probOverLoss`).
    ///
    /// # Errors
    /// Returns an error if the fraction is not in `[0, 1]`, the model does
    /// not fit the basket or a curve cannot be evaluated.
    fn probability_over_loss(
        &self,
        basket: &Basket,
        date: Date,
        fraction: Real,
    ) -> Result<Probability>;

    /// The loss of the `basket`'s tranche up to `date`, as an amount, that is
    /// not exceeded with the given `probability` (`percentile`).
    ///
    /// # Errors
    /// Returns an error if the probability is not in `[0, 1]`, the model does
    /// not fit the basket or a curve cannot be evaluated.
    fn percentile(&self, basket: &Basket, date: Date, probability: Probability) -> Result<Real>;

    /// The average of the percentiles above `probability`, that is, the loss
    /// expected in the worst cases (`expectedShortfall`).
    ///
    /// # Errors
    /// Returns an error if the probability is not in `[0, 1]`, the model does
    /// not fit the basket or a curve cannot be evaluated.
    fn expected_shortfall(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
    ) -> Result<Real>;
}

/// A model of the number of defaults in a basket (the part of
/// `QuantLib::DefaultLossModel` that nth-to-default swaps need).
pub trait DefaultCountModel: Debug + Send + Sync {
    /// The probability of at least `n` defaults in the `basket` up to `date`
    /// (`probAtLeastNEvents`).
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    fn probability_of_at_least(&self, basket: &Basket, n: Size, date: Date) -> Result<Probability>;

    /// The recovery rate of each name.
    fn recoveries(&self) -> &[Real];
}
