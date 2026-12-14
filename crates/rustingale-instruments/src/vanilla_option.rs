//! Vanilla option (`ql/instruments/vanillaoption.hpp`, `europeanoption.hpp`).

use rustingale_core::{OptionType, Real, StrikedPayoff, StrikedTypePayoff};
use rustingale_time::{Date, Exercise};

/// Option on a single asset with a striked payoff (`QuantLib::VanillaOption`).
///
/// A European option (`QuantLib::EuropeanOption`) is a `VanillaOption` with a
/// European exercise; see [`VanillaOption::european`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanillaOption {
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl VanillaOption {
    /// Option with `payoff` and `exercise`.
    pub fn new(payoff: impl Into<StrikedPayoff>, exercise: Exercise) -> Self {
        Self {
            payoff: payoff.into(),
            exercise,
        }
    }

    /// European option with `payoff` expiring on `expiry`.
    pub fn european(payoff: impl Into<StrikedPayoff>, expiry: Date) -> Self {
        Self::new(payoff, Exercise::european(expiry))
    }

    /// The payoff.
    pub const fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Call or put.
    pub fn option_type(&self) -> OptionType {
        self.payoff.option_type()
    }

    /// The strike.
    pub fn strike(&self) -> Real {
        self.payoff.strike()
    }
}

impl crate::instrument::Instrument for VanillaOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> rustingale_core::Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

impl crate::instrument::OneAssetOption for VanillaOption {
    fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}
