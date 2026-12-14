//! Forward-start vanilla option (`ql/instruments/forwardvanillaoption.{hpp,cpp}`).

use rustingale_core::{OptionType, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

use crate::instrument::{Instrument, OneAssetOption};

/// A vanilla option whose strike is set on the reset date at `moneyness` times
/// the spot then (`QuantLib::ForwardVanillaOption`).
///
/// The payoff gives the option type; its strike is ignored.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ForwardVanillaOption {
    moneyness: Real,
    reset_date: Date,
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl ForwardVanillaOption {
    /// Option struck at `moneyness` times the spot on `reset_date`.
    ///
    /// # Errors
    /// Returns an error if `moneyness` is not positive or the reset date is not
    /// before the last exercise date (C++ `ForwardOptionArguments::validate`;
    /// the check against the evaluation date is the engines').
    pub fn new(
        moneyness: Real,
        reset_date: Date,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(moneyness > 0.0, "negative or zero moneyness given");
        ql_require!(
            exercise.last_date()? > reset_date,
            "reset date later or equal to maturity"
        );
        Ok(Self {
            moneyness,
            reset_date,
            payoff: payoff.into(),
            exercise,
        })
    }

    /// Strike as a fraction of the spot on the reset date.
    pub const fn moneyness(&self) -> Real {
        self.moneyness
    }

    /// The date the strike is set.
    pub const fn reset_date(&self) -> Date {
        self.reset_date
    }

    /// The payoff (only its option type is used).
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
}

impl Instrument for ForwardVanillaOption {
    /// Expired once the last exercise date is before `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

impl OneAssetOption for ForwardVanillaOption {
    fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}
