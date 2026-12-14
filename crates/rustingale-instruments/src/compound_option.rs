//! Option on an option (`ql/instruments/compoundoption.hpp`).

use rustingale_core::{PlainVanillaPayoff, Result, ql_require};
use rustingale_time::{Date, Exercise};

/// Option to buy or sell, at the mother's expiry and for the mother's
/// strike, a plain vanilla option on the underlying: the daughter
/// (`QuantLib::CompoundOption`).
///
/// C++ checks the maturities when an engine prices the option; here the
/// constructor does. C++ accepts any striked payoff and its engine requires
/// plain vanilla ones; here only those can be given.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompoundOption {
    mother_payoff: PlainVanillaPayoff,
    mother_exercise: Exercise,
    daughter_payoff: PlainVanillaPayoff,
    daughter_exercise: Exercise,
}

impl CompoundOption {
    /// Compound option with payoff `mother_payoff` and exercise
    /// `mother_exercise`, on the option with payoff `daughter_payoff` and
    /// exercise `daughter_exercise`.
    ///
    /// # Errors
    /// Returns an error if the mother expires after the daughter.
    pub fn new(
        mother_payoff: PlainVanillaPayoff,
        mother_exercise: Exercise,
        daughter_payoff: PlainVanillaPayoff,
        daughter_exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(
            mother_exercise.last_date()? <= daughter_exercise.last_date()?,
            "maturity of compound option exceeds maturity of underlying option"
        );
        Ok(Self {
            mother_payoff,
            mother_exercise,
            daughter_payoff,
            daughter_exercise,
        })
    }

    /// The compound option's own payoff.
    pub const fn mother_payoff(&self) -> PlainVanillaPayoff {
        self.mother_payoff
    }

    /// The compound option's own exercise.
    pub const fn mother_exercise(&self) -> &Exercise {
        &self.mother_exercise
    }

    /// The underlying option's payoff.
    pub const fn daughter_payoff(&self) -> PlainVanillaPayoff {
        self.daughter_payoff
    }

    /// The underlying option's exercise.
    pub const fn daughter_exercise(&self) -> &Exercise {
        &self.daughter_exercise
    }
}

impl crate::instrument::Instrument for CompoundOption {
    /// The option has expired once its own last exercise date is before
    /// `evaluation_date` (C++ `OneAssetOption::isExpired`).
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.mother_exercise.last_date()? < evaluation_date)
    }
}
