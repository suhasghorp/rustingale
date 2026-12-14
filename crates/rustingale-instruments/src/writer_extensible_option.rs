//! Writer-extensible option (`ql/instruments/writerextensibleoption.hpp`).

use rustingale_core::{OptionType, PlainVanillaPayoff, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

/// Option extended to a later exercise date, with an amended strike, if it
/// is out of the money at the first (`QuantLib::WriterExtensibleOption`).
///
/// C++ checks the dates when an engine prices the option; here the
/// constructor does. C++ silently ignores the second payoff's type; here it
/// must be the first's.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WriterExtensibleOption {
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
    second_payoff: PlainVanillaPayoff,
    second_exercise: Exercise,
}

impl WriterExtensibleOption {
    /// Option with `payoff` and `exercise`, extended to `second_payoff` and
    /// `second_exercise` if out of the money.
    ///
    /// # Errors
    /// Returns an error if the second exercise is not later than the first,
    /// if one payoff is a call and the other a put, or if a strike is not
    /// positive.
    pub fn new(
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
        second_payoff: PlainVanillaPayoff,
        second_exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(
            second_exercise.last_date()? > exercise.last_date()?,
            "second exercise date is not later than the first"
        );
        ql_require!(
            payoff.option_type() == second_payoff.option_type(),
            "the two payoffs must both be calls or both be puts"
        );
        ql_require!(
            payoff.strike() > 0.0 && second_payoff.strike() > 0.0,
            "strikes must be positive"
        );
        Ok(Self {
            payoff,
            exercise,
            second_payoff,
            second_exercise,
        })
    }

    /// Call or put, before and after the extension.
    pub fn option_type(&self) -> OptionType {
        self.payoff.option_type()
    }

    /// The payoff at the first exercise date.
    pub const fn payoff(&self) -> PlainVanillaPayoff {
        self.payoff
    }

    /// The first exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// The payoff once extended (C++ `payoff2`).
    pub const fn second_payoff(&self) -> PlainVanillaPayoff {
        self.second_payoff
    }

    /// The exercise once extended (C++ `exercise2`).
    pub const fn second_exercise(&self) -> &Exercise {
        &self.second_exercise
    }
}

impl crate::instrument::Instrument for WriterExtensibleOption {
    /// The option has expired once its second exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the second exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.second_exercise.last_date()? < evaluation_date)
    }
}
