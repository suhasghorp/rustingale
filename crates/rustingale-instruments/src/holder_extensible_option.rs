//! Holder-extensible option (`ql/instruments/holderextensibleoption.hpp`).

use rustingale_core::{PlainVanillaPayoff, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

/// Option its holder can extend, at expiry and for a premium, to a later
/// date and another strike (`QuantLib::HolderExtensibleOption`).
///
/// C++ also takes an option type that nothing reads: the payoff's is used,
/// so here only the payoff is given. C++ checks the terms when an engine
/// prices the option; here the constructor does. C++ lets the two expiries
/// coincide, though its message says otherwise; here they cannot.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HolderExtensibleOption {
    premium: Real,
    second_expiry_date: Date,
    second_strike: Real,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl HolderExtensibleOption {
    /// Option with `payoff` and `exercise` that its holder can extend, for
    /// `premium`, to `second_expiry_date` and `second_strike`.
    ///
    /// # Errors
    /// Returns an error if the premium or a strike is not positive, or if
    /// the second expiry is not after the first.
    pub fn new(
        premium: Real,
        second_expiry_date: Date,
        second_strike: Real,
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(premium > 0.0, "the extension premium must be positive");
        ql_require!(payoff.strike() > 0.0, "strike must be positive");
        ql_require!(second_strike > 0.0, "second strike must be positive");
        ql_require!(
            second_expiry_date > exercise.last_date()?,
            "extended date is earlier than or equal to first maturity date"
        );
        Ok(Self {
            premium,
            second_expiry_date,
            second_strike,
            payoff,
            exercise,
        })
    }

    /// The premium paid to extend the option.
    pub const fn premium(&self) -> Real {
        self.premium
    }

    /// The expiry of the extended option.
    pub const fn second_expiry_date(&self) -> Date {
        self.second_expiry_date
    }

    /// The strike of the extended option.
    pub const fn second_strike(&self) -> Real {
        self.second_strike
    }

    /// The payoff at the first expiry; its type is also the extended option's.
    pub const fn payoff(&self) -> PlainVanillaPayoff {
        self.payoff
    }

    /// The exercise at the first expiry.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for HolderExtensibleOption {
    /// The option has expired once its first exercise date is before
    /// `evaluation_date` (C++ `OneAssetOption::isExpired`).
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
