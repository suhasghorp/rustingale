//! Option on a credit default swap (`ql/experimental/credit/cdsoption.{hpp,cpp}`).

use rustingale_cashflows::CashFlow;
use rustingale_core::{Rate, Real, Result, ql_require};
use rustingale_instruments::{CreditDefaultSwap, Instrument, InstrumentResults, ProtectionSide};
use rustingale_time::{Date, Exercise, ExerciseType};

/// European option to enter a credit default swap (`QuantLib::CdsOption`).
///
/// The option is a payer if the underlying buys protection and a receiver if
/// it sells it. If it knocks out, a default before the exercise ends it;
/// otherwise the holder of a payer is still paid the protection.
#[derive(Debug, Clone)]
pub struct CdsOption {
    swap: CreditDefaultSwap,
    exercise: Exercise,
    knocks_out: bool,
}

impl CdsOption {
    /// Option on `swap` that knocks out on a default before `exercise`.
    ///
    /// # Errors
    /// Returns an error if the swap has an upfront, or does not start after
    /// the exercise, or the exercise is not European.
    pub fn new(swap: CreditDefaultSwap, exercise: Exercise) -> Result<Self> {
        ql_require!(
            swap.upfront().is_none(),
            "underlying must be running-spread only"
        );
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not a European option"
        );
        ql_require!(
            swap.coupons()[0].date() > exercise.last_date()?,
            "underlying CDS should start after option maturity"
        );
        Ok(Self {
            swap,
            exercise,
            knocks_out: true,
        })
    }

    /// The same option, paying the protection on a default before the
    /// exercise.
    ///
    /// # Errors
    /// Returns an error if the underlying sells protection: receiver options
    /// must knock out.
    pub fn without_knock_out(mut self) -> Result<Self> {
        ql_require!(
            self.swap.side() == ProtectionSide::Buyer,
            "receiver CDS options must knock out"
        );
        self.knocks_out = false;
        Ok(self)
    }

    /// The underlying swap.
    pub const fn underlying(&self) -> &CreditDefaultSwap {
        &self.swap
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Whether a default before the exercise ends the option.
    pub const fn knocks_out(&self) -> bool {
        self.knocks_out
    }
}

impl Instrument for CdsOption {
    /// Expired once the exercise date is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? <= evaluation_date)
    }
}

/// The value of a [`CdsOption`] (`CdsOption::results`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CdsOptionResults {
    /// The net present value.
    pub value: Real,
    /// The value of the underlying's premium leg per unit of spread.
    pub risky_annuity: Real,
    /// The fair spread of the underlying.
    pub atm_rate: Rate,
}

impl InstrumentResults for CdsOptionResults {
    fn npv(&self) -> Real {
        self.value
    }
}
