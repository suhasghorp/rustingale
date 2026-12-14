//! Chooser options (`ql/instruments/simplechooseroption.hpp`,
//! `ql/instruments/complexchooseroption.hpp`).
//!
//! C++ checks the dates when an engine prices the option; here the
//! constructors check them, so an option that exists is valid.

use rustingale_core::{Real, Result, ql_require};
use rustingale_time::{Date, Exercise};

/// Option whose holder chooses, on the choosing date, whether it is a call
/// or a put, both with the same strike and exercise
/// (`QuantLib::SimpleChooserOption`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleChooserOption {
    choosing_date: Date,
    strike: Real,
    exercise: Exercise,
}

impl SimpleChooserOption {
    /// Chooser struck at `strike`, chosen on `choosing_date`.
    ///
    /// # Errors
    /// Returns an error if `choosing_date` is not before the exercise date.
    pub fn new(choosing_date: Date, strike: Real, exercise: Exercise) -> Result<Self> {
        ql_require!(
            choosing_date < exercise.last_date()?,
            "choosing date later than or equal to maturity date"
        );
        Ok(Self {
            choosing_date,
            strike,
            exercise,
        })
    }

    /// The date the holder chooses call or put.
    pub const fn choosing_date(&self) -> Date {
        self.choosing_date
    }

    /// The strike of both the call and the put.
    pub const fn strike(&self) -> Real {
        self.strike
    }

    /// The exercise of both the call and the put.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

/// Option whose holder chooses, on the choosing date, between a call and a
/// put with their own strikes and exercises
/// (`QuantLib::ComplexChooserOption`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplexChooserOption {
    choosing_date: Date,
    strike_call: Real,
    strike_put: Real,
    exercise_call: Exercise,
    exercise_put: Exercise,
}

impl ComplexChooserOption {
    /// Chooser between a call struck at `strike_call` exercised per
    /// `exercise_call`, and a put struck at `strike_put` exercised per
    /// `exercise_put`, chosen on `choosing_date`.
    ///
    /// # Errors
    /// Returns an error if `choosing_date` is not before both exercise
    /// dates.
    pub fn new(
        choosing_date: Date,
        strike_call: Real,
        strike_put: Real,
        exercise_call: Exercise,
        exercise_put: Exercise,
    ) -> Result<Self> {
        ql_require!(
            choosing_date < exercise_call.last_date()?,
            "choosing date later than or equal to Call maturity date"
        );
        ql_require!(
            choosing_date < exercise_put.last_date()?,
            "choosing date later than or equal to Put maturity date"
        );
        Ok(Self {
            choosing_date,
            strike_call,
            strike_put,
            exercise_call,
            exercise_put,
        })
    }

    /// The date the holder chooses call or put.
    pub const fn choosing_date(&self) -> Date {
        self.choosing_date
    }

    /// The call's strike.
    pub const fn strike_call(&self) -> Real {
        self.strike_call
    }

    /// The put's strike.
    pub const fn strike_put(&self) -> Real {
        self.strike_put
    }

    /// The call's exercise.
    pub const fn exercise_call(&self) -> &Exercise {
        &self.exercise_call
    }

    /// The put's exercise.
    pub const fn exercise_put(&self) -> &Exercise {
        &self.exercise_put
    }
}

impl crate::instrument::Instrument for SimpleChooserOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

impl crate::instrument::Instrument for ComplexChooserOption {
    /// The option has expired once both its call's and its put's last
    /// exercise dates are before `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if an exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .exercise_call
            .last_date()?
            .max(self.exercise_put.last_date()?)
            < evaluation_date)
    }
}
