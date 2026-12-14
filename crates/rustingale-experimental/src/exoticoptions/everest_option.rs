//! Everest option (`ql/experimental/exoticoptions/everestoption.{hpp,cpp}`).

use rustingale_core::{QlError, Rate, Real, Result, ql_require};
use rustingale_instruments::{Instrument, InstrumentResults, OptionResults};
use rustingale_time::{Date, Exercise, ExerciseType};

/// Option on several assets that pays the performance of the worst one, plus
/// a guaranteed rate, on a notional (`QuantLib::EverestOption`).
///
/// At maturity it pays `notional (1 + min_i (S_i(T)/S_i(0) - 1) + guarantee)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EverestOption {
    notional: Real,
    guarantee: Rate,
    exercise: Exercise,
}

impl EverestOption {
    /// Option on `notional` with the guaranteed rate `guarantee`, paid at
    /// the European `exercise`.
    ///
    /// # Errors
    /// Returns an error if the notional is zero or the exercise is not
    /// European. C++ takes any exercise and uses its last date.
    pub fn new(notional: Real, guarantee: Rate, exercise: Exercise) -> Result<Self> {
        ql_require!(notional != 0.0, "null notional given");
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not a European option"
        );
        Ok(Self {
            notional,
            guarantee,
            exercise,
        })
    }

    /// The notional.
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// The rate paid on top of the worst performance.
    pub const fn guarantee(&self) -> Rate {
        self.guarantee
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl Instrument for EverestOption {
    /// The option has expired once its exercise date is before
    /// `evaluation_date`.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

/// Results of an Everest option (`QuantLib::EverestOption::results`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EverestOptionResults {
    /// Value and error estimate.
    pub results: OptionResults,
    /// Expected return on the notional at maturity, none once expired.
    pub expected_yield: Option<Rate>,
}

impl EverestOptionResults {
    /// Expected return on the notional at maturity (C++ `yield()`).
    ///
    /// # Errors
    /// Returns an error if the engine did not provide it.
    pub fn expected_yield(&self) -> Result<Rate> {
        self.expected_yield
            .ok_or_else(|| QlError::InvalidOperation("yield not provided".into()))
    }
}

impl InstrumentResults for EverestOptionResults {
    fn npv(&self) -> Real {
        self.results.value
    }
}
