//! Cliquet (ratchet) options (`ql/instruments/cliquetoption.hpp`).

use rustingale_core::{PercentageStrikePayoff, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise, ExerciseType};

/// A series of forward-starting options, each struck at a fixed fraction of
/// the spot at its start (`QuantLib::CliquetOption`).
///
/// The periods run from each reset date to the next, the last to the
/// exercise date. C++ checks the arguments when an engine prices the
/// option; here the constructor does. C++'s caps, floors, accrued coupon and
/// last fixing are never set by its instrument, and are left out.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CliquetOption {
    payoff: PercentageStrikePayoff,
    exercise: Exercise,
    reset_dates: Vec<Date>,
}

impl CliquetOption {
    /// Cliquet paying `payoff` over the periods between `reset_dates` and
    /// the European `exercise`'s date.
    ///
    /// # Errors
    /// Returns an error if the exercise is not European, the moneyness is
    /// not positive, or the reset dates are empty, unsorted, or not before
    /// the exercise date.
    pub fn new(
        payoff: PercentageStrikePayoff,
        exercise: Exercise,
        reset_dates: Vec<Date>,
    ) -> Result<Self> {
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        ql_require!(payoff.strike() > 0.0, "negative or zero moneyness given");
        ql_require!(!reset_dates.is_empty(), "no reset dates given");
        let maturity = exercise.last_date()?;
        ql_require!(
            reset_dates.iter().all(|&reset| reset < maturity),
            "reset date greater or equal to maturity"
        );
        ql_require!(
            reset_dates.windows(2).all(|pair| pair[0] < pair[1]),
            "unsorted reset dates"
        );
        Ok(Self {
            payoff,
            exercise,
            reset_dates,
        })
    }

    /// The payoff of each period.
    pub const fn payoff(&self) -> PercentageStrikePayoff {
        self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// The reset dates, sorted, all before the exercise date.
    pub fn reset_dates(&self) -> &[Date] {
        &self.reset_dates
    }
}

impl crate::instrument::Instrument for CliquetOption {
    /// The option has expired once its exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
