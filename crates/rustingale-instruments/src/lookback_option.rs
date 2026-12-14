//! Continuous lookback options (`ql/instruments/lookbackoption.hpp`).
//!
//! C++ checks the arguments when an engine prices the option; here the
//! constructors check them, so an option that exists is valid. A floating
//! lookback has no strike, so it takes an [`OptionType`] where C++ takes a
//! `FloatingTypePayoff`; a fixed one takes a [`PlainVanillaPayoff`], the only
//! payoff C++'s engines accept.

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, Result, ql_require};
use rustingale_time::{Date, Exercise, ExerciseType};

/// Checks a prior extremum (C++'s `arguments::validate`).
fn check_minmax(minmax: Real) -> Result<()> {
    ql_require!(
        minmax >= 0.0,
        "nonnegative prior extremum required: {minmax} not allowed"
    );
    Ok(())
}

/// Checks that a partial-time option's `exercise` is European and its
/// lookback `date` not after expiry.
fn check_partial(exercise: &Exercise, date: Date) -> Result<()> {
    ql_require!(
        exercise.exercise_type() == ExerciseType::European,
        "only european style option are supported"
    );
    ql_require!(
        date <= exercise.last_date()?,
        "lookback start date must be earlier than exercise date"
    );
    Ok(())
}

/// Floating-strike lookback option, monitored continuously
/// (`QuantLib::ContinuousFloatingLookbackOption`).
///
/// A call pays the final spot minus the minimum, a put the maximum minus the
/// final spot. `minmax` is the extremum observed so far: the minimum for a
/// call, the maximum for a put.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousFloatingLookbackOption {
    minmax: Real,
    option_type: OptionType,
    exercise: Exercise,
}

impl ContinuousFloatingLookbackOption {
    /// Option of `option_type` with the extremum `minmax` observed so far.
    ///
    /// # Errors
    /// Returns an error if `minmax` is negative.
    pub fn new(minmax: Real, option_type: OptionType, exercise: Exercise) -> Result<Self> {
        check_minmax(minmax)?;
        Ok(Self {
            minmax,
            option_type,
            exercise,
        })
    }

    /// The extremum observed so far.
    pub const fn minmax(&self) -> Real {
        self.minmax
    }

    /// Call or put.
    pub const fn option_type(&self) -> OptionType {
        self.option_type
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

/// Fixed-strike lookback option, monitored continuously
/// (`QuantLib::ContinuousFixedLookbackOption`).
///
/// A call pays the maximum minus the strike, a put the strike minus the
/// minimum. `minmax` is the extremum observed so far: the maximum for a
/// call, the minimum for a put.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousFixedLookbackOption {
    minmax: Real,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl ContinuousFixedLookbackOption {
    /// Option paying `payoff` on the extremum, with `minmax` observed so far.
    ///
    /// # Errors
    /// Returns an error if `minmax` is negative.
    pub fn new(minmax: Real, payoff: PlainVanillaPayoff, exercise: Exercise) -> Result<Self> {
        check_minmax(minmax)?;
        Ok(Self {
            minmax,
            payoff,
            exercise,
        })
    }

    /// The extremum observed so far.
    pub const fn minmax(&self) -> Real {
        self.minmax
    }

    /// The payoff.
    pub const fn payoff(&self) -> &PlainVanillaPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

/// Partial-time floating-strike lookback option
/// (`QuantLib::ContinuousPartialFloatingLookbackOption`; Heynen and Kat,
/// 1994).
///
/// The extremum is observed from today to `lookback_period_end` only, and
/// the strike is `lambda` times it: a call pays the final spot minus
/// `lambda` times the minimum, a put `lambda` times the maximum minus the
/// final spot.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousPartialFloatingLookbackOption {
    minmax: Real,
    lambda: Real,
    lookback_period_end: Date,
    option_type: OptionType,
    exercise: Exercise,
}

impl ContinuousPartialFloatingLookbackOption {
    /// Option of `option_type` observing the extremum until
    /// `lookback_period_end`, with `minmax` observed so far.
    ///
    /// # Errors
    /// Returns an error if `minmax` is negative, the exercise is not
    /// European, `lookback_period_end` is after expiry, or `lambda` is below
    /// one for a call or above one for a put.
    pub fn new(
        minmax: Real,
        lambda: Real,
        lookback_period_end: Date,
        option_type: OptionType,
        exercise: Exercise,
    ) -> Result<Self> {
        check_minmax(minmax)?;
        check_partial(&exercise, lookback_period_end)?;
        match option_type {
            OptionType::Call => ql_require!(
                lambda >= 1.0,
                "lambda should be greater than or equal to 1 for calls"
            ),
            OptionType::Put => ql_require!(
                lambda <= 1.0,
                "lambda should be smaller than or equal to 1 for puts"
            ),
        }
        Ok(Self {
            minmax,
            lambda,
            lookback_period_end,
            option_type,
            exercise,
        })
    }

    /// The extremum observed so far.
    pub const fn minmax(&self) -> Real {
        self.minmax
    }

    /// The factor on the extremum giving the strike.
    pub const fn lambda(&self) -> Real {
        self.lambda
    }

    /// The end of the lookback period.
    pub const fn lookback_period_end(&self) -> Date {
        self.lookback_period_end
    }

    /// Call or put.
    pub const fn option_type(&self) -> OptionType {
        self.option_type
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

/// Partial-time fixed-strike lookback option
/// (`QuantLib::ContinuousPartialFixedLookbackOption`; Heynen and Kat,
/// 1994).
///
/// The extremum is observed from `lookback_period_start` to expiry: a call
/// pays its maximum minus the strike, a put the strike minus its minimum.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousPartialFixedLookbackOption {
    lookback_period_start: Date,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl ContinuousPartialFixedLookbackOption {
    /// Option paying `payoff` on the extremum observed from
    /// `lookback_period_start`.
    ///
    /// # Errors
    /// Returns an error if the exercise is not European or
    /// `lookback_period_start` is after expiry.
    pub fn new(
        lookback_period_start: Date,
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
    ) -> Result<Self> {
        check_partial(&exercise, lookback_period_start)?;
        Ok(Self {
            lookback_period_start,
            payoff,
            exercise,
        })
    }

    /// The start of the lookback period.
    pub const fn lookback_period_start(&self) -> Date {
        self.lookback_period_start
    }

    /// The payoff.
    pub const fn payoff(&self) -> &PlainVanillaPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

macro_rules! expires_on_last_exercise {
    ($($option:ty),*) => {$(
        impl crate::instrument::Instrument for $option {
            /// The option has expired once its last exercise date is before
            /// `evaluation_date`.
            ///
            /// # Errors
            /// Returns an error if the exercise has no dates.
            fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
                Ok(self.exercise.last_date()? < evaluation_date)
            }
        }
    )*};
}

expires_on_last_exercise!(
    ContinuousFloatingLookbackOption,
    ContinuousFixedLookbackOption,
    ContinuousPartialFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption
);
