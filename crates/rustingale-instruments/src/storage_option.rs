//! Storage option (`ql/instruments/vanillastorageoption.hpp`).

use rustingale_core::{Real, Result, ql_require};
use rustingale_time::{Date, Exercise, ExerciseType};

/// The right to trade a commodity into and out of a storage
/// (`QuantLib::VanillaStorageOption`).
///
/// On each exercise date up to `change_rate` units can be bought or sold at
/// the spot price, within the storage's `capacity`. What is left at the end
/// is sold. Its results are [`crate::OptionResults`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanillaStorageOption {
    exercise: Exercise,
    capacity: Real,
    load: Real,
    change_rate: Real,
}

impl VanillaStorageOption {
    /// Storage of `capacity` units holding `load` of them.
    ///
    /// # Errors
    /// Returns an error unless the exercise is Bermudan, the capacity and
    /// the change rate are positive, and the load is non-negative and, like
    /// the change rate, at most the capacity.
    pub fn new(exercise: Exercise, capacity: Real, load: Real, change_rate: Real) -> Result<Self> {
        ql_require!(
            exercise.exercise_type() == ExerciseType::Bermudan,
            "Bermudan exercise supported only"
        );
        ql_require!(
            capacity > 0.0 && change_rate > 0.0 && load >= 0.0,
            "positive capacity, load and change rate required"
        );
        ql_require!(
            load <= capacity && change_rate <= capacity,
            "the load ({load}) and the change rate ({change_rate}) must not exceed the capacity \
             ({capacity})"
        );
        Ok(Self {
            exercise,
            capacity,
            load,
            change_rate,
        })
    }

    /// The exercise dates.
    #[must_use]
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// The most units the storage holds.
    #[must_use]
    pub const fn capacity(&self) -> Real {
        self.capacity
    }

    /// The units held now.
    #[must_use]
    pub const fn load(&self) -> Real {
        self.load
    }

    /// The most units traded on a date.
    #[must_use]
    pub const fn change_rate(&self) -> Real {
        self.change_rate
    }
}

impl crate::instrument::Instrument for VanillaStorageOption {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
