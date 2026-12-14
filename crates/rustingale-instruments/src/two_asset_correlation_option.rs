//! Two-asset correlation option
//! (`ql/instruments/twoassetcorrelationoption.hpp`).

use rustingale_core::{OptionType, Real, Result, ql_require};
use rustingale_time::{Date, Exercise};

/// Option on a second asset that pays only if the first is also in the money
/// against its own strike (`QuantLib::TwoAssetCorrelationOption`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TwoAssetCorrelationOption {
    option_type: OptionType,
    strike1: Real,
    strike2: Real,
    exercise: Exercise,
}

impl TwoAssetCorrelationOption {
    /// Option of type `option_type` that pays on the second asset against
    /// `strike2` if the first is in the money against `strike1`.
    ///
    /// # Errors
    /// Returns an error if a strike is not positive.
    pub fn new(
        option_type: OptionType,
        strike1: Real,
        strike2: Real,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(strike1 > 0.0 && strike2 > 0.0, "strikes must be positive");
        Ok(Self {
            option_type,
            strike1,
            strike2,
            exercise,
        })
    }

    /// Call or put, on both assets.
    pub const fn option_type(&self) -> OptionType {
        self.option_type
    }

    /// The strike the first asset is compared to.
    pub const fn strike1(&self) -> Real {
        self.strike1
    }

    /// The strike of the payoff, on the second asset.
    pub const fn strike2(&self) -> Real {
        self.strike2
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for TwoAssetCorrelationOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
