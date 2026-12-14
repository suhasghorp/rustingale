//! Barrier option on two assets
//! (`ql/instruments/twoassetbarrieroption.hpp`).

use rustingale_core::{PlainVanillaPayoff, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

use crate::barrier_option::BarrierType;

/// Option on a first asset, activated or cancelled when a second one touches
/// a barrier (`QuantLib::TwoAssetBarrierOption`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TwoAssetBarrierOption {
    barrier_type: BarrierType,
    barrier: Real,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl TwoAssetBarrierOption {
    /// Option with `payoff`, on the first asset, and `exercise`; `barrier`
    /// is on the second asset.
    ///
    /// # Errors
    /// Returns an error if the barrier or the strike is not positive.
    pub fn new(
        barrier_type: BarrierType,
        barrier: Real,
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(barrier > 0.0, "barrier must be positive");
        ql_require!(payoff.strike() > 0.0, "strike must be positive");
        Ok(Self {
            barrier_type,
            barrier,
            payoff,
            exercise,
        })
    }

    /// The barrier type.
    pub const fn barrier_type(&self) -> BarrierType {
        self.barrier_type
    }

    /// The barrier level, on the second asset.
    pub const fn barrier(&self) -> Real {
        self.barrier
    }

    /// The payoff, on the first asset.
    pub const fn payoff(&self) -> PlainVanillaPayoff {
        self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for TwoAssetBarrierOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
