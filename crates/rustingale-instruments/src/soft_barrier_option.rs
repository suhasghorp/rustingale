//! Soft-barrier option (`ql/instruments/softbarrieroption.hpp`).

use rustingale_core::{PlainVanillaPayoff, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

use crate::barrier_option::BarrierType;

/// Option knocked in or out in proportion to how far the underlying goes
/// into a barrier range (`QuantLib::SoftBarrierOption`).
///
/// It is worth the average, over the range, of the options with a hard
/// barrier. C++ checks the barriers when its engine prices the option; here
/// the constructor does.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SoftBarrierOption {
    barrier_type: BarrierType,
    barrier_lo: Real,
    barrier_hi: Real,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl SoftBarrierOption {
    /// Option with `payoff` and `exercise` and a barrier that goes from
    /// `barrier_lo` to `barrier_hi`.
    ///
    /// # Errors
    /// Returns an error if a barrier or the strike is not positive, or if
    /// the low barrier is above the high one.
    pub fn new(
        barrier_type: BarrierType,
        barrier_lo: Real,
        barrier_hi: Real,
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(
            barrier_lo > 0.0 && barrier_hi > 0.0,
            "barrier levels must be positive"
        );
        ql_require!(
            barrier_hi >= barrier_lo,
            "upper barrier must be greater than or equal to lower barrier"
        );
        ql_require!(payoff.strike() > 0.0, "strike must be positive");
        Ok(Self {
            barrier_type,
            barrier_lo,
            barrier_hi,
            payoff,
            exercise,
        })
    }

    /// The barrier type.
    pub const fn barrier_type(&self) -> BarrierType {
        self.barrier_type
    }

    /// The low end of the barrier range.
    pub const fn barrier_lo(&self) -> Real {
        self.barrier_lo
    }

    /// The high end of the barrier range.
    pub const fn barrier_hi(&self) -> Real {
        self.barrier_hi
    }

    /// The payoff.
    pub const fn payoff(&self) -> PlainVanillaPayoff {
        self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for SoftBarrierOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
