//! Single-barrier option (`ql/instruments/barrieroption.hpp`,
//! `ql/instruments/barriertype.hpp`).

use std::fmt;

use rustingale_core::{OptionType, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

/// Where the barrier sits and what touching it does (`QuantLib::Barrier::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BarrierType {
    /// Below the spot; touching it activates the option.
    DownIn,
    /// Above the spot; touching it activates the option.
    UpIn,
    /// Below the spot; touching it cancels the option.
    DownOut,
    /// Above the spot; touching it cancels the option.
    UpOut,
}

impl BarrierType {
    /// Whether the barrier is below the spot.
    pub const fn is_down(self) -> bool {
        matches!(self, Self::DownIn | Self::DownOut)
    }

    /// Whether touching the barrier activates (rather than cancels) the option.
    pub const fn is_knock_in(self) -> bool {
        matches!(self, Self::DownIn | Self::UpIn)
    }

    /// Whether `underlying` is beyond `barrier` (C++
    /// `BarrierOption::engine::triggered`): strictly below a down barrier,
    /// strictly above an up one.
    pub fn triggered(self, barrier: Real, underlying: Real) -> bool {
        if self.is_down() {
            underlying < barrier
        } else {
            underlying > barrier
        }
    }
}

impl fmt::Display for BarrierType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DownIn => "Down-and-in",
            Self::UpIn => "Up-and-in",
            Self::DownOut => "Down-and-out",
            Self::UpOut => "Up-and-out",
        })
    }
}

/// Option activated or cancelled when the underlying touches a barrier
/// (`QuantLib::BarrierOption`).
///
/// The rebate is paid when a knock-out option is cancelled (at the hit), or
/// at expiry when a knock-in option was never activated. C++'s
/// `QuantoBarrierOption` is this instrument priced by a
/// [`QuantoEngine`](../rustingale_engines/struct.QuantoEngine.html).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BarrierOption {
    barrier_type: BarrierType,
    barrier: Real,
    rebate: Real,
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl BarrierOption {
    /// Barrier option with `payoff` and `exercise`.
    pub fn new(
        barrier_type: BarrierType,
        barrier: Real,
        rebate: Real,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Self {
        Self {
            barrier_type,
            barrier,
            rebate,
            payoff: payoff.into(),
            exercise,
        }
    }

    /// Creates a [`BarrierOption`], validating barrier and rebate levels.
    ///
    /// # Errors
    /// Returns an error if `barrier` is not positive/finite or `rebate` is non-finite.
    pub fn try_new(
        barrier_type: BarrierType,
        barrier: Real,
        rebate: Real,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(
            barrier.is_finite() && barrier > 0.0,
            "barrier level must be positive and finite: {barrier}"
        );
        ql_require!(rebate.is_finite(), "rebate must be finite: {rebate}");
        Ok(Self::new(barrier_type, barrier, rebate, payoff, exercise))
    }

    /// The barrier type.
    pub const fn barrier_type(&self) -> BarrierType {
        self.barrier_type
    }

    /// The barrier level.
    pub const fn barrier(&self) -> Real {
        self.barrier
    }

    /// The rebate.
    pub const fn rebate(&self) -> Real {
        self.rebate
    }

    /// The payoff.
    pub const fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Call or put.
    pub fn option_type(&self) -> OptionType {
        self.payoff.option_type()
    }

    /// The strike.
    pub fn strike(&self) -> Real {
        self.payoff.strike()
    }

    /// Whether `underlying` is beyond the barrier (see
    /// [`BarrierType::triggered`]).
    pub fn triggered(&self, underlying: Real) -> bool {
        self.barrier_type.triggered(self.barrier, underlying)
    }
}

impl crate::instrument::Instrument for BarrierOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> rustingale_core::Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

impl crate::instrument::OneAssetOption for BarrierOption {
    fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}
