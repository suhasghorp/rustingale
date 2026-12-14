//! Partial-time barrier option
//! (`ql/instruments/partialtimebarrieroption.hpp`).

use rustingale_core::{PlainVanillaPayoff, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

use crate::barrier_option::BarrierType;

/// When a partial-time barrier is monitored
/// (`QuantLib::PartialBarrier::Range`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PartialBarrierRange {
    /// From the start of the option's life to the cover event.
    Start,
    /// From the cover event to the exercise date; a knock-out needs the
    /// barrier to be hit or crossed, from either side, whatever the
    /// underlying is worth when the monitoring starts.
    EndB1,
    /// From the cover event to the exercise date; the option is knocked out
    /// at once if the underlying is on the wrong side of the barrier when
    /// the monitoring starts.
    EndB2,
}

/// Barrier option whose barrier is monitored for part of its life, up to or
/// from a cover event (`QuantLib::PartialTimeBarrierOption`).
///
/// C++ checks the cover event's date when an engine prices the option; here
/// the constructor does.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PartialTimeBarrierOption {
    barrier_type: BarrierType,
    barrier_range: PartialBarrierRange,
    barrier: Real,
    rebate: Real,
    cover_event_date: Date,
    payoff: PlainVanillaPayoff,
    exercise: Exercise,
}

impl PartialTimeBarrierOption {
    /// Barrier option with `payoff` and `exercise`, its `barrier` monitored
    /// over `barrier_range`.
    ///
    /// # Errors
    /// Returns an error if the barrier or the strike is not positive, or if
    /// the cover event is not before the last exercise date.
    pub fn new(
        barrier_type: BarrierType,
        barrier_range: PartialBarrierRange,
        barrier: Real,
        rebate: Real,
        cover_event_date: Date,
        payoff: PlainVanillaPayoff,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(barrier > 0.0, "barrier must be positive");
        ql_require!(payoff.strike() > 0.0, "strike must be positive");
        ql_require!(
            cover_event_date < exercise.last_date()?,
            "cover event date equal or later than exercise date"
        );
        Ok(Self {
            barrier_type,
            barrier_range,
            barrier,
            rebate,
            cover_event_date,
            payoff,
            exercise,
        })
    }

    /// The barrier type.
    pub const fn barrier_type(&self) -> BarrierType {
        self.barrier_type
    }

    /// When the barrier is monitored.
    pub const fn barrier_range(&self) -> PartialBarrierRange {
        self.barrier_range
    }

    /// The barrier level.
    pub const fn barrier(&self) -> Real {
        self.barrier
    }

    /// The rebate.
    pub const fn rebate(&self) -> Real {
        self.rebate
    }

    /// The date the monitoring stops or starts.
    pub const fn cover_event_date(&self) -> Date {
        self.cover_event_date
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

impl crate::instrument::Instrument for PartialTimeBarrierOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}
