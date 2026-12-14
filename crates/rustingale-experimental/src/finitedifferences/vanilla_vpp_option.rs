//! Virtual power plant (`ql/experimental/finitedifferences/vanillavppoption.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_instruments::{Instrument, SwingExercise};
use rustingale_time::Date;

/// Technical data of a power plant; times are in exercise periods.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VppTerms {
    /// Units of fuel burnt for one unit of power.
    pub heat_rate: Real,
    /// Power generated in a period at minimum load.
    pub p_min: Real,
    /// Power generated in a period at maximum load.
    pub p_max: Real,
    /// Least number of periods the plant stays on.
    pub t_min_up: Size,
    /// Least number of periods the plant stays off.
    pub t_min_down: Size,
    /// Units of fuel burnt to start.
    pub start_up_fuel: Real,
    /// Fixed cost of a start.
    pub start_up_fix_cost: Real,
    /// Largest number of starts, if limited.
    pub max_starts: Option<Size>,
}

/// A power plant seen as an option on the spark spread
/// (`QuantLib::VanillaVPPOption`). Its results are
/// [`rustingale_instruments::OptionResults`].
///
/// In each period the plant is off or runs at its minimum or maximum load.
/// Not ported: C++'s limit of running hours, which none of its engines
/// supports.
#[derive(Debug, Clone, PartialEq)]
pub struct VanillaVppOption {
    terms: VppTerms,
    exercise: SwingExercise,
}

impl VanillaVppOption {
    /// Plant with `terms`, dispatched at each time of `exercise`.
    ///
    /// # Errors
    /// Returns an error unless the minimum times are positive, the loads
    /// satisfy `0 <= p_min <= p_max` and the heat rate and the start-up fuel
    /// are non-negative.
    pub fn new(terms: VppTerms, exercise: SwingExercise) -> Result<Self> {
        ql_require!(
            terms.t_min_up > 0 && terms.t_min_down > 0,
            "minimum up and down times must be positive"
        );
        ql_require!(
            0.0 <= terms.p_min && terms.p_min <= terms.p_max,
            "loads ({}, {}) must satisfy 0 <= p_min <= p_max",
            terms.p_min,
            terms.p_max
        );
        ql_require!(
            terms.heat_rate >= 0.0 && terms.start_up_fuel >= 0.0,
            "heat rate and start-up fuel must be non-negative"
        );
        Ok(Self { terms, exercise })
    }

    /// The technical data.
    #[must_use]
    pub const fn terms(&self) -> &VppTerms {
        &self.terms
    }

    /// The exercise times.
    #[must_use]
    pub const fn exercise(&self) -> &SwingExercise {
        &self.exercise
    }
}

impl Instrument for VanillaVppOption {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.exercise().last_date()? < evaluation_date)
    }
}
