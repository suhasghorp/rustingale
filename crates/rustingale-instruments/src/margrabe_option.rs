//! Option to exchange one asset for another
//! (`ql/instruments/margrabeoption.hpp`).

use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_time::{Date, Exercise};

use crate::instrument::InstrumentResults;
use crate::option_results::OptionResults;

/// Option to receive `q1` units of the first asset for `q2` units of the
/// second (`QuantLib::MargrabeOption`): it pays `max(q1 S1 - q2 S2, 0)`.
///
/// C++ derives it from `MultiAssetOption` with a `NullPayoff`; here the
/// quantities are the whole payoff.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MargrabeOption {
    q1: u32,
    q2: u32,
    exercise: Exercise,
}

impl MargrabeOption {
    /// Option to receive `q1` of the first asset for `q2` of the second.
    ///
    /// # Errors
    /// Returns an error if a quantity is zero (C++'s `arguments::validate`).
    pub fn new(q1: u32, q2: u32, exercise: Exercise) -> Result<Self> {
        ql_require!(q1 > 0, "quantity of asset 1 must be positive");
        ql_require!(q2 > 0, "quantity of asset 2 must be positive");
        Ok(Self { q1, q2, exercise })
    }

    /// The quantity of the first asset received.
    pub const fn q1(&self) -> u32 {
        self.q1
    }

    /// The quantity of the second asset given.
    pub const fn q2(&self) -> u32 {
        self.q2
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for MargrabeOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

/// A Margrabe option's results: value and Greeks, plus the sensitivities to
/// each asset (`QuantLib::MargrabeOption::results`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MargrabeOptionResults {
    /// Value and Greeks.
    pub results: OptionResults,
    /// Sensitivity to the first asset's spot.
    pub delta1: Option<Real>,
    /// Sensitivity to the second asset's spot.
    pub delta2: Option<Real>,
    /// Second derivative in the first asset's spot.
    pub gamma1: Option<Real>,
    /// Second derivative in the second asset's spot.
    pub gamma2: Option<Real>,
}

fn provided(value: Option<Real>, name: &str) -> Result<Real> {
    value.ok_or_else(|| QlError::InvalidOperation(format!("{name} not provided")))
}

impl MargrabeOptionResults {
    /// The first asset's delta (C++ `delta1()`).
    ///
    /// # Errors
    /// Returns an error if the engine did not provide it.
    pub fn delta1(&self) -> Result<Real> {
        provided(self.delta1, "delta1")
    }

    /// The second asset's delta (C++ `delta2()`).
    ///
    /// # Errors
    /// Returns an error if the engine did not provide it.
    pub fn delta2(&self) -> Result<Real> {
        provided(self.delta2, "delta2")
    }

    /// The first asset's gamma (C++ `gamma1()`).
    ///
    /// # Errors
    /// Returns an error if the engine did not provide it.
    pub fn gamma1(&self) -> Result<Real> {
        provided(self.gamma1, "gamma1")
    }

    /// The second asset's gamma (C++ `gamma2()`).
    ///
    /// # Errors
    /// Returns an error if the engine did not provide it.
    pub fn gamma2(&self) -> Result<Real> {
        provided(self.gamma2, "gamma2")
    }
}

impl InstrumentResults for MargrabeOptionResults {
    fn npv(&self) -> Real {
        self.results.value
    }
}
