//! Step condition of a swing option
//! (`ql/methods/finitedifferences/stepconditions/fdmsimpleswingcondition.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Result, Size, Time, ql_require};
use rustingale_math::Array;

use super::meshers::FdmMesher;
use super::schemes::FdmInnerValueCalculator;
use super::tridiagonal_operator::StepCondition;

/// At each exercise time, takes the payoff and moves to one more exercise
/// used where that is better (`QuantLib::FdmSimpleSwingCondition`).
///
/// The coordinate along the swing direction counts the exercises used; its
/// largest value is the largest number of exercises.
#[derive(Clone)]
pub struct FdmSimpleSwingCondition {
    exercise_times: Vec<Time>,
    mesher: Arc<dyn FdmMesher>,
    calculator: Arc<dyn FdmInnerValueCalculator>,
    swing_direction: Size,
    min_exercises: Size,
}

impl std::fmt::Debug for FdmSimpleSwingCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmSimpleSwingCondition")
            .field("exercise_times", &self.exercise_times)
            .field("swing_direction", &self.swing_direction)
            .field("min_exercises", &self.min_exercises)
            .finish_non_exhaustive()
    }
}

impl FdmSimpleSwingCondition {
    /// Condition paying `calculator`'s inner value at each of the increasing
    /// `exercise_times`, with at least `min_exercises` exercises.
    ///
    /// # Errors
    /// Returns an error if `mesher` has no direction `swing_direction`.
    pub fn new(
        exercise_times: Vec<Time>,
        mesher: Arc<dyn FdmMesher>,
        calculator: Arc<dyn FdmInnerValueCalculator>,
        swing_direction: Size,
        min_exercises: Size,
    ) -> Result<Self> {
        ql_require!(
            swing_direction < mesher.layout().dim().len(),
            "swing direction ({swing_direction}) too large"
        );
        Ok(Self {
            exercise_times,
            mesher,
            calculator,
            swing_direction,
            min_exercises,
        })
    }
}

impl StepCondition for FdmSimpleSwingCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        // a tolerance, as the stopping times are merged with `close`
        let Some(index) = self
            .exercise_times
            .iter()
            .position(|e| (e - t).abs() < 1.0e-12)
        else {
            return Ok(());
        };
        let layout = self.mesher.layout();
        ql_require!(layout.size() == a.len(), "inconsistent array dimensions");
        let exercises_left = self.exercise_times.len() - index;
        let max_exercises = layout.dim()[self.swing_direction] - 1;
        let spacing = layout.spacing()[self.swing_direction];
        // in this order the value with one more exercise is still the old one
        layout.try_for_each_point(|iter| {
            let used = iter.coordinates()[self.swing_direction];
            if used < max_exercises {
                let i = iter.index();
                let exercised = a[i + spacing] + self.calculator.inner_value(iter, t)?;
                if a[i] < exercised || used + exercises_left <= self.min_exercises {
                    a[i] = exercised;
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}
