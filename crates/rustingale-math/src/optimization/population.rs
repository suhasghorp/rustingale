//! What the optimizers that move a population of points have in common.

use crate::array::Array;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::problem::Problem;
use rustingale_core::{Real, Result, Size, ql_require};

/// The lower and upper bounds of the problem's constraint.
///
/// # Errors
/// Returns an error if they are not finite, in number or in distance.
pub(super) fn finite_bounds(problem: &Problem<'_>) -> Result<(Array, Array)> {
    let start = problem.current_value();
    let lower = problem.constraint().lower_bound(start);
    let upper = problem.constraint().upper_bound(start);
    ql_require!(!start.is_empty(), "no parameters given");
    ql_require!(
        lower.len() == start.len() && upper.len() == start.len(),
        "the constraint has bounds for {} parameters, not {}",
        lower.len(),
        start.len()
    );
    ql_require!(
        lower
            .iter()
            .zip(&upper)
            .all(|(l, u)| l <= u && (u - l).is_finite()),
        "this optimizer needs a constraint with finite bounds"
    );
    Ok((lower, upper))
}

/// The best point found so far, and the count of iterations.
pub(super) struct Population {
    best: Option<(Array, Real)>,
    iteration: Size,
    stationary: Size,
    max_iterations: Size,
    max_stationary: Size,
}

impl Population {
    pub(super) const fn new(end_criteria: &EndCriteria) -> Self {
        Self {
            best: None,
            iteration: 0,
            stationary: 0,
            max_iterations: end_criteria.max_iterations(),
            max_stationary: end_criteria.max_stationary_state_iterations(),
        }
    }

    /// The value at `x`, or infinity if it isn't a number.
    pub(super) fn evaluate(&mut self, problem: &mut Problem<'_>, x: &Array) -> Result<Real> {
        let value = problem.value(x)?;
        let value = if value.is_nan() {
            Real::INFINITY
        } else {
            value
        };
        if self.best.as_ref().is_none_or(|(_, best)| value < *best) {
            self.best = Some((x.clone(), value));
            self.stationary = 0;
        }
        Ok(value)
    }

    /// Whether to do another iteration.
    pub(super) const fn next_iteration(&mut self) -> bool {
        self.iteration += 1;
        self.stationary += 1;
        self.iteration <= self.max_iterations && self.stationary <= self.max_stationary
    }

    /// Sets the best point as the solution, and says why the optimization stopped.
    pub(super) fn finish(self, problem: &mut Problem<'_>) -> EndCriteriaType {
        if let Some((x, value)) = self.best {
            problem.set_current_value(x);
            problem.set_function_value(value);
        }
        if self.iteration > self.max_iterations {
            EndCriteriaType::MaxIterations
        } else {
            EndCriteriaType::StationaryPoint
        }
    }
}
