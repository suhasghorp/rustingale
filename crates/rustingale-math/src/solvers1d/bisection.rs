//! Bisection 1-D solver matching `ql/math/solvers1d/bisection.hpp`.

use rustingale_core::{Real, Result, close};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error};

/// Bisection 1-D root-finding solver (`QuantLib::Bisection`).
///
/// Repeatedly halves the bracketing interval until the step size is below the requested
/// accuracy or the function value is close to zero.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bisection {
    config: SolverConfig,
}

impl_derivative_free_solver!(Bisection);

impl Bisection {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Orient the search so that f > 0 lies at root + dx.
        let mut dx = if state.fx_min < 0.0 {
            state.root = state.x_min;
            state.x_max - state.x_min
        } else {
            state.root = state.x_max;
            state.x_min - state.x_max
        };

        while state.evaluation_number <= state.max_evaluations {
            dx /= 2.0;
            let x_mid = state.root + dx;
            let f_mid = f(x_mid);
            state.evaluation_number += 1;
            if f_mid <= 0.0 {
                state.root = x_mid;
            }
            if dx.abs() < x_accuracy || close(f_mid, 0.0) {
                f(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
