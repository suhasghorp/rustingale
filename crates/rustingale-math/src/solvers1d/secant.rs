//! Secant 1-D solver matching `ql/math/solvers1d/secant.hpp`.

use rustingale_core::{Real, Result, close};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error};

/// Secant 1-D root-finding solver (`QuantLib::Secant`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Secant {
    config: SolverConfig,
}

impl_derivative_free_solver!(Secant);

impl Secant {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Pick the bound with the smaller function value as the most recent guess.
        let (mut froot, mut xl, mut fl) = if state.fx_min.abs() < state.fx_max.abs() {
            state.root = state.x_min;
            (state.fx_min, state.x_max, state.fx_max)
        } else {
            state.root = state.x_max;
            (state.fx_max, state.x_min, state.fx_min)
        };

        while state.evaluation_number <= state.max_evaluations {
            let dx = (xl - state.root) * froot / (froot - fl);
            xl = state.root;
            fl = froot;
            state.root += dx;
            froot = f(state.root);
            state.evaluation_number += 1;
            if dx.abs() < x_accuracy || close(froot, 0.0) {
                return Ok(state.root);
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
