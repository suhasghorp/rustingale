//! False-position (regula falsi) 1-D solver matching `ql/math/solvers1d/falseposition.hpp`.

use rustingale_core::{Real, Result, close};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error};

/// False-position (regula falsi) 1-D root-finding solver (`QuantLib::FalsePosition`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FalsePosition {
    config: SolverConfig,
}

impl_derivative_free_solver!(FalsePosition);

impl FalsePosition {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Identify the limits so that xl corresponds to the low side (f(xl) < 0).
        let (mut xl, mut fl, mut xh, mut fh) = if state.fx_min < 0.0 {
            (state.x_min, state.fx_min, state.x_max, state.fx_max)
        } else {
            (state.x_max, state.fx_max, state.x_min, state.fx_min)
        };

        while state.evaluation_number <= state.max_evaluations {
            // Increment with respect to latest value.
            state.root = xl + (xh - xl) * fl / (fl - fh);
            let froot = f(state.root);
            state.evaluation_number += 1;
            let del = if froot < 0.0 {
                // Replace appropriate limit.
                let del = xl - state.root;
                xl = state.root;
                fl = froot;
                del
            } else {
                let del = xh - state.root;
                xh = state.root;
                fh = froot;
                del
            };
            // Convergence criterion.
            if del.abs() < x_accuracy || close(froot, 0.0) {
                return Ok(state.root);
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
