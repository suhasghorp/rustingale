//! Safe (bracketed) Newton 1-D solver with finite-difference derivatives matching
//! `ql/math/solvers1d/finitedifferencenewtonsafe.hpp`.

use rustingale_core::{Real, Result, close_n};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error};

/// Safe (bracketed) Newton 1-D solver using finite-difference derivatives
/// (`QuantLib::FiniteDifferenceNewtonSafe`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FiniteDifferenceNewtonSafe {
    config: SolverConfig,
}

impl_derivative_free_solver!(FiniteDifferenceNewtonSafe);

impl FiniteDifferenceNewtonSafe {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Orient the search so that f(xl) < 0.
        let (mut xl, mut xh) = if state.fx_min < 0.0 {
            (state.x_min, state.x_max)
        } else {
            (state.x_max, state.x_min)
        };

        let mut froot = f(state.root);
        state.evaluation_number += 1;
        // First-order finite-difference derivative.
        let mut dfroot = if state.x_max - state.root < state.root - state.x_min {
            (state.fx_max - froot) / (state.x_max - state.root)
        } else {
            (state.fx_min - froot) / (state.x_min - state.root)
        };

        // x_max - x_min > 0 is verified during bracketing.
        let mut dx = state.x_max - state.x_min;
        while state.evaluation_number <= state.max_evaluations {
            let mut frootold = froot;
            let mut rootold = state.root;
            let dxold = dx;
            // Bisect if (out of range || not decreasing fast enough).
            if (((state.root - xh) * dfroot - froot) * ((state.root - xl) * dfroot - froot) > 0.0)
                || ((2.0 * froot).abs() > (dxold * dfroot).abs())
            {
                dx = (xh - xl) / 2.0;
                state.root = xl + dx;
                // If the root estimate just computed is close to the previous one,
                // calculate dfroot using xh rather than rootold (xl would be just as good).
                if close_n(state.root, rootold, 2500) {
                    rootold = xh;
                    frootold = f(xh);
                }
            } else {
                // Newton step.
                dx = froot / dfroot;
                state.root -= dx;
            }

            // Convergence criterion.
            if dx.abs() < x_accuracy {
                return Ok(state.root);
            }

            froot = f(state.root);
            state.evaluation_number += 1;
            dfroot = (frootold - froot) / (rootold - state.root);

            if froot < 0.0 {
                xl = state.root;
            } else {
                xh = state.root;
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
