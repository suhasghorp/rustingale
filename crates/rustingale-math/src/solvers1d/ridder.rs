//! Ridder 1-D solver matching `ql/math/solvers1d/ridder.hpp`.

use rustingale_core::{QL_MIN_REAL, QlError, Real, Result, close};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error, sign};

/// Ridder 1-D root-finding solver (`QuantLib::Ridder`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ridder {
    config: SolverConfig,
}

impl_derivative_free_solver!(Ridder);

impl Ridder {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_acc: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Tests on Black-Scholes implied volatility show that Ridder's solver
        // actually provides an accuracy 100 times below promised.
        let x_accuracy = x_acc / 100.0;

        // Any highly unlikely value, to simplify logic below.
        state.root = QL_MIN_REAL;

        while state.evaluation_number <= state.max_evaluations {
            let x_mid = Real::midpoint(state.x_min, state.x_max);
            // First of two function evaluations per iteration.
            let fx_mid = f(x_mid);
            state.evaluation_number += 1;
            let s = (fx_mid * fx_mid - state.fx_min * state.fx_max).sqrt();
            if close(s, 0.0) {
                f(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
            // Updating formula.
            let next_root = x_mid
                + (x_mid - state.x_min)
                    * ((if state.fx_min >= state.fx_max {
                        1.0
                    } else {
                        -1.0
                    }) * fx_mid
                        / s);
            if (next_root - state.root).abs() <= x_accuracy {
                f(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }

            state.root = next_root;
            // Second of two function evaluations per iteration.
            let froot = f(state.root);
            state.evaluation_number += 1;
            if close(froot, 0.0) {
                return Ok(state.root);
            }

            // Bookkeeping to keep the root bracketed on next iteration.
            #[expect(
                clippy::float_cmp,
                reason = "copysign sign comparison against original float"
            )]
            if sign(fx_mid, froot) != fx_mid {
                state.x_min = x_mid;
                state.fx_min = fx_mid;
                state.x_max = state.root;
                state.fx_max = froot;
            } else if sign(state.fx_min, froot) != state.fx_min {
                state.x_max = state.root;
                state.fx_max = froot;
            } else if sign(state.fx_max, froot) != state.fx_max {
                state.x_min = state.root;
                state.fx_min = froot;
            } else {
                return Err(QlError::NotConverged("never get here.".to_owned()));
            }

            if (state.x_max - state.x_min).abs() <= x_accuracy {
                f(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
