//! Brent 1-D solver matching `ql/math/solvers1d/brent.hpp`.

use rustingale_core::{QL_EPSILON, Real, Result, close};

use super::{SolverConfig, SolverState, impl_derivative_free_solver, max_evaluations_error, sign};

/// Brent 1-D root-finding solver (`QuantLib::Brent`).
///
/// Combines inverse quadratic interpolation, secant steps, and bisection fallback
/// to guarantee bracketed superlinear convergence.
///
/// # Examples
///
/// ```
/// use rustingale_math::{Brent, Solver1D};
///
/// let solver = Brent::default();
/// let root = solver.solve_with_bracket(|x| x * x - 2.0, 1e-12, 1.5, 1.0, 2.0)?;
/// assert!((root - std::f64::consts::SQRT_2).abs() < 1e-12);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Brent {
    config: SolverConfig,
}

impl_derivative_free_solver!(Brent);

impl Brent {
    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
    {
        // Start with root (which equals the guess) on one side of the bracket
        // and both x_min and x_max on the other.
        let mut froot = f(state.root);
        state.evaluation_number += 1;
        if froot * state.fx_min < 0.0 {
            state.x_max = state.x_min;
            state.fx_max = state.fx_min;
        } else {
            state.x_min = state.x_max;
            state.fx_min = state.fx_max;
        }
        let mut d = state.root - state.x_max;
        let mut e = d;

        while state.evaluation_number <= state.max_evaluations {
            if (froot > 0.0 && state.fx_max > 0.0) || (froot < 0.0 && state.fx_max < 0.0) {
                // Rename x_min, root, x_max and adjust bounds.
                state.x_max = state.x_min;
                state.fx_max = state.fx_min;
                d = state.root - state.x_min;
                e = d;
            }
            if state.fx_max.abs() < froot.abs() {
                state.x_min = state.root;
                state.root = state.x_max;
                state.x_max = state.x_min;
                state.fx_min = froot;
                froot = state.fx_max;
                state.fx_max = state.fx_min;
            }
            // Convergence check.
            let x_acc1 = 2.0 * QL_EPSILON * state.root.abs() + 0.5 * x_accuracy;
            let x_mid = (state.x_max - state.root) / 2.0;
            if x_mid.abs() <= x_acc1 || close(froot, 0.0) {
                f(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
            if e.abs() >= x_acc1 && state.fx_min.abs() > froot.abs() {
                // Attempt inverse quadratic interpolation.
                let s = froot / state.fx_min;
                let (mut p, mut q) = if close(state.x_min, state.x_max) {
                    (2.0 * x_mid * s, 1.0 - s)
                } else {
                    let q_val = state.fx_min / state.fx_max;
                    let r = froot / state.fx_max;
                    (
                        s * (2.0 * x_mid * q_val * (q_val - r)
                            - (state.root - state.x_min) * (r - 1.0)),
                        (q_val - 1.0) * (r - 1.0) * (s - 1.0),
                    )
                };
                if p > 0.0 {
                    q = -q; // Check whether in bounds.
                }
                p = p.abs();
                let min1 = 3.0 * x_mid * q - (x_acc1 * q).abs();
                let min2 = (e * q).abs();
                let bound = if min1 < min2 { min1 } else { min2 };
                if 2.0 * p < bound {
                    e = d; // Accept interpolation.
                    d = p / q;
                } else {
                    d = x_mid; // Interpolation failed, use bisection.
                    e = d;
                }
            } else {
                // Bounds decreasing too slowly, use bisection.
                d = x_mid;
                e = d;
            }
            state.x_min = state.root;
            state.fx_min = froot;
            if d.abs() > x_acc1 {
                state.root += d;
            } else {
                state.root += sign(x_acc1, x_mid);
            }
            froot = f(state.root);
            state.evaluation_number += 1;
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
