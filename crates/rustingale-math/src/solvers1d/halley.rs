//! Halley 1-D solver matching `ql/math/solvers1d/halley.hpp`.

use rustingale_core::{Real, Result};

use super::{
    BracketOutcome, NewtonSafe, SecondDerivFunction1D, SolverConfig, SolverState,
    impl_solver_config_methods, max_evaluations_error,
};

/// Halley 1-D root-finding solver (`QuantLib::Halley`).
///
/// Third-order root-finding method using both the first and second derivatives,
/// automatically falling back to [`NewtonSafe`] if an iterate jumps outside the bracket.
/// Requires a [`SecondDerivFunction1D`] (or directly via [`Self::solve_fn_with_step`] /
/// [`Self::solve_fn_with_bracket`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Halley {
    config: SolverConfig,
}

impl_solver_config_methods!(Halley);

impl Halley {
    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// and expanding the bracket with initial step size `step`.
    pub fn solve_with_step<F>(
        &self,
        mut f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real>
    where
        F: SecondDerivFunction1D,
    {
        match self
            .config
            .bracket_with_step(|x| f.value(x), accuracy, guess, step)?
        {
            BracketOutcome::ExactRoot(root) => Ok(root),
            BracketOutcome::Bracketed { state, accuracy } => Self::solve_impl(state, f, accuracy),
        }
    }

    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// within the bracketing interval `[x_min, x_max]`.
    pub fn solve_with_bracket<F>(
        &self,
        mut f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: SecondDerivFunction1D,
    {
        match self
            .config
            .validate_bracket(|x| f.value(x), accuracy, guess, x_min, x_max)?
        {
            BracketOutcome::ExactRoot(root) => Ok(root),
            BracketOutcome::Bracketed { state, accuracy } => Self::solve_impl(state, f, accuracy),
        }
    }

    /// Convenience wrapper for [`Self::solve_with_step`] taking separate closures
    /// `f`, `df`, and `d2f` with full closure parameter type inference.
    pub fn solve_fn_with_step<F, DF, D2F>(
        &self,
        f: F,
        df: DF,
        d2f: D2F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
        DF: FnMut(Real) -> Real,
        D2F: FnMut(Real) -> Real,
    {
        self.solve_with_step((f, df, d2f), accuracy, guess, step)
    }

    /// Convenience wrapper for [`Self::solve_with_bracket`] taking separate closures
    /// `f`, `df`, and `d2f` with full closure parameter type inference.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn solve_fn_with_bracket<F, DF, D2F>(
        &self,
        f: F,
        df: DF,
        d2f: D2F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
        DF: FnMut(Real) -> Real,
        D2F: FnMut(Real) -> Real,
    {
        self.solve_with_bracket((f, df, d2f), accuracy, guess, x_min, x_max)
    }

    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: SecondDerivFunction1D,
    {
        loop {
            state.evaluation_number += 1;
            if state.evaluation_number > state.max_evaluations {
                break;
            }

            let fx = f.value(state.root);
            let f_prime = f.derivative(state.root);
            let lf = fx * f.second_derivative(state.root) / (f_prime * f_prime);
            let step = 1.0 / (1.0 - 0.5 * lf) * fx / f_prime;
            state.root -= step;

            // Jumped out of brackets, switch to NewtonSafe.
            if (state.x_min - state.root) * (state.root - state.x_max) < 0.0 {
                let mut s = NewtonSafe::new();
                s.set_max_evaluations(
                    state
                        .max_evaluations
                        .saturating_sub(state.evaluation_number),
                );
                return s.solve_with_bracket(
                    f,
                    x_accuracy,
                    state.root + step,
                    state.x_min,
                    state.x_max,
                );
            }

            if step.abs() < x_accuracy {
                f.value(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}
