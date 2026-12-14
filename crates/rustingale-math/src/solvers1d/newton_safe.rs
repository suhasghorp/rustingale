//! Safe (bracketed) Newton 1-D solver matching `ql/math/solvers1d/newtonsafe.hpp`.

use rustingale_core::{Real, Result, Size, ql_require};

use super::{
    BracketOutcome, DerivFunction1D, DerivSolver1D, SolverConfig, SolverState,
    impl_solver_config_methods, max_evaluations_error,
};

/// Safe (bracketed) Newton 1-D root-finding solver (`QuantLib::NewtonSafe`).
///
/// Combines Newton-Raphson iterations with bisection fallback whenever a Newton step
/// would leave the bracket or fail to decrease rapidly enough. Requires the function's
/// first derivative via [`DerivFunction1D`] (or directly via [`Self::solve_fn_with_step`] /
/// [`Self::solve_fn_with_bracket`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NewtonSafe {
    config: SolverConfig,
}

impl_solver_config_methods!(NewtonSafe);

impl NewtonSafe {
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
        F: DerivFunction1D,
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
        F: DerivFunction1D,
    {
        match self
            .config
            .validate_bracket(|x| f.value(x), accuracy, guess, x_min, x_max)?
        {
            BracketOutcome::ExactRoot(root) => Ok(root),
            BracketOutcome::Bracketed { state, accuracy } => Self::solve_impl(state, f, accuracy),
        }
    }

    /// Convenience wrapper for [`Self::solve_with_step`] taking separate closures `f` and `df`
    /// with full closure parameter type inference.
    pub fn solve_fn_with_step<F, DF>(
        &self,
        f: F,
        df: DF,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
        DF: FnMut(Real) -> Real,
    {
        self.solve_with_step((f, df), accuracy, guess, step)
    }

    /// Convenience wrapper for [`Self::solve_with_bracket`] taking separate closures `f` and `df`
    /// with full closure parameter type inference.
    pub fn solve_fn_with_bracket<F, DF>(
        &self,
        f: F,
        df: DF,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: FnMut(Real) -> Real,
        DF: FnMut(Real) -> Real,
    {
        self.solve_with_bracket((f, df), accuracy, guess, x_min, x_max)
    }

    fn solve_impl<F>(mut state: SolverState, mut f: F, x_accuracy: Real) -> Result<Real>
    where
        F: DerivFunction1D,
    {
        // Orient the search so that f(xl) < 0.
        let (mut xl, mut xh) = if state.fx_min < 0.0 {
            (state.x_min, state.x_max)
        } else {
            (state.x_max, state.x_min)
        };

        // The "stepsize before last" (x_max - x_min > 0 is verified during bracketing).
        let mut dxold = state.x_max - state.x_min;
        // And the last step.
        let mut dx = dxold;

        let mut froot = f.value(state.root);
        let mut dfroot = f.derivative(state.root);
        ql_require!(
            !dfroot.is_nan(),
            "NewtonSafe requires function's derivative"
        );
        state.evaluation_number += 1;

        while state.evaluation_number <= state.max_evaluations {
            // Bisect if (out of range || not decreasing fast enough).
            if (((state.root - xh) * dfroot - froot) * ((state.root - xl) * dfroot - froot) > 0.0)
                || ((2.0 * froot).abs() > (dxold * dfroot).abs())
            {
                dxold = dx;
                dx = (xh - xl) / 2.0;
                state.root = xl + dx;
            } else {
                dxold = dx;
                dx = froot / dfroot;
                state.root -= dx;
            }
            // Convergence criterion.
            if dx.abs() < x_accuracy {
                f.value(state.root);
                state.evaluation_number += 1;
                return Ok(state.root);
            }
            froot = f.value(state.root);
            dfroot = f.derivative(state.root);
            state.evaluation_number += 1;
            if froot < 0.0 {
                xl = state.root;
            } else {
                xh = state.root;
            }
        }

        Err(max_evaluations_error(state.max_evaluations))
    }
}

impl DerivSolver1D for NewtonSafe {
    #[inline]
    fn max_evaluations(&self) -> Size {
        self.max_evaluations()
    }

    #[inline]
    fn set_max_evaluations(&mut self, evaluations: Size) {
        self.set_max_evaluations(evaluations);
    }

    #[inline]
    fn lower_bound(&self) -> Option<Real> {
        self.lower_bound()
    }

    #[inline]
    fn set_lower_bound(&mut self, lower_bound: Real) {
        self.set_lower_bound(lower_bound);
    }

    #[inline]
    fn upper_bound(&self) -> Option<Real> {
        self.upper_bound()
    }

    #[inline]
    fn set_upper_bound(&mut self, upper_bound: Real) {
        self.set_upper_bound(upper_bound);
    }

    #[inline]
    fn solve_with_step<F>(&self, f: F, accuracy: Real, guess: Real, step: Real) -> Result<Real>
    where
        F: DerivFunction1D,
    {
        self.solve_with_step(f, accuracy, guess, step)
    }

    #[inline]
    fn solve_with_bracket<F>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: DerivFunction1D,
    {
        self.solve_with_bracket(f, accuracy, guess, x_min, x_max)
    }
}
