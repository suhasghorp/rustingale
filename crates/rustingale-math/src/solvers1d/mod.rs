//! One-dimensional root-finding solvers matching `ql/math/solver1d.hpp` and `ql/math/solvers1d/`.
//!
//! # Architecture
//!
//! All solvers share QuantLib's bracketing, domain-bound enforcement, accuracy clamping,
//! and maximum-evaluation guard logic via an internal `SolverConfig`:
//!
//! - **Derivative-free solvers** ([`Bisection`], [`Brent`], [`FalsePosition`], [`Ridder`],
//!   [`Secant`], [`FiniteDifferenceNewtonSafe`]) accept any `FnMut(Real) -> Real` closure and
//!   implement [`Solver1D`].
//! - **First-derivative solvers** ([`Newton`], [`NewtonSafe`]) accept any [`DerivFunction1D`]
//!   (including `(f, df)` closure tuples) as well as direct `(f, df)` closure convenience methods
//!   (`solve_fn_with_step`, `solve_fn_with_bracket`), and implement [`DerivSolver1D`].
//! - **Second-derivative solver** ([`Halley`]) accepts any [`SecondDerivFunction1D`]
//!   (including `(f, df, d2f)` closure tuples) as well as direct `(f, df, d2f)` closure
//!   convenience methods (`solve_fn_with_step`, `solve_fn_with_bracket`).
//!
//! All solver types are lightweight, `Copy`, `Send + Sync`, and take `&self` during solving so
//! a configured solver instance can be reused safely across calls and threads.

pub mod bisection;
pub mod brent;
pub mod false_position;
pub mod finite_difference_newton_safe;
pub mod halley;
pub mod newton;
pub mod newton_safe;
pub mod ridder;
pub mod secant;

pub use bisection::Bisection;
pub use brent::Brent;
pub use false_position::FalsePosition;
pub use finite_difference_newton_safe::FiniteDifferenceNewtonSafe;
pub use halley::Halley;
pub use newton::Newton;
pub use newton_safe::NewtonSafe;
pub use ridder::Ridder;
pub use secant::Secant;

use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, close, ql_require};

/// Default maximum number of function evaluations (`MAX_FUNCTION_EVALUATIONS = 100`).
pub const MAX_FUNCTION_EVALUATIONS: Size = 100;

/// Common interface for derivative-free 1-D root-finding solvers.
pub trait Solver1D {
    /// Returns the maximum number of function evaluations allowed.
    fn max_evaluations(&self) -> Size;

    /// Sets the maximum number of function evaluations allowed.
    fn set_max_evaluations(&mut self, evaluations: Size);

    /// Returns the enforced lower bound for the function domain, if any.
    fn lower_bound(&self) -> Option<Real>;

    /// Sets and enforces the lower bound for the function domain.
    fn set_lower_bound(&mut self, lower_bound: Real);

    /// Returns the enforced upper bound for the function domain, if any.
    fn upper_bound(&self) -> Option<Real>;

    /// Sets and enforces the upper bound for the function domain.
    fn set_upper_bound(&mut self, upper_bound: Real);

    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// and expanding the bracket with initial step size `step`.
    fn solve_with_step<F>(&self, f: F, accuracy: Real, guess: Real, step: Real) -> Result<Real>
    where
        F: FnMut(Real) -> Real;

    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// within the bracketing interval `[x_min, x_max]`.
    fn solve_with_bracket<F>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: FnMut(Real) -> Real;
}

/// One-dimensional function supplying both value $f(x)$ and first derivative $f'(x)$.
///
/// Implemented automatically for closure pairs `(F, DF)` and triples `(F, DF, D2F)`.
pub trait DerivFunction1D {
    /// Evaluates the function value $f(x)$.
    fn value(&mut self, x: Real) -> Real;

    /// Evaluates the first derivative $f'(x)$.
    fn derivative(&mut self, x: Real) -> Real;
}

impl<F, DF> DerivFunction1D for (F, DF)
where
    F: FnMut(Real) -> Real,
    DF: FnMut(Real) -> Real,
{
    #[inline]
    fn value(&mut self, x: Real) -> Real {
        (self.0)(x)
    }

    #[inline]
    fn derivative(&mut self, x: Real) -> Real {
        (self.1)(x)
    }
}

impl<F, DF, D2F> DerivFunction1D for (F, DF, D2F)
where
    F: FnMut(Real) -> Real,
    DF: FnMut(Real) -> Real,
    D2F: FnMut(Real) -> Real,
{
    #[inline]
    fn value(&mut self, x: Real) -> Real {
        (self.0)(x)
    }

    #[inline]
    fn derivative(&mut self, x: Real) -> Real {
        (self.1)(x)
    }
}

/// One-dimensional function supplying value $f(x)$, first derivative $f'(x)$,
/// and second derivative $f''(x)$.
///
/// Implemented automatically for closure triples `(F, DF, D2F)`.
pub trait SecondDerivFunction1D: DerivFunction1D {
    /// Evaluates the second derivative $f''(x)$.
    fn second_derivative(&mut self, x: Real) -> Real;
}

impl<F, DF, D2F> SecondDerivFunction1D for (F, DF, D2F)
where
    F: FnMut(Real) -> Real,
    DF: FnMut(Real) -> Real,
    D2F: FnMut(Real) -> Real,
{
    #[inline]
    fn second_derivative(&mut self, x: Real) -> Real {
        (self.2)(x)
    }
}

/// Common interface for 1-D root-finding solvers that require the first derivative
/// ([`Newton`], [`NewtonSafe`]).
pub trait DerivSolver1D {
    /// Returns the maximum number of function evaluations allowed.
    fn max_evaluations(&self) -> Size;

    /// Sets the maximum number of function evaluations allowed.
    fn set_max_evaluations(&mut self, evaluations: Size);

    /// Returns the enforced lower bound for the function domain, if any.
    fn lower_bound(&self) -> Option<Real>;

    /// Sets and enforces the lower bound for the function domain.
    fn set_lower_bound(&mut self, lower_bound: Real);

    /// Returns the enforced upper bound for the function domain, if any.
    fn upper_bound(&self) -> Option<Real>;

    /// Sets and enforces the upper bound for the function domain.
    fn set_upper_bound(&mut self, upper_bound: Real);

    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// and expanding the bracket with initial step size `step`.
    fn solve_with_step<F>(&self, f: F, accuracy: Real, guess: Real, step: Real) -> Result<Real>
    where
        F: DerivFunction1D;

    /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
    /// within the bracketing interval `[x_min, x_max]`.
    fn solve_with_bracket<F>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>
    where
        F: DerivFunction1D;
}

/// Shared configuration stored by every 1-D solver.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct SolverConfig {
    pub(crate) max_evaluations: Size,
    pub(crate) lower_bound: Option<Real>,
    pub(crate) upper_bound: Option<Real>,
}

impl Default for SolverConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SolverConfig {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            max_evaluations: MAX_FUNCTION_EVALUATIONS,
            lower_bound: None,
            upper_bound: None,
        }
    }

    #[inline]
    pub(crate) fn enforce_bounds(&self, x: Real) -> Real {
        if let Some(lb) = self.lower_bound
            && x < lb
        {
            return lb;
        }
        if let Some(ub) = self.upper_bound
            && x > ub
        {
            return ub;
        }
        x
    }

    /// Bracketing routine corresponding to `Solver1D::solve(f, accuracy, guess, step)`.
    pub(crate) fn bracket_with_step<F>(
        &self,
        mut f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<BracketOutcome>
    where
        F: FnMut(Real) -> Real,
    {
        const GROWTH_FACTOR: Real = 1.6;
        ql_require!(accuracy > 0.0, "accuracy ({accuracy}) must be positive");
        let accuracy = accuracy.max(QL_EPSILON);

        let mut flipflop: i32 = -1;

        let root = guess;
        let mut fx_max = f(root);

        // Monotonically increasing bias, as in optionValue(volatility).
        let (mut x_min, mut x_max, mut fx_min);
        if close(fx_max, 0.0) {
            return Ok(BracketOutcome::ExactRoot(root));
        } else if fx_max > 0.0 {
            x_min = self.enforce_bounds(root - step);
            fx_min = f(x_min);
            x_max = root;
        } else {
            x_min = root;
            fx_min = fx_max;
            x_max = self.enforce_bounds(root + step);
            fx_max = f(x_max);
        }

        let mut evaluation_number: Size = 2;
        while evaluation_number <= self.max_evaluations {
            if fx_min * fx_max <= 0.0 {
                if close(fx_min, 0.0) {
                    return Ok(BracketOutcome::ExactRoot(x_min));
                }
                if close(fx_max, 0.0) {
                    return Ok(BracketOutcome::ExactRoot(x_max));
                }
                let root = Real::midpoint(x_max, x_min);
                return Ok(BracketOutcome::Bracketed {
                    state: SolverState {
                        root,
                        x_min,
                        x_max,
                        fx_min,
                        fx_max,
                        max_evaluations: self.max_evaluations,
                        evaluation_number,
                    },
                    accuracy,
                });
            }
            if fx_min.abs() < fx_max.abs() {
                x_min = self.enforce_bounds(x_min + GROWTH_FACTOR * (x_min - x_max));
                fx_min = f(x_min);
            } else if fx_min.abs() > fx_max.abs() {
                x_max = self.enforce_bounds(x_max + GROWTH_FACTOR * (x_max - x_min));
                fx_max = f(x_max);
            } else if flipflop == -1 {
                x_min = self.enforce_bounds(x_min + GROWTH_FACTOR * (x_min - x_max));
                fx_min = f(x_min);
                evaluation_number += 1;
                flipflop = 1;
            } else if flipflop == 1 {
                x_max = self.enforce_bounds(x_max + GROWTH_FACTOR * (x_max - x_min));
                fx_max = f(x_max);
                flipflop = -1;
            }
            evaluation_number += 1;
        }

        Err(QlError::NotConverged(format!(
            "unable to bracket root in {} function evaluations (last bracket attempt: f[{x_min},{x_max}] -> [{fx_min},{fx_max}])",
            self.max_evaluations
        )))
    }

    /// Bracket validation routine corresponding to `Solver1D::solve(f, accuracy, guess, xMin, xMax)`.
    pub(crate) fn validate_bracket<F>(
        &self,
        mut f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<BracketOutcome>
    where
        F: FnMut(Real) -> Real,
    {
        ql_require!(accuracy > 0.0, "accuracy ({accuracy}) must be positive");
        let accuracy = accuracy.max(QL_EPSILON);

        ql_require!(
            x_min < x_max,
            "invalid range: x_min ({x_min}) >= x_max ({x_max})"
        );
        if let Some(lb) = self.lower_bound {
            ql_require!(x_min >= lb, "x_min ({x_min}) < enforced low bound ({lb})");
        }
        if let Some(ub) = self.upper_bound {
            ql_require!(x_max <= ub, "x_max ({x_max}) > enforced hi bound ({ub})");
        }

        let fx_min = f(x_min);
        if close(fx_min, 0.0) {
            return Ok(BracketOutcome::ExactRoot(x_min));
        }

        let fx_max = f(x_max);
        if close(fx_max, 0.0) {
            return Ok(BracketOutcome::ExactRoot(x_max));
        }

        let evaluation_number: Size = 2;

        ql_require!(
            fx_min * fx_max < 0.0,
            "root not bracketed: f[{x_min},{x_max}] -> [{fx_min:e},{fx_max:e}]"
        );

        ql_require!(guess > x_min, "guess ({guess}) < x_min ({x_min})");
        ql_require!(guess < x_max, "guess ({guess}) > x_max ({x_max})");

        Ok(BracketOutcome::Bracketed {
            state: SolverState {
                root: guess,
                x_min,
                x_max,
                fx_min,
                fx_max,
                max_evaluations: self.max_evaluations,
                evaluation_number,
            },
            accuracy,
        })
    }
}

/// Per-solve working state passed to concrete solver implementations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SolverState {
    pub(crate) root: Real,
    pub(crate) x_min: Real,
    pub(crate) x_max: Real,
    pub(crate) fx_min: Real,
    pub(crate) fx_max: Real,
    pub(crate) max_evaluations: Size,
    pub(crate) evaluation_number: Size,
}

/// Result of the bracketing / bracket-validation stage.
pub(crate) enum BracketOutcome {
    /// A root was already found at a bracket endpoint or the initial guess.
    ExactRoot(Real),
    /// A valid sign-changing bracket and initial guess were established.
    Bracketed { state: SolverState, accuracy: Real },
}

/// Transfers the sign of `b` onto `|a|`, matching Numerical Recipes / QuantLib `sign(a, b)`.
#[inline]
pub(crate) fn sign(a: Real, b: Real) -> Real {
    if b >= 0.0 { a.abs() } else { -a.abs() }
}

/// Formats the standard maximum-evaluations error.
#[inline]
pub(crate) fn max_evaluations_error(max_evaluations: Size) -> QlError {
    QlError::NotConverged(format!(
        "maximum number of function evaluations ({max_evaluations}) exceeded"
    ))
}

/// Generates consistent configuration constructors, getters, setters, and builder methods
/// for all 1-D solver types.
macro_rules! impl_solver_config_methods {
    ($solver:ident) => {
        impl Default for $solver {
            #[inline]
            fn default() -> Self {
                Self::new()
            }
        }

        impl $solver {
            /// Creates a new solver with default settings (`max_evaluations = 100`, no bounds).
            #[inline]
            pub const fn new() -> Self {
                Self {
                    config: crate::solvers1d::SolverConfig::new(),
                }
            }

            /// Returns the maximum number of function evaluations allowed.
            #[inline]
            pub const fn max_evaluations(&self) -> rustingale_core::Size {
                self.config.max_evaluations
            }

            /// Sets the maximum number of function evaluations allowed.
            #[inline]
            pub fn set_max_evaluations(&mut self, evaluations: rustingale_core::Size) {
                self.config.max_evaluations = evaluations;
            }

            /// Builder-style setter for the maximum number of function evaluations.
            #[inline]
            pub const fn with_max_evaluations(
                mut self,
                evaluations: rustingale_core::Size,
            ) -> Self {
                self.config.max_evaluations = evaluations;
                self
            }

            /// Returns the enforced lower bound for the function domain, if any.
            #[inline]
            pub const fn lower_bound(&self) -> Option<rustingale_core::Real> {
                self.config.lower_bound
            }

            /// Sets and enforces the lower bound for the function domain.
            #[inline]
            pub fn set_lower_bound(&mut self, lower_bound: rustingale_core::Real) {
                self.config.lower_bound = Some(lower_bound);
            }

            /// Builder-style setter for the enforced lower bound.
            #[inline]
            pub const fn with_lower_bound(mut self, lower_bound: rustingale_core::Real) -> Self {
                self.config.lower_bound = Some(lower_bound);
                self
            }

            /// Returns the enforced upper bound for the function domain, if any.
            #[inline]
            pub const fn upper_bound(&self) -> Option<rustingale_core::Real> {
                self.config.upper_bound
            }

            /// Sets and enforces the upper bound for the function domain.
            #[inline]
            pub fn set_upper_bound(&mut self, upper_bound: rustingale_core::Real) {
                self.config.upper_bound = Some(upper_bound);
            }

            /// Builder-style setter for the enforced upper bound.
            #[inline]
            pub const fn with_upper_bound(mut self, upper_bound: rustingale_core::Real) -> Self {
                self.config.upper_bound = Some(upper_bound);
                self
            }
        }
    };
}

/// Generates inherent `solve_with_step` / `solve_with_bracket` and [`Solver1D`] impl
/// for derivative-free solvers.
macro_rules! impl_derivative_free_solver {
    ($solver:ident) => {
        crate::solvers1d::impl_solver_config_methods!($solver);

        impl $solver {
            /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
            /// and expanding the bracket with initial step size `step`.
            pub fn solve_with_step<F>(
                &self,
                mut f: F,
                accuracy: rustingale_core::Real,
                guess: rustingale_core::Real,
                step: rustingale_core::Real,
            ) -> rustingale_core::Result<rustingale_core::Real>
            where
                F: FnMut(rustingale_core::Real) -> rustingale_core::Real,
            {
                match self
                    .config
                    .bracket_with_step(&mut f, accuracy, guess, step)?
                {
                    crate::solvers1d::BracketOutcome::ExactRoot(root) => Ok(root),
                    crate::solvers1d::BracketOutcome::Bracketed { state, accuracy } => {
                        Self::solve_impl(state, f, accuracy)
                    }
                }
            }

            /// Returns a zero of `f` determined to the given `accuracy`, starting from `guess`
            /// within the bracketing interval `[x_min, x_max]`.
            pub fn solve_with_bracket<F>(
                &self,
                mut f: F,
                accuracy: rustingale_core::Real,
                guess: rustingale_core::Real,
                x_min: rustingale_core::Real,
                x_max: rustingale_core::Real,
            ) -> rustingale_core::Result<rustingale_core::Real>
            where
                F: FnMut(rustingale_core::Real) -> rustingale_core::Real,
            {
                match self
                    .config
                    .validate_bracket(&mut f, accuracy, guess, x_min, x_max)?
                {
                    crate::solvers1d::BracketOutcome::ExactRoot(root) => Ok(root),
                    crate::solvers1d::BracketOutcome::Bracketed { state, accuracy } => {
                        Self::solve_impl(state, f, accuracy)
                    }
                }
            }
        }

        impl crate::solvers1d::Solver1D for $solver {
            #[inline]
            fn max_evaluations(&self) -> rustingale_core::Size {
                self.max_evaluations()
            }

            #[inline]
            fn set_max_evaluations(&mut self, evaluations: rustingale_core::Size) {
                self.set_max_evaluations(evaluations);
            }

            #[inline]
            fn lower_bound(&self) -> Option<rustingale_core::Real> {
                self.lower_bound()
            }

            #[inline]
            fn set_lower_bound(&mut self, lower_bound: rustingale_core::Real) {
                self.set_lower_bound(lower_bound);
            }

            #[inline]
            fn upper_bound(&self) -> Option<rustingale_core::Real> {
                self.upper_bound()
            }

            #[inline]
            fn set_upper_bound(&mut self, upper_bound: rustingale_core::Real) {
                self.set_upper_bound(upper_bound);
            }

            #[inline]
            fn solve_with_step<F>(
                &self,
                f: F,
                accuracy: rustingale_core::Real,
                guess: rustingale_core::Real,
                step: rustingale_core::Real,
            ) -> rustingale_core::Result<rustingale_core::Real>
            where
                F: FnMut(rustingale_core::Real) -> rustingale_core::Real,
            {
                self.solve_with_step(f, accuracy, guess, step)
            }

            #[inline]
            fn solve_with_bracket<F>(
                &self,
                f: F,
                accuracy: rustingale_core::Real,
                guess: rustingale_core::Real,
                x_min: rustingale_core::Real,
                x_max: rustingale_core::Real,
            ) -> rustingale_core::Result<rustingale_core::Real>
            where
                F: FnMut(rustingale_core::Real) -> rustingale_core::Real,
            {
                self.solve_with_bracket(f, accuracy, guess, x_min, x_max)
            }
        }
    };
}

pub(crate) use impl_derivative_free_solver;
pub(crate) use impl_solver_config_methods;
