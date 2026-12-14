//! Constrained optimization problem wrapper matching `ql/math/optimization/problem.hpp`.

use crate::array::Array;
use crate::optimization::constraint::Constraint;
use crate::optimization::cost_function::CostFunction;
use rustingale_core::{Real, Result, Size};

/// Constrained optimization problem (`QuantLib::Problem`).
///
/// Tracks the current parameter vector, function value, gradient squared norm,
/// and evaluation counters across an optimization run.
pub struct Problem<'a> {
    cost_function: &'a dyn CostFunction,
    constraint: &'a dyn Constraint,
    current_value: Array,
    function_value: Option<Real>,
    squared_norm: Option<Real>,
    function_evaluation: Size,
    gradient_evaluation: Size,
}

impl std::fmt::Debug for Problem<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Problem")
            .field("current_value", &self.current_value)
            .field("function_value", &self.function_value)
            .field("squared_norm", &self.squared_norm)
            .field("function_evaluation", &self.function_evaluation)
            .field("gradient_evaluation", &self.gradient_evaluation)
            .finish_non_exhaustive()
    }
}

impl<'a> Problem<'a> {
    /// Creates a new `Problem` from a [`CostFunction`], [`Constraint`], and initial guess.
    pub fn new(
        cost_function: &'a dyn CostFunction,
        constraint: &'a dyn Constraint,
        initial_value: Array,
    ) -> Self {
        Self {
            cost_function,
            constraint,
            current_value: initial_value,
            function_value: None,
            squared_norm: None,
            function_evaluation: 0,
            gradient_evaluation: 0,
        }
    }

    /// Resets evaluation counters and cached function/gradient values (without resetting `current_value`).
    pub fn reset(&mut self) {
        self.function_evaluation = 0;
        self.gradient_evaluation = 0;
        self.function_value = None;
        self.squared_norm = None;
    }

    /// Adds `n` to `function_evaluation`, for callers that evaluate
    /// [`cost_function`](Self::cost_function) directly (e.g. in parallel).
    pub(crate) const fn add_function_evaluations(&mut self, n: Size) {
        self.function_evaluation += n;
    }

    /// Evaluates the scalar cost function at `x` and increments `function_evaluation`.
    pub fn value(&mut self, x: &Array) -> Result<Real> {
        self.function_evaluation += 1;
        self.cost_function.value(x)
    }

    /// Evaluates the cost function values vector at `x` and increments `function_evaluation`.
    pub fn values(&mut self, x: &Array) -> Result<Array> {
        self.function_evaluation += 1;
        self.cost_function.values(x)
    }

    /// Evaluates the gradient at `x` into `grad_f` and increments `gradient_evaluation`.
    pub fn gradient(&mut self, grad_f: &mut Array, x: &Array) -> Result<()> {
        self.gradient_evaluation += 1;
        self.cost_function.gradient(grad_f, x)
    }

    /// Evaluates both scalar value and gradient at `x`, incrementing both evaluation counters.
    pub fn value_and_gradient(&mut self, grad_f: &mut Array, x: &Array) -> Result<Real> {
        self.function_evaluation += 1;
        self.gradient_evaluation += 1;
        self.cost_function.value_and_gradient(grad_f, x)
    }

    /// Returns a reference to the problem's [`Constraint`].
    pub fn constraint(&self) -> &dyn Constraint {
        self.constraint
    }

    /// Returns a reference to the problem's [`CostFunction`].
    pub fn cost_function(&self) -> &dyn CostFunction {
        self.cost_function
    }

    /// Updates `current_value`.
    pub fn set_current_value(&mut self, current_value: Array) {
        self.current_value = current_value;
    }

    /// Current parameter vector.
    pub fn current_value(&self) -> &Array {
        &self.current_value
    }

    /// Updates cached `function_value`.
    pub fn set_function_value(&mut self, function_value: Real) {
        self.function_value = Some(function_value);
    }

    /// Cached scalar cost function value at the current iterate (or `Real::NAN` if unset).
    pub fn function_value(&self) -> Real {
        self.function_value.unwrap_or(Real::NAN)
    }

    /// Updates cached `gradient_norm_value` (squared Euclidean norm of gradient).
    pub fn set_gradient_norm_value(&mut self, squared_norm: Real) {
        self.squared_norm = Some(squared_norm);
    }

    /// Cached squared norm of gradient at the current iterate (or `Real::NAN` if unset).
    pub fn gradient_norm_value(&self) -> Real {
        self.squared_norm.unwrap_or(Real::NAN)
    }

    /// Number of cost function evaluations performed since [`reset`](Self::reset).
    pub const fn function_evaluation(&self) -> Size {
        self.function_evaluation
    }

    /// Number of gradient evaluations performed since [`reset`](Self::reset).
    pub const fn gradient_evaluation(&self) -> Size {
        self.gradient_evaluation
    }
}
