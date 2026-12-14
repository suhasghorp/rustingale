//! Nonlinear least-squares problem and solver matching
//! `ql/math/optimization/leastsquare.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::matrix::{Matrix, transpose};
use crate::optimization::conjugate_gradient::ConjugateGradient;
use crate::optimization::constraint::Constraint;
use crate::optimization::cost_function::CostFunction;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{Real, Result, Size};

/// Abstract interface for nonlinear least-squares problems (`QuantLib::LeastSquareProblem`).
pub trait LeastSquareProblem: Send + Sync {
    /// Size of the problem (length of the target vector).
    fn size(&self) -> Size;

    /// Computes the target vector and the values of the function to fit at `x`.
    fn target_and_value(&self, x: &Array, target: &mut Array, fct2fit: &mut Array) -> Result<()>;

    /// Computes the target vector, the values of the function to fit, and the gradient matrix
    /// `grad_fct2fit` (`size x n`) at `x`.
    fn target_value_and_gradient(
        &self,
        x: &Array,
        grad_fct2fit: &mut Matrix,
        target: &mut Array,
        fct2fit: &mut Array,
    ) -> Result<()>;
}

/// [`CostFunction`] adapter wrapping a [`LeastSquareProblem`] (`QuantLib::LeastSquareFunction`).
pub struct LeastSquareFunction<'a> {
    lsp: &'a dyn LeastSquareProblem,
}

impl std::fmt::Debug for LeastSquareFunction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeastSquareFunction")
            .finish_non_exhaustive()
    }
}

impl<'a> LeastSquareFunction<'a> {
    /// Creates a `LeastSquareFunction` for `lsp`.
    pub const fn new(lsp: &'a dyn LeastSquareProblem) -> Self {
        Self { lsp }
    }
}

impl CostFunction for LeastSquareFunction<'_> {
    fn value(&self, x: &Array) -> Result<Real> {
        let m = self.lsp.size();
        let mut target = Array::new(m);
        let mut fct2fit = Array::new(m);
        self.lsp.target_and_value(x, &mut target, &mut fct2fit)?;
        let diff = &target - &fct2fit;
        Ok(dot_product(&diff, &diff))
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let m = self.lsp.size();
        let mut target = Array::new(m);
        let mut fct2fit = Array::new(m);
        self.lsp.target_and_value(x, &mut target, &mut fct2fit)?;
        let diff = &target - &fct2fit;
        Ok(&diff * &diff)
    }

    fn gradient(&self, grad_f: &mut Array, x: &Array) -> Result<()> {
        let m = self.lsp.size();
        let mut target = Array::new(m);
        let mut fct2fit = Array::new(m);
        let mut grad_fct2fit = Matrix::zeros(m, x.len());
        self.lsp
            .target_value_and_gradient(x, &mut grad_fct2fit, &mut target, &mut fct2fit)?;
        let diff = &target - &fct2fit;
        *grad_f = -2.0 * (transpose(&grad_fct2fit) * &diff);
        Ok(())
    }

    fn value_and_gradient(&self, grad_f: &mut Array, x: &Array) -> Result<Real> {
        let m = self.lsp.size();
        let mut target = Array::new(m);
        let mut fct2fit = Array::new(m);
        let mut grad_fct2fit = Matrix::zeros(m, x.len());
        self.lsp
            .target_value_and_gradient(x, &mut grad_fct2fit, &mut target, &mut fct2fit)?;
        let diff = &target - &fct2fit;
        *grad_f = -2.0 * (transpose(&grad_fct2fit) * &diff);
        Ok(dot_product(&diff, &diff))
    }
}

/// Nonlinear least-squares solver (`QuantLib::NonLinearLeastSquare`).
pub struct NonLinearLeastSquare<'a> {
    results: Array,
    initial_value: Array,
    resnorm: Real,
    exit_flag: EndCriteriaType,
    accuracy: Real,
    best_accuracy: Real,
    max_iterations: Size,
    nb_iterations: Size,
    om: Box<dyn OptimizationMethod>,
    constraint: &'a dyn Constraint,
}

impl std::fmt::Debug for NonLinearLeastSquare<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonLinearLeastSquare")
            .field("resnorm", &self.resnorm)
            .field("exit_flag", &self.exit_flag)
            .field("nb_iterations", &self.nb_iterations)
            .finish_non_exhaustive()
    }
}

impl<'a> NonLinearLeastSquare<'a> {
    /// Creates a `NonLinearLeastSquare` solver using [`ConjugateGradient`] by default.
    pub fn new(constraint: &'a dyn Constraint, accuracy: Real, max_iterations: Size) -> Self {
        Self::with_method(
            constraint,
            accuracy,
            max_iterations,
            Box::new(ConjugateGradient::default()),
        )
    }

    /// Creates a `NonLinearLeastSquare` solver with an explicit [`OptimizationMethod`].
    pub fn with_method(
        constraint: &'a dyn Constraint,
        accuracy: Real,
        max_iterations: Size,
        om: Box<dyn OptimizationMethod>,
    ) -> Self {
        Self {
            results: Array::default(),
            initial_value: Array::default(),
            resnorm: 0.0,
            exit_flag: EndCriteriaType::Unknown,
            accuracy,
            best_accuracy: 0.0,
            max_iterations,
            nb_iterations: 0,
            om,
            constraint,
        }
    }

    /// Sets the initial parameter vector.
    pub fn set_initial_value(&mut self, initial_value: Array) {
        self.initial_value = initial_value;
    }

    /// Solves the given [`LeastSquareProblem`] and returns a reference to the optimal parameters.
    pub fn perform(&mut self, ls_problem: &dyn LeastSquareProblem) -> Result<&Array> {
        let eps = self.accuracy;
        let lsf = LeastSquareFunction::new(ls_problem);
        let mut problem = Problem::new(&lsf, self.constraint, self.initial_value.clone());

        let max_stat = (self.max_iterations / 2).min(100);
        let ec = EndCriteria::new(self.max_iterations, Some(max_stat), eps, eps, Some(eps))?;
        self.exit_flag = self.om.minimize(&mut problem, &ec)?;

        self.results = problem.current_value().clone();
        self.resnorm = problem.function_value();
        self.best_accuracy = problem.function_value();

        Ok(&self.results)
    }

    /// Returns the solution vector from the last [`perform`](Self::perform) call.
    pub fn results(&self) -> &Array {
        &self.results
    }

    /// Returns the least-square residual norm.
    pub const fn residual_norm(&self) -> Real {
        self.resnorm
    }

    /// Returns the last function value.
    pub const fn last_value(&self) -> Real {
        self.best_accuracy
    }

    /// Returns the termination criterion from the last [`perform`](Self::perform) call.
    pub const fn exit_flag(&self) -> EndCriteriaType {
        self.exit_flag
    }

    /// Returns the performed number of iterations.
    pub const fn iterations_number(&self) -> Size {
        self.nb_iterations
    }
}
