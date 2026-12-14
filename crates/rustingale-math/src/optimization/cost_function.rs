//! Cost function and parameter transformation traits matching `ql/math/optimization/costfunction.hpp`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, ql_require};

/// Objective cost function interface for multi-dimensional optimization (`QuantLib::CostFunction`).
///
/// Implementors must provide [`values`](Self::values) (and may override [`value`](Self::value),
/// [`gradient`](Self::gradient), [`value_and_gradient`](Self::value_and_gradient),
/// [`jacobian`](Self::jacobian), [`values_and_jacobian`](Self::values_and_jacobian), and
/// [`finite_difference_epsilon`](Self::finite_difference_epsilon)).
pub trait CostFunction: Send + Sync {
    /// Computes the cost function values vector at `x`.
    fn values(&self, x: &Array) -> Result<Array>;

    /// Computes the scalar cost function value at `x`.
    ///
    /// Default implementation returns the RMS norm
    /// $\sqrt{\frac{1}{m}\sum_{i=1}^m v_i(x)^2}$ of [`values`](Self::values).
    fn value(&self, x: &Array) -> Result<Real> {
        let v = self.values(x)?;
        let n = v.len();
        ql_require!(n > 0, "cost function values vector is empty");
        let sum_sq: Real = v.iter().map(|&val| val * val).sum();
        Ok((sum_sq / (n as Real)).sqrt())
    }

    /// Computes the gradient $\nabla f(x)$ into `grad`.
    ///
    /// Default implementation uses central finite differences with step
    /// [`finite_difference_epsilon`](Self::finite_difference_epsilon).
    fn gradient(&self, grad: &mut Array, x: &Array) -> Result<()> {
        let eps = self.finite_difference_epsilon();
        let mut xx = x.clone();
        for i in 0..x.len() {
            xx[i] += eps;
            let fp = self.value(&xx)?;
            xx[i] -= 2.0 * eps;
            let fm = self.value(&xx)?;
            grad[i] = 0.5 * (fp - fm) / eps;
            xx[i] = x[i];
        }
        Ok(())
    }

    /// Computes both the scalar value $f(x)$ and gradient $\nabla f(x)$ into `grad`.
    fn value_and_gradient(&self, grad: &mut Array, x: &Array) -> Result<Real> {
        self.gradient(grad, x)?;
        self.value(x)
    }

    /// Computes the Jacobian matrix $J(x)$ (`m x n`) of [`values`](Self::values) into `jac`.
    ///
    /// Default implementation uses central finite differences with step
    /// [`finite_difference_epsilon`](Self::finite_difference_epsilon).
    fn jacobian(&self, jac: &mut Matrix, x: &Array) -> Result<()> {
        let eps = self.finite_difference_epsilon();
        let mut xx = x.clone();
        for i in 0..x.len() {
            xx[i] += eps;
            let fp = self.values(&xx)?;
            xx[i] -= 2.0 * eps;
            let fm = self.values(&xx)?;
            for j in 0..fp.len() {
                jac[(j, i)] = 0.5 * (fp[j] - fm[j]) / eps;
            }
            xx[i] = x[i];
        }
        Ok(())
    }

    /// Computes both [`values`](Self::values) and [`jacobian`](Self::jacobian) at `x`.
    fn values_and_jacobian(&self, jac: &mut Matrix, x: &Array) -> Result<Array> {
        self.jacobian(jac, x)?;
        self.values(x)
    }

    /// Default step size for finite-difference derivatives (`1e-8`).
    fn finite_difference_epsilon(&self) -> Real {
        1e-8
    }
}

/// Closure-backed [`CostFunction`] (`QuantLib::SimpleCostFunction`).
pub struct SimpleCostFunction<F> {
    values_fn: F,
}

impl<F> std::fmt::Debug for SimpleCostFunction<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimpleCostFunction").finish_non_exhaustive()
    }
}

impl<F> SimpleCostFunction<F>
where
    F: Fn(&Array) -> Result<Array> + Send + Sync,
{
    /// Creates a `SimpleCostFunction` from a fallible `values` closure.
    pub const fn new(values_fn: F) -> Self {
        Self { values_fn }
    }
}

impl<F> CostFunction for SimpleCostFunction<F>
where
    F: Fn(&Array) -> Result<Array> + Send + Sync,
{
    fn values(&self, x: &Array) -> Result<Array> {
        (self.values_fn)(x)
    }
}

/// Bijective parameter transformation between constrained and unconstrained spaces
/// (`QuantLib::ParametersTransformation`).
pub trait ParametersTransformation: Send + Sync {
    /// Maps unconstrained parameters to constrained space.
    fn direct(&self, x: &Array) -> Array;

    /// Maps constrained parameters back to unconstrained space.
    fn inverse(&self, x: &Array) -> Array;
}
