//! Piecewise-constant function helper and piecewise integrator matching
//! `ql/experimental/math/piecewisefunction.hpp` and
//! `ql/experimental/math/piecewiseintegral.{hpp,cpp}`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{QL_EPSILON, Real, Result, Size, close_enough, ql_require};
use std::sync::Arc;

/// Evaluates a right-continuous, left-limit (RCLL) piecewise-constant function
/// matching `QL_PIECEWISE_FUNCTION(X, Y, x)`.
///
/// Takes values `y[0], y[1], ..., y[n]` on `(-inf, x[0]), [x[0], x[1]), ..., [x[n-1], inf)`.
/// Panics if `y` is empty.
pub fn piecewise_function(x_grid: &[Real], y_values: &[Real], t: Real) -> Real {
    assert!(!y_values.is_empty(), "y_values must not be empty");
    let idx = x_grid
        .partition_point(|&xi| xi <= t)
        .min(y_values.len() - 1);
    y_values[idx]
}

/// Right-continuous, left-limit (RCLL) piecewise-constant function
/// (`QuantLib::QL_PIECEWISE_FUNCTION`).
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseFunction {
    x: Vec<Real>,
    y: Vec<Real>,
}

impl PiecewiseFunction {
    /// Creates a new `PiecewiseFunction` from breakpoints `x` and values `y`.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        ql_require!(!y.is_empty(), "y values must not be empty");
        Ok(Self { x, y })
    }

    /// Evaluates the piecewise-constant function at `t`.
    pub fn value(&self, t: Real) -> Real {
        piecewise_function(&self.x, &self.y, t)
    }
}

/// Integrator that splits the integration domain at known discontinuities
/// (`QuantLib::PiecewiseIntegral`).
#[derive(Clone)]
pub struct PiecewiseIntegral {
    state: IntegratorState,
    integrator: Arc<dyn Integrator>,
    critical_points: Vec<Real>,
    eps: Real,
}

impl std::fmt::Debug for PiecewiseIntegral {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseIntegral")
            .field("critical_points", &self.critical_points)
            .field("eps", &self.eps)
            .finish_non_exhaustive()
    }
}

impl PiecewiseIntegral {
    /// Creates a new `PiecewiseIntegral` wrapping `integrator` and splitting at `critical_points`.
    pub fn new(
        integrator: Arc<dyn Integrator>,
        mut critical_points: Vec<Real>,
        avoid_critical_points: bool,
    ) -> Result<Self> {
        critical_points.sort_by(Real::total_cmp);
        let mut deduped: Vec<Real> = Vec::with_capacity(critical_points.len());
        for pt in critical_points {
            if let Some(&last) = deduped.last()
                && close_enough(last, pt)
            {
                continue;
            }
            deduped.push(pt);
        }
        let eps = if avoid_critical_points {
            1.0 + QL_EPSILON
        } else {
            1.0
        };
        Ok(Self {
            state: IntegratorState::new(1.0, 1)?,
            integrator,
            critical_points: deduped,
            eps,
        })
    }

    fn integrate_h(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        if close_enough(a, b) {
            Ok(0.0)
        } else {
            self.integrator.integrate(f, a, b)
        }
    }

    /// Evaluates the piecewise integral, propagating any inner integrator error.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped integrator or if bounds are `NaN`.
    pub fn integrate_checked(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.integrate(f, a, b)
    }

    /// Integrates any closure or function pointer `f` over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped integrator or if bounds are `NaN`.
    pub fn integrate_fn<F: Fn(Real) -> Real>(&self, f: F, a: Real, b: Real) -> Result<Real> {
        self.integrate(&f, a, b)
    }
}

impl Integrator for PiecewiseIntegral {
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, _stats: &mut RunStats| {
            let a0 = self.critical_points.partition_point(|&cp| cp < lo);
            let mut b0 = self.critical_points.partition_point(|&cp| cp < hi);

            if a0 == self.critical_points.len() {
                let mut tmp = 1.0;
                if let Some(&last) = self.critical_points.last()
                    && close_enough(lo, last)
                {
                    tmp = self.eps;
                }
                return self.integrate_h(f, lo * tmp, hi);
            }

            let mut acc = 0.0;

            if !close_enough(lo, self.critical_points[a0]) {
                acc += self.integrate_h(f, lo, (self.critical_points[a0] / self.eps).min(hi))?;
            }

            if b0 == self.critical_points.len() {
                b0 -= 1;
                if !close_enough(self.critical_points[b0], hi) {
                    acc += self.integrate_h(f, self.critical_points[b0] * self.eps, hi)?;
                }
            }

            for x_idx in a0..b0 {
                acc += self.integrate_h(
                    f,
                    self.critical_points[x_idx] * self.eps,
                    (self.critical_points[x_idx + 1] / self.eps).min(hi),
                )?;
            }

            Ok(acc)
        })
    }

    fn absolute_accuracy(&self) -> Real {
        self.state.absolute_accuracy()
    }

    fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()> {
        self.state.set_absolute_accuracy(accuracy)
    }

    fn max_evaluations(&self) -> Size {
        self.state.max_evaluations()
    }

    fn set_max_evaluations(&mut self, max_evaluations: Size) {
        self.state.set_max_evaluations(max_evaluations);
    }

    fn absolute_error(&self) -> Real {
        self.state.absolute_error()
    }

    fn number_of_evaluations(&self) -> Size {
        self.state.number_of_evaluations()
    }
}
