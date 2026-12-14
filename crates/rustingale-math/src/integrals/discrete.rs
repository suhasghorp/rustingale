//! Discrete grid integrals and integrators matching
//! `ql/math/integrals/discreteintegrals.{hpp,cpp}`.

use crate::array::Array;
use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{QL_MAX_REAL, Real, Result, Size, ql_require};

/// Discrete trapezoid integral over a tabulated `(x, f)` grid
/// (`QuantLib::DiscreteTrapezoidIntegral`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiscreteTrapezoidIntegral;

impl DiscreteTrapezoidIntegral {
    /// Creates a new `DiscreteTrapezoidIntegral`.
    pub const fn new() -> Self {
        Self
    }

    /// Evaluates the composite trapezoid integral on possibly non-uniform grid `x`
    /// with function values `f`.
    pub fn value(&self, x: &Array, f: &Array) -> Result<Real> {
        let n = f.len();
        ql_require!(n == x.len(), "inconsistent size");
        if n < 2 {
            return Ok(0.0);
        }

        let mut sum = 0.0;
        for i in 0..n - 1 {
            sum += (x[i + 1] - x[i]) * (f[i] + f[i + 1]);
        }
        Ok(0.5 * sum)
    }
}

/// Discrete Simpson integral over a tabulated `(x, f)` grid
/// (`QuantLib::DiscreteSimpsonIntegral`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiscreteSimpsonIntegral;

impl DiscreteSimpsonIntegral {
    /// Creates a new `DiscreteSimpsonIntegral`.
    pub const fn new() -> Self {
        Self
    }

    /// Evaluates the composite non-uniform Simpson integral on grid `x` with values `f`.
    pub fn value(&self, x: &Array, f: &Array) -> Result<Real> {
        let n = f.len();
        ql_require!(n == x.len(), "inconsistent size");
        if n < 2 {
            return Ok(0.0);
        }

        let mut sum = 0.0;
        let mut j = 0;
        while j + 2 < n {
            let dxj = x[j + 1] - x[j];
            let dxjp1 = x[j + 2] - x[j + 1];

            let alpha = dxjp1 * (2.0 * dxj - dxjp1);
            let dd = dxj + dxjp1;
            let k = dd / (6.0 * dxjp1 * dxj);
            let beta = dd * dd;
            let gamma = dxj * (2.0 * dxjp1 - dxj);

            sum += k * (alpha * f[j] + beta * f[j + 1] + gamma * f[j + 2]);
            j += 2;
        }
        if n % 2 == 0 {
            sum += 0.5 * (x[n - 1] - x[n - 2]) * (f[n - 1] + f[n - 2]);
        }

        Ok(sum)
    }
}

/// Uniform-grid discrete trapezoid [`Integrator`] (`QuantLib::DiscreteTrapezoidIntegrator`).
#[derive(Debug, Clone)]
pub struct DiscreteTrapezoidIntegrator {
    state: IntegratorState,
}

impl DiscreteTrapezoidIntegrator {
    /// Creates a new `DiscreteTrapezoidIntegrator` using `evaluations >= 2` grid points.
    ///
    /// # Errors
    ///
    /// Returns an error if `evaluations < 2`.
    pub fn new(evaluations: Size) -> Result<Self> {
        ql_require!(evaluations >= 2, "at least 2 evaluations required");
        Ok(Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, evaluations),
        })
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats: &mut RunStats| {
            let max_evals = self.state.max_evaluations();
            let n = max_evals - 1;
            let d = (hi - lo) / (n as Real);

            let mut sum = f(lo) * 0.5;
            let mut x = lo;
            for _ in 0..n - 1 {
                x += d;
                sum += f(x);
            }
            sum += f(hi) * 0.5;

            stats.evaluations += max_evals;
            Ok(d * sum)
        })
    }
}

impl Integrator for DiscreteTrapezoidIntegrator {
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.integrate_fn(f, a, b)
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

/// Uniform-grid discrete Simpson [`Integrator`] (`QuantLib::DiscreteSimpsonIntegrator`).
#[derive(Debug, Clone)]
pub struct DiscreteSimpsonIntegrator {
    state: IntegratorState,
}

impl DiscreteSimpsonIntegrator {
    /// Creates a new `DiscreteSimpsonIntegrator` using `evaluations >= 2` grid points.
    ///
    /// # Errors
    ///
    /// Returns an error if `evaluations < 2`.
    pub fn new(evaluations: Size) -> Result<Self> {
        ql_require!(evaluations >= 2, "at least 2 evaluations required");
        Ok(Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, evaluations),
        })
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats: &mut RunStats| {
            let max_evals = self.state.max_evaluations();
            let n = max_evals - 1;
            let d = (hi - lo) / (n as Real);
            let d2 = d * 2.0;

            let mut sum = 0.0;
            let mut x = lo + d;
            for _ in (1..n).step_by(2) {
                sum += f(x);
                x += d2;
            }
            sum *= 2.0;

            x = lo + d2;
            for _ in (2..n.saturating_sub(1)).step_by(2) {
                sum += f(x);
                x += d2;
            }
            sum *= 2.0;

            sum += f(lo);
            if n % 2 == 0 {
                sum += f(hi);
            } else {
                sum += 1.5 * f(hi) + 2.5 * f(hi - d);
            }

            stats.evaluations += max_evals;
            Ok(d / 3.0 * sum)
        })
    }
}

impl Integrator for DiscreteSimpsonIntegrator {
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.integrate_fn(f, a, b)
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
