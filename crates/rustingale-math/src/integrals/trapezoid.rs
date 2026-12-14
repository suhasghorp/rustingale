//! Adaptive trapezoid integrators matching `ql/math/integrals/trapezoidintegral.hpp`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{QlError, Real, Result, Size};
use std::marker::PhantomData;

/// Refinement policy for [`TrapezoidIntegral`].
pub trait IntegrationPolicy: Send + Sync {
    /// Refines the trapezoid approximation `i_prev` over `[a, b]` from `n` sub-intervals.
    fn integrate<F: FnMut(Real) -> Real>(
        f: &mut F,
        a: Real,
        b: Real,
        i_prev: Real,
        n: Size,
    ) -> Real;

    /// Number of sub-intervals per existing interval on each refinement step.
    fn nb_evaluations() -> Size;
}

/// Standard dyadic midpoint-refinement trapezoid policy (`QuantLib::Default`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DefaultPolicy;

/// Type alias matching `QuantLib::Default` inside `trapezoid`.
pub type Default = DefaultPolicy;

impl IntegrationPolicy for DefaultPolicy {
    fn integrate<F: FnMut(Real) -> Real>(
        f: &mut F,
        a: Real,
        b: Real,
        i_prev: Real,
        n: Size,
    ) -> Real {
        let mut sum = 0.0;
        let dx = (b - a) / (n as Real);
        let mut x = a + dx / 2.0;
        for _ in 0..n {
            sum += f(x);
            x += dx;
        }
        f64::midpoint(i_prev, dx * sum)
    }

    fn nb_evaluations() -> Size {
        2
    }
}

/// Triadic open-midpoint refinement policy (`QuantLib::MidPoint`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MidPointPolicy;

/// Type alias matching `QuantLib::MidPoint`.
pub type MidPoint = MidPointPolicy;

impl IntegrationPolicy for MidPointPolicy {
    fn integrate<F: FnMut(Real) -> Real>(
        f: &mut F,
        a: Real,
        b: Real,
        i_prev: Real,
        n: Size,
    ) -> Real {
        let mut sum = 0.0;
        let dx = (b - a) / (n as Real);
        let mut x = a + dx / 6.0;
        let d = 2.0 * dx / 3.0;
        for _ in 0..n {
            sum += f(x) + f(x + d);
            x += dx;
        }
        (i_prev + dx * sum) / 3.0
    }

    fn nb_evaluations() -> Size {
        3
    }
}

/// Adaptive trapezoid integrator parameterized by an [`IntegrationPolicy`]
/// (`QuantLib::TrapezoidIntegral`).
#[derive(Debug, Clone)]
pub struct TrapezoidIntegral<P = DefaultPolicy> {
    state: IntegratorState,
    _policy: PhantomData<fn() -> P>,
}

impl<P: IntegrationPolicy> TrapezoidIntegral<P> {
    /// Creates a new `TrapezoidIntegral` with target `accuracy` and `max_iterations`.
    ///
    /// # Errors
    ///
    /// Returns an error if `accuracy` is `NaN` or not strictly greater than `QL_EPSILON`.
    pub fn new(accuracy: Real, max_iterations: Size) -> Result<Self> {
        Ok(Self {
            state: IntegratorState::new(accuracy, max_iterations)?,
            _policy: PhantomData,
        })
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN` or the maximum number of iterations is reached.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats: &mut RunStats| {
            let mut n: Size = 1;
            let mut i_val = (f(lo) + f(hi)) * (hi - lo) / 2.0;
            stats.evaluations += 2;

            let mut iter: Size = 1;
            loop {
                let new_i = P::integrate(&mut f, lo, hi, i_val, n);
                stats.evaluations += n * (P::nb_evaluations() - 1);
                n *= P::nb_evaluations();

                if (i_val - new_i).abs() <= self.state.absolute_accuracy() && iter > 5 {
                    return Ok(new_i);
                }

                i_val = new_i;
                iter += 1;
                if iter >= self.state.max_evaluations() {
                    break;
                }
            }

            Err(QlError::NotConverged(
                "max number of iterations reached".to_string(),
            ))
        })
    }
}

impl<P: IntegrationPolicy> Integrator for TrapezoidIntegral<P> {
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
