//! Adaptive Simpson integrator matching `ql/math/integrals/simpsonintegral.hpp`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use crate::integrals::trapezoid::{DefaultPolicy, IntegrationPolicy};
use rustingale_core::{QlError, Real, Result, Size};

/// Adaptive Simpson's rule integrator (`QuantLib::SimpsonIntegral`).
#[derive(Debug, Clone)]
pub struct SimpsonIntegral {
    state: IntegratorState,
}

impl SimpsonIntegral {
    /// Creates a new `SimpsonIntegral` with target `accuracy` and `max_iterations`.
    ///
    /// # Errors
    ///
    /// Returns an error if `accuracy` is `NaN` or not strictly greater than `QL_EPSILON`.
    pub fn new(accuracy: Real, max_iterations: Size) -> Result<Self> {
        Ok(Self {
            state: IntegratorState::new(accuracy, max_iterations)?,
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

            let mut adj_i = i_val;
            let mut iter: Size = 1;
            loop {
                let new_i = DefaultPolicy::integrate(&mut f, lo, hi, i_val, n);
                stats.evaluations += n;
                n *= 2;

                let new_adj_i = (4.0 * new_i - i_val) / 3.0;
                if (adj_i - new_adj_i).abs() <= self.state.absolute_accuracy() && iter > 5 {
                    return Ok(new_adj_i);
                }

                i_val = new_i;
                adj_i = new_adj_i;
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

impl Integrator for SimpsonIntegral {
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
