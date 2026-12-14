//! Segment (fixed-step trapezoid) integrator matching
//! `ql/math/integrals/segmentintegral.{hpp,cpp}`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{Real, Result, Size, close_enough, ql_require};

/// Fixed-interval trapezoid rule integrator (`QuantLib::SegmentIntegral`).
///
/// Divides `[a, b]` into a fixed number of equal sub-intervals and applies the
/// composite trapezoid rule.
#[derive(Debug, Clone)]
pub struct SegmentIntegral {
    state: IntegratorState,
    intervals: Size,
}

impl SegmentIntegral {
    /// Creates a `SegmentIntegral` with `intervals >= 1` sub-intervals.
    ///
    /// # Errors
    ///
    /// Returns an error if `intervals == 0`.
    pub fn new(intervals: Size) -> Result<Self> {
        ql_require!(intervals > 0, "at least 1 interval needed, 0 given");
        Ok(Self {
            state: IntegratorState::new(1.0, 1)?,
            intervals,
        })
    }

    /// Returns the number of intervals.
    pub const fn intervals(&self) -> Size {
        self.intervals
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, _stats: &mut RunStats| {
            if close_enough(lo, hi) {
                return Ok(0.0);
            }
            let dx = (hi - lo) / (self.intervals as Real);
            let mut sum = f64::midpoint(f(lo), f(hi));
            let end = hi - 0.5 * dx;
            let mut x = lo + dx;
            while x < end {
                sum += f(x);
                x += dx;
            }
            Ok(sum * dx)
        })
    }
}

impl Integrator for SegmentIntegral {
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
