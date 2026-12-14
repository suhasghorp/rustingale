//! Base integrator trait and shared evaluation/error tracking state matching
//! `ql/math/integrals/integral.{hpp,cpp}`.

use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Common interface for one-dimensional numerical integrators (`QuantLib::Integrator`).
///
/// Implementations evaluate the definite integral $\int_a^b f(x)\,dx$ and track
/// the number of function evaluations and estimated absolute error.
pub trait Integrator: Send + Sync {
    /// Integrates `f` over `[a, b]`.
    ///
    /// Returns `0.0` when `a == b`, and negates the integral over `[b, a]` when `b < a`.
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real>;

    /// Returns the target absolute accuracy.
    fn absolute_accuracy(&self) -> Real;

    /// Sets the target absolute accuracy.
    fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()>;

    /// Returns the maximum number of function evaluations (or iterations).
    fn max_evaluations(&self) -> Size;

    /// Sets the maximum number of function evaluations (or iterations).
    fn set_max_evaluations(&mut self, max_evaluations: Size);

    /// Returns the estimated absolute error from the most recent integration.
    fn absolute_error(&self) -> Real;

    /// Returns the number of function evaluations performed in the most recent integration.
    fn number_of_evaluations(&self) -> Size;

    /// Returns `true` if the most recent integration met both evaluation and accuracy limits.
    fn integration_success(&self) -> bool {
        self.number_of_evaluations() <= self.max_evaluations()
            && self.absolute_error() <= self.absolute_accuracy()
    }
}

/// Result and diagnostics returned by stack-local integration runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegrationResult {
    /// Approximated integral value.
    pub value: Real,
    /// Estimated absolute error from the integration rule.
    pub error: Real,
    /// Number of integrand evaluations performed.
    pub evaluations: Size,
}

/// Per-call local accumulators avoiding data races when concurrent threads share `&self`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RunStats {
    pub(crate) evaluations: Size,
    pub(crate) absolute_error: Real,
}

/// Shared interior-mutable state and configuration for [`Integrator`] implementations.
///
/// Uses lock-free atomics so all integrators are `Send + Sync` with `&self` integration methods.
#[derive(Debug)]
pub(crate) struct IntegratorState {
    absolute_accuracy: Real,
    max_evaluations: Size,
    absolute_error: AtomicU64,
    evaluations: AtomicUsize,
}

impl Clone for IntegratorState {
    fn clone(&self) -> Self {
        Self {
            absolute_accuracy: self.absolute_accuracy,
            max_evaluations: self.max_evaluations,
            absolute_error: AtomicU64::new(self.absolute_error.load(Ordering::Relaxed)),
            evaluations: AtomicUsize::new(self.evaluations.load(Ordering::Relaxed)),
        }
    }
}

impl IntegratorState {
    /// Creates a new `IntegratorState`, enforcing `absolute_accuracy > QL_EPSILON`
    /// (and rejecting `NaN`).
    pub(crate) fn new(absolute_accuracy: Real, max_evaluations: Size) -> Result<Self> {
        ql_require!(
            absolute_accuracy > QL_EPSILON,
            "required tolerance ({absolute_accuracy:e}) not allowed. It must be > {QL_EPSILON:e}"
        );
        Ok(Self {
            absolute_accuracy,
            max_evaluations,
            absolute_error: AtomicU64::new(0.0_f64.to_bits()),
            evaluations: AtomicUsize::new(0),
        })
    }

    /// Creates a new `IntegratorState` without checking `absolute_accuracy > QL_EPSILON`
    /// (for integrators that use `QL_MAX_REAL` as a sentinel accuracy).
    pub(crate) fn new_unchecked(absolute_accuracy: Real, max_evaluations: Size) -> Self {
        Self {
            absolute_accuracy,
            max_evaluations,
            absolute_error: AtomicU64::new(0.0_f64.to_bits()),
            evaluations: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) const fn absolute_accuracy(&self) -> Real {
        self.absolute_accuracy
    }

    pub(crate) fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()> {
        if accuracy.is_nan() || accuracy <= QL_EPSILON {
            return Err(QlError::InvalidArgument(format!(
                "required tolerance ({accuracy:e}) not allowed. It must be > {QL_EPSILON:e}"
            )));
        }
        self.absolute_accuracy = accuracy;
        Ok(())
    }

    #[inline]
    pub(crate) const fn max_evaluations(&self) -> Size {
        self.max_evaluations
    }

    #[inline]
    pub(crate) fn set_max_evaluations(&mut self, max_evaluations: Size) {
        self.max_evaluations = max_evaluations;
    }

    #[inline]
    pub(crate) fn absolute_error(&self) -> Real {
        Real::from_bits(self.absolute_error.load(Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn set_absolute_error(&self, error: Real) {
        self.absolute_error
            .store(error.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn number_of_evaluations(&self) -> Size {
        self.evaluations.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn set_number_of_evaluations(&self, evaluations: Size) {
        self.evaluations.store(evaluations, Ordering::Relaxed);
    }

    /// Executes an ordered integration with stack-local [`RunStats`], publishing
    /// evaluation count and absolute error into `self` once on completion.
    pub(crate) fn run_local<F>(&self, a: Real, b: Real, integrate_ordered: F) -> Result<Real>
    where
        F: FnOnce(Real, Real, &mut RunStats) -> Result<Real>,
    {
        if a.is_nan() || b.is_nan() {
            return Err(QlError::InvalidArgument(
                "integration bounds must not be NaN".into(),
            ));
        }
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if a == b {
            self.set_number_of_evaluations(0);
            self.set_absolute_error(0.0);
            return Ok(0.0);
        }
        let mut stats = RunStats::default();
        let res = if b > a {
            integrate_ordered(a, b, &mut stats)
        } else {
            integrate_ordered(b, a, &mut stats).map(|v| -v)
        };
        self.set_number_of_evaluations(stats.evaluations);
        self.set_absolute_error(stats.absolute_error);
        res
    }
}
