//! Double-exponential exp-sinh quadrature matching
//! `ql/math/integrals/expsinhintegral.hpp`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use crate::integrals::tanh_sinh::TanhSinhIntegral;
use rustingale_core::constants::M_PI_2;
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, Real, Result, Size, ql_require};

/// Evaluates $\int_0^\infty g(x)\,dx$ via exp-sinh quadrature and returns `(value, error)`.
pub(crate) fn integrate_exp_sinh_ray<F: FnMut(Real) -> Real>(
    stats: &mut RunStats,
    mut g: F,
    has_shift: bool,
    shift: Real,
    rel_tolerance: Real,
    max_refinements: Size,
) -> (Real, Real) {
    let mut h = 1.0_f64;

    let pos_node = |t: Real| -> Option<(Real, Real)> {
        let cosh_t = t.cosh();
        let u = M_PI_2 * t.sinh();
        if u > 700.0 {
            return None;
        }
        let x = u.exp();
        let w = M_PI_2 * cosh_t * x;
        if !x.is_finite() || !w.is_finite() || w == 0.0 {
            return None;
        }
        Some((x, w))
    };

    let neg_node = |t: Real| -> Option<(Real, Real)> {
        let cosh_t = t.cosh();
        let u = M_PI_2 * t.sinh();
        if u > 709.0 {
            return None;
        }
        let x = (-u).exp();
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if x == 0.0 || (has_shift && shift + x == shift) {
            return None;
        }
        let w = M_PI_2 * cosh_t * x;
        if w == 0.0 || !w.is_finite() {
            return None;
        }
        Some((x, w))
    };

    // Level 0
    let f1 = g(1.0);
    stats.evaluations += 1;
    let mut sum = M_PI_2 * f1;
    let mut l1_sum = M_PI_2 * f1.abs();

    let mut k = 1_usize;
    while let Some((x, w)) = pos_node((k as Real) * h) {
        let val = g(x);
        stats.evaluations += 1;
        sum += w * val;
        l1_sum += w * val.abs();
        k += 1;
    }
    let mut k = 1_usize;
    while let Some((x, w)) = neg_node((k as Real) * h) {
        let val = g(x);
        stats.evaluations += 1;
        sum += w * val;
        l1_sum += w * val.abs();
        k += 1;
    }

    let mut i_prev = h * sum;
    let mut l1_prev = h * l1_sum;
    let mut i_prev2 = i_prev;
    let mut err = QL_MAX_REAL;

    for level in 1..=max_refinements {
        h *= 0.5;
        let mut odd_sum = 0.0;
        let mut odd_l1 = 0.0;

        let mut m = 1_usize;
        while let Some((x, w)) = pos_node((m as Real) * h) {
            let val = g(x);
            stats.evaluations += 1;
            odd_sum += w * val;
            odd_l1 += w * val.abs();
            m += 2;
        }
        let mut m = 1_usize;
        while let Some((x, w)) = neg_node((m as Real) * h) {
            let val = g(x);
            stats.evaluations += 1;
            odd_sum += w * val;
            odd_l1 += w * val.abs();
            m += 2;
        }

        let i_curr = 0.5 * i_prev + h * odd_sum;
        let l1_curr = 0.5 * l1_prev + h * odd_l1;

        let d1 = (i_curr - i_prev).abs();
        err = if level >= 2 {
            let d2 = (i_curr - i_prev2).abs();
            if d2 > d1 && d1 > 0.0 {
                (d1 * d1 / d2).max(d1 * QL_EPSILON).min(d1)
            } else {
                d1
            }
        } else {
            d1
        };

        i_prev2 = i_prev;
        i_prev = i_curr;
        l1_prev = l1_curr;

        if level >= 2 && (d1 <= rel_tolerance * l1_curr || err <= rel_tolerance * l1_curr) {
            break;
        }
    }

    (i_prev, err)
}

/// Double-exponential (exp-sinh) integrator (`QuantLib::ExpSinhIntegral`).
///
/// Rapidly convergent numerical integration for holomorphic integrands over
/// half-infinite domains $[0, \infty)$ or $[a, \infty)$ (as well as finite intervals).
#[derive(Debug, Clone)]
pub struct ExpSinhIntegral {
    state: IntegratorState,
    rel_tolerance: Real,
    max_refinements: Size,
}

impl Default for ExpSinhIntegral {
    fn default() -> Self {
        Self::new(QL_EPSILON.sqrt(), 9).expect("default ExpSinhIntegral parameters are valid")
    }
}

impl ExpSinhIntegral {
    /// Creates a new `ExpSinhIntegral`.
    ///
    /// # Errors
    ///
    /// Returns an error if `rel_tolerance <= 0.0` or `max_refinements == 0`.
    pub fn new(rel_tolerance: Real, max_refinements: Size) -> Result<Self> {
        ql_require!(rel_tolerance > 0.0, "relative tolerance must be positive");
        ql_require!(max_refinements >= 1, "max_refinements must be >= 1");
        Ok(Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, Size::MAX),
            rel_tolerance,
            max_refinements,
        })
    }

    /// Returns the target relative tolerance.
    pub const fn rel_tolerance(&self) -> Real {
        self.rel_tolerance
    }

    /// Returns the maximum number of grid refinements.
    pub const fn max_refinements(&self) -> Size {
        self.max_refinements
    }

    /// Integrates `f` over the half-infinite interval $[0, \infty)$.
    ///
    /// # Errors
    ///
    /// Propagates integration errors if any occur.
    pub fn integrate_half_infinite(&self, f: &dyn Fn(Real) -> Real) -> Result<Real> {
        self.integrate_half_infinite_fn(f)
    }

    /// Integrates any closure or function pointer `f` over $[0, \infty)$ without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Propagates integration errors if any occur.
    pub fn integrate_half_infinite_fn<F: FnMut(Real) -> Real>(&self, f: F) -> Result<Real> {
        let mut stats = RunStats::default();
        let (value, err) = integrate_exp_sinh_ray(
            &mut stats,
            f,
            false,
            0.0,
            self.rel_tolerance,
            self.max_refinements,
        );
        self.state.set_number_of_evaluations(stats.evaluations);
        self.state.set_absolute_error(err);
        Ok(value)
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats| {
            let lo_inf = lo <= -QL_MAX_REAL;
            let hi_inf = hi >= QL_MAX_REAL;
            if lo_inf && hi_inf {
                let ts = TanhSinhIntegral::new(
                    self.rel_tolerance,
                    self.max_refinements,
                    rustingale_core::QL_MIN_POSITIVE_REAL * 4.0,
                )?;
                let val = ts.integrate_fn(&mut f, lo, hi)?;
                stats.absolute_error = ts.absolute_error();
                stats.evaluations = ts.number_of_evaluations();
                Ok(val)
            } else if hi_inf {
                let (val, err) = if lo == 0.0 {
                    integrate_exp_sinh_ray(
                        stats,
                        f,
                        false,
                        0.0,
                        self.rel_tolerance,
                        self.max_refinements,
                    )
                } else {
                    integrate_exp_sinh_ray(
                        stats,
                        |x| f(lo + x),
                        true,
                        lo,
                        self.rel_tolerance,
                        self.max_refinements,
                    )
                };
                stats.absolute_error = err;
                Ok(val)
            } else if lo_inf {
                let (val, err) = if hi == 0.0 {
                    integrate_exp_sinh_ray(
                        stats,
                        |x| f(-x),
                        false,
                        0.0,
                        self.rel_tolerance,
                        self.max_refinements,
                    )
                } else {
                    integrate_exp_sinh_ray(
                        stats,
                        |x| f(hi - x),
                        true,
                        hi,
                        self.rel_tolerance,
                        self.max_refinements,
                    )
                };
                stats.absolute_error = err;
                Ok(val)
            } else {
                // Finite interval [lo, hi]: map x = lo + (hi - lo) / (1 + y), y in (0, inf),
                // dx = -(hi - lo) / (1 + y)^2 dy
                let span = hi - lo;
                let (val, err) = integrate_exp_sinh_ray(
                    stats,
                    |y| {
                        let inv = 1.0 / (1.0 + y);
                        f(lo + span * inv) * span * inv * inv
                    },
                    false,
                    0.0,
                    self.rel_tolerance,
                    self.max_refinements,
                );
                stats.absolute_error = err;
                Ok(val)
            }
        })
    }
}

impl Integrator for ExpSinhIntegral {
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
