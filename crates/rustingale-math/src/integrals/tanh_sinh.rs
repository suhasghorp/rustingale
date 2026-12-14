//! Double-exponential tanh-sinh quadrature matching
//! `ql/math/integrals/tanhsinhintegral.hpp`.

use crate::integrals::exp_sinh::integrate_exp_sinh_ray;
use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::constants::M_PI_2;
use rustingale_core::{
    QL_EPSILON, QL_MAX_REAL, QL_MIN_POSITIVE_REAL, Real, Result, Size, ql_require,
};

/// Double-exponential (tanh-sinh) integrator (`QuantLib::TanhSinhIntegral`).
///
/// Rapidly convergent numerical integration for holomorphic integrands on finite,
/// half-infinite, or doubly-infinite domains.
#[derive(Debug, Clone)]
pub struct TanhSinhIntegral {
    state: IntegratorState,
    rel_tolerance: Real,
    max_refinements: Size,
    min_complement: Real,
}

impl Default for TanhSinhIntegral {
    fn default() -> Self {
        Self::new(QL_EPSILON.sqrt(), 15, QL_MIN_POSITIVE_REAL * 4.0)
            .expect("default TanhSinhIntegral parameters are valid")
    }
}

impl TanhSinhIntegral {
    /// Creates a new `TanhSinhIntegral`.
    pub fn new(rel_tolerance: Real, max_refinements: Size, min_complement: Real) -> Result<Self> {
        ql_require!(rel_tolerance > 0.0, "relative tolerance must be positive");
        ql_require!(max_refinements >= 1, "max_refinements must be >= 1");
        Ok(Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, Size::MAX),
            rel_tolerance,
            max_refinements,
            min_complement,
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

    fn integrate_finite<F: FnMut(Real) -> Real>(
        &self,
        mut f: F,
        a: Real,
        b: Real,
        stats: &mut RunStats,
    ) -> Real {
        let half = 0.5 * (b - a);
        let mid = f64::midpoint(a, b);

        let mut h = 1.0_f64;

        let pair_node = |t: Real| -> Option<(Real, Real, Real)> {
            let sinh_t = t.sinh();
            let u = M_PI_2 * sinh_t;
            if u > 372.0 {
                return None;
            }
            let cosh_t = t.cosh();
            let exp_neg_2u = (-2.0 * u).exp();
            let denom = 1.0 + exp_neg_2u;
            let delta = (2.0 * exp_neg_2u) / denom;
            if half * delta < self.min_complement {
                return None;
            }
            let x_pos = b - half * delta;
            let x_neg = a + half * delta;
            if x_pos >= b || x_neg <= a {
                return None;
            }
            let sech2_u = (4.0 * exp_neg_2u) / (denom * denom);
            let w = half * M_PI_2 * cosh_t * sech2_u;
            if w == 0.0 || !w.is_finite() {
                return None;
            }
            Some((x_pos, x_neg, w))
        };

        // Level 0
        let f0 = f(mid);
        stats.evaluations += 1;
        let w0 = half * M_PI_2;
        let mut sum = w0 * f0;
        let mut l1_sum = w0 * f0.abs();

        let mut k = 1_usize;
        while let Some((x_pos, x_neg, w)) = pair_node((k as Real) * h) {
            let fp = f(x_pos);
            let fn_ = f(x_neg);
            stats.evaluations += 2;
            sum += w * (fp + fn_);
            l1_sum += w * (fp.abs() + fn_.abs());
            k += 1;
        }

        let mut i_prev = h * sum;
        let mut l1_prev = h * l1_sum;
        let mut i_prev2 = i_prev;
        let mut err = QL_MAX_REAL;

        for level in 1..=self.max_refinements {
            h *= 0.5;
            let mut odd_sum = 0.0;
            let mut odd_l1 = 0.0;
            let mut m = 1_usize;
            while let Some((x_pos, x_neg, w)) = pair_node((m as Real) * h) {
                let fp = f(x_pos);
                let fn_ = f(x_neg);
                stats.evaluations += 2;
                odd_sum += w * (fp + fn_);
                odd_l1 += w * (fp.abs() + fn_.abs());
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

            // Boost's rule: the plain difference between successive levels, after
            // at least three refinements (Boost's `k >= 4`)
            if level >= 3 && d1 <= self.rel_tolerance * l1_curr {
                break;
            }
        }

        stats.absolute_error = err;
        i_prev
    }

    fn integrate_full_line<F: FnMut(Real) -> Real>(&self, mut f: F, stats: &mut RunStats) -> Real {
        let mut h = 1.0_f64;

        let pair_node = |t: Real| -> Option<(Real, Real)> {
            let u = M_PI_2 * t.sinh();
            if u > 700.0 {
                return None;
            }
            let x = u.sinh();
            let w = M_PI_2 * t.cosh() * u.cosh();
            if !x.is_finite() || !w.is_finite() || w == 0.0 {
                return None;
            }
            Some((x, w))
        };

        let f0 = f(0.0);
        stats.evaluations += 1;
        let mut sum = M_PI_2 * f0;
        let mut l1_sum = M_PI_2 * f0.abs();

        let mut k = 1_usize;
        while let Some((x, w)) = pair_node((k as Real) * h) {
            let fp = f(x);
            let fn_ = f(-x);
            stats.evaluations += 2;
            sum += w * (fp + fn_);
            l1_sum += w * (fp.abs() + fn_.abs());
            k += 1;
        }

        let mut i_prev = h * sum;
        let mut l1_prev = h * l1_sum;
        let mut i_prev2 = i_prev;
        let mut err = QL_MAX_REAL;

        for level in 1..=self.max_refinements {
            h *= 0.5;
            let mut odd_sum = 0.0;
            let mut odd_l1 = 0.0;
            let mut m = 1_usize;
            while let Some((x, w)) = pair_node((m as Real) * h) {
                let fp = f(x);
                let fn_ = f(-x);
                stats.evaluations += 2;
                odd_sum += w * (fp + fn_);
                odd_l1 += w * (fp.abs() + fn_.abs());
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

            // Boost's rule: the plain difference between successive levels, after
            // at least three refinements (Boost's `k >= 4`)
            if level >= 3 && d1 <= self.rel_tolerance * l1_curr {
                break;
            }
        }

        stats.absolute_error = err;
        i_prev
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
                Ok(self.integrate_full_line(f, stats))
            } else if hi_inf {
                let (val, err) = integrate_exp_sinh_ray(
                    stats,
                    |x| f(lo + x),
                    lo != 0.0,
                    lo,
                    self.rel_tolerance,
                    self.max_refinements,
                );
                stats.absolute_error = err;
                Ok(val)
            } else if lo_inf {
                let (val, err) = integrate_exp_sinh_ray(
                    stats,
                    |x| f(hi - x),
                    hi != 0.0,
                    hi,
                    self.rel_tolerance,
                    self.max_refinements,
                );
                stats.absolute_error = err;
                Ok(val)
            } else {
                Ok(self.integrate_finite(f, lo, hi, stats))
            }
        })
    }
}

impl Integrator for TanhSinhIntegral {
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
