//! Adaptive Gauss-Lobatto integrator matching
//! `ql/math/integrals/gausslobattointegral.{hpp,cpp}`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};

// sqrt(2.0 / 3.0) and 1.0 / sqrt(5.0)
const ALPHA: Real = 0.816_496_580_927_726;
const BETA: Real = 0.447_213_595_499_957_9;
const X1: Real = 0.942_882_415_695_479_7;
const X2: Real = 0.641_853_342_345_781_3;
const X3: Real = 0.236_383_199_662_149_88;

/// Adaptive Gauss-Lobatto integrator (`QuantLib::GaussLobattoIntegral`).
///
/// Implements the Gander and Gautschi (2000) adaptive Gauss-Lobatto algorithm.
#[derive(Debug, Clone)]
pub struct GaussLobattoIntegral {
    state: IntegratorState,
    rel_accuracy: Option<Real>,
    use_convergence_estimate: bool,
}

impl GaussLobattoIntegral {
    /// Creates a new `GaussLobattoIntegral`.
    pub fn new(
        max_iterations: Size,
        abs_accuracy: Real,
        rel_accuracy: Option<Real>,
        use_convergence_estimate: bool,
    ) -> Result<Self> {
        Ok(Self {
            state: IntegratorState::new(abs_accuracy, max_iterations)?,
            rel_accuracy,
            use_convergence_estimate,
        })
    }

    /// Creates a new `GaussLobattoIntegral` with default relative accuracy (`None`)
    /// and convergence estimation enabled (`true`).
    pub fn with_defaults(max_iterations: Size, abs_accuracy: Real) -> Result<Self> {
        Self::new(max_iterations, abs_accuracy, None, true)
    }

    fn calculate_abs_tolerance<F: FnMut(Real) -> Real>(
        &self,
        f: &mut F,
        a: Real,
        b: Real,
        stats: &mut RunStats,
    ) -> Result<Real> {
        let m = f64::midpoint(a, b);
        let h = (b - a) / 2.0;
        let y1 = f(a);
        let y3 = f(m - ALPHA * h);
        let y5 = f(m - BETA * h);
        let y7 = f(m);
        let y9 = f(m + BETA * h);
        let y11 = f(m + ALPHA * h);
        let y13 = f(b);

        let f1 = f(m - X1 * h);
        let f2 = f(m + X1 * h);
        let f3 = f(m - X2 * h);
        let f4 = f(m + X2 * h);
        let f5 = f(m - X3 * h);
        let f6 = f(m + X3 * h);

        let acc = h
            * (0.015_827_191_973_480_183 * (y1 + y13)
                + 0.094_273_840_218_850_05 * (f1 + f2)
                + 0.155_071_987_336_585_4 * (y3 + y11)
                + 0.188_821_573_960_182_45 * (f3 + f4)
                + 0.199_773_405_226_858_53 * (y5 + y9)
                + 0.224_926_465_333_339_53 * (f5 + f6)
                + 0.242_611_071_901_407_73 * y7);

        stats.evaluations += 13;
        if acc == 0.0
            && (f1 != 0.0 || f2 != 0.0 || f3 != 0.0 || f4 != 0.0 || f5 != 0.0 || f6 != 0.0)
        {
            return Err(QlError::InvalidOperation(
                "can not calculate absolute accuracy from relative accuracy".to_string(),
            ));
        }

        let mut r = 1.0;
        if self.use_convergence_estimate {
            let integral2 = (h / 6.0) * (y1 + y13 + 5.0 * (y5 + y9));
            let integral1 = (h / 1470.0)
                * (77.0 * (y1 + y13) + 432.0 * (y3 + y11) + 625.0 * (y5 + y9) + 672.0 * y7);

            if (integral2 - acc).abs() != 0.0 {
                r = (integral1 - acc).abs() / (integral2 - acc).abs();
            }
            if r == 0.0 || r > 1.0 {
                r = 1.0;
            }
        }

        if let Some(rel_acc) = self.rel_accuracy {
            let rel_tol = rel_acc.max(QL_EPSILON);
            Ok(self.state.absolute_accuracy().min(acc * rel_tol) / (r * QL_EPSILON))
        } else {
            Ok(self.state.absolute_accuracy() / (r * QL_EPSILON))
        }
    }

    #[expect(clippy::too_many_arguments, reason = "recursive adaptive helper")]
    fn adaptive_gauss_lobatto_step<F: FnMut(Real) -> Real>(
        &self,
        f: &mut F,
        a: Real,
        b: Real,
        fa: Real,
        fb: Real,
        acc: Real,
        stats: &mut RunStats,
    ) -> Result<Real> {
        if stats.evaluations >= self.state.max_evaluations() {
            return Err(QlError::NotConverged(
                "max number of iterations reached".to_string(),
            ));
        }

        let h = (b - a) / 2.0;
        let m = f64::midpoint(a, b);

        let mll = m - ALPHA * h;
        let ml = m - BETA * h;
        let mr = m + BETA * h;
        let mrr = m + ALPHA * h;

        let fmll = f(mll);
        let fml = f(ml);
        let fm = f(m);
        let fmr = f(mr);
        let fmrr = f(mrr);
        stats.evaluations += 5;

        let integral2 = (h / 6.0) * (fa + fb + 5.0 * (fml + fmr));
        let integral1 = (h / 1470.0)
            * (77.0 * (fa + fb) + 432.0 * (fmll + fmrr) + 625.0 * (fml + fmr) + 672.0 * fm);

        let dist = acc + (integral1 - integral2);
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if dist == acc || mll <= a || b <= mrr {
            ql_require!(m > a && b > m, "Interval contains no more machine number");
            Ok(integral1)
        } else {
            let s1 = self.adaptive_gauss_lobatto_step(f, a, mll, fa, fmll, acc, stats)?;
            let s2 = self.adaptive_gauss_lobatto_step(f, mll, ml, fmll, fml, acc, stats)?;
            let s3 = self.adaptive_gauss_lobatto_step(f, ml, m, fml, fm, acc, stats)?;
            let s4 = self.adaptive_gauss_lobatto_step(f, m, mr, fm, fmr, acc, stats)?;
            let s5 = self.adaptive_gauss_lobatto_step(f, mr, mrr, fmr, fmrr, acc, stats)?;
            let s6 = self.adaptive_gauss_lobatto_step(f, mrr, b, fmrr, fb, acc, stats)?;
            Ok(s1 + s2 + s3 + s4 + s5 + s6)
        }
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`, machine precision is exhausted, or the maximum
    /// evaluation budget is reached.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats| {
            let calc_abs_tolerance = self.calculate_abs_tolerance(&mut f, lo, hi, stats)?;
            stats.evaluations += 2;
            let fa = f(lo);
            let fb = f(hi);
            self.adaptive_gauss_lobatto_step(&mut f, lo, hi, fa, fb, calc_abs_tolerance, stats)
        })
    }
}

impl Integrator for GaussLobattoIntegral {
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
