//! Richardson extrapolation matching `ql/math/richardsonextrapolation.{hpp,cpp}`.

use rustingale_core::{QL_EPSILON, QlError, Real, Result, close, ql_require};

/// Richardson extrapolation (`QuantLib::RichardsonExtrapolation`).
///
/// Sequence acceleration technique for
/// $$f(\Delta h) = f_0 + \alpha (\Delta h)^n + O\bigl((\Delta h)^{n+1}\bigr).$$
pub struct RichardsonExtrapolation<F> {
    delta_h: Real,
    f_delta_h: Real,
    n: Option<Real>,
    f: F,
}

impl<F> std::fmt::Debug for RichardsonExtrapolation<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RichardsonExtrapolation")
            .field("delta_h", &self.delta_h)
            .field("f_delta_h", &self.f_delta_h)
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl<F: Fn(Real) -> Real> RichardsonExtrapolation<F> {
    /// Creates a new `RichardsonExtrapolation` instance.
    ///
    /// - `f`: function to extrapolate as $\Delta h \to 0$
    /// - `delta_h`: initial step size
    /// - `n`: order of convergence, if known (`None` if unknown)
    pub fn new(f: F, delta_h: Real, n: Option<Real>) -> Self {
        let f_delta_h = f(delta_h);
        Self {
            delta_h,
            f_delta_h,
            n,
            f,
        }
    }

    /// Extrapolation for a known order of convergence using scaling factor `t > 1`.
    pub fn extrapolate(&self, t: Real) -> Result<Real> {
        ql_require!(t > 1.0, "scaling factor must be greater than 1");
        let Some(n) = self.n else {
            return Err(QlError::InvalidArgument(
                "order of convergence must be known".to_string(),
            ));
        };

        let tk = t.powf(n);
        Ok((tk * (self.f)(self.delta_h / t) - self.f_delta_h) / (tk - 1.0))
    }

    /// Extrapolation for a known order of convergence with QuantLib's default `t = 2.0`.
    pub fn extrapolate_default(&self) -> Result<Real> {
        self.extrapolate(2.0)
    }

    /// Extrapolation for an unknown order of convergence using scaling factors `t > s > 1`.
    pub fn extrapolate_unknown_order(&self, t: Real, s: Real) -> Result<Real> {
        ql_require!(t > 1.0 && s > 1.0, "scaling factors must be greater than 1");
        ql_require!(t > s, "t must be greater than s");

        let ft = (self.f)(self.delta_h / t);
        let fs = (self.f)(self.delta_h / s);

        let eqn = |k: Real| -> Real {
            ft + (ft - self.f_delta_h) / (t.powf(k) - 1.0)
                - (fs + (fs - self.f_delta_h) / (s.powf(k) - 1.0))
        };

        let step = 0.1;
        let mut left = 0.05;
        let mut fl = eqn(left);
        let mut fr = eqn(left + step);
        while fr * fl > 0.0 && left < 15.1 {
            left += step;
            fl = fr;
            fr = eqn(left + step);
        }

        ql_require!(left < 15.1, "could not estimate the order of convergence");

        let k = brent_solve(eqn, 1e-8, left + 0.5 * step, left, left + step, fl, fr)?;
        let ts = s.powf(k);
        Ok((ts * fs - self.f_delta_h) / (ts - 1.0))
    }
}

/// Self-contained Brent 1-D root finder matching QuantLib's `Brent::solveImpl`.
fn brent_solve<F: Fn(Real) -> Real>(
    f: F,
    x_accuracy: Real,
    guess: Real,
    mut x_min: Real,
    mut x_max: Real,
    mut fx_min: Real,
    mut fx_max: Real,
) -> Result<Real> {
    const MAX_EVALUATIONS: usize = 100;

    if close(fx_min, 0.0) {
        return Ok(x_min);
    }
    if close(fx_max, 0.0) {
        return Ok(x_max);
    }

    let mut root = guess;
    let mut froot = f(root);
    let mut evals = 1_usize;

    if froot * fx_min < 0.0 {
        x_max = x_min;
        fx_max = fx_min;
    } else {
        x_min = x_max;
        fx_min = fx_max;
    }
    let mut d = root - x_max;
    let mut e = d;

    while evals <= MAX_EVALUATIONS {
        if (froot > 0.0 && fx_max > 0.0) || (froot < 0.0 && fx_max < 0.0) {
            x_max = x_min;
            fx_max = fx_min;
            d = root - x_min;
            e = d;
        }
        if fx_max.abs() < froot.abs() {
            x_min = root;
            root = x_max;
            x_max = x_min;
            fx_min = froot;
            froot = fx_max;
            fx_max = fx_min;
        }

        let x_acc1 = 2.0 * QL_EPSILON * root.abs() + 0.5 * x_accuracy;
        let x_mid = (x_max - root) / 2.0;
        if x_mid.abs() <= x_acc1 || close(froot, 0.0) {
            return Ok(root);
        }

        if e.abs() >= x_acc1 && fx_min.abs() > froot.abs() {
            let s = froot / fx_min;
            let (mut p, mut q) = if close(x_min, x_max) {
                (2.0 * x_mid * s, 1.0 - s)
            } else {
                let q = fx_min / fx_max;
                let r = froot / fx_max;
                (
                    s * (2.0 * x_mid * q * (q - r) - (root - x_min) * (r - 1.0)),
                    (q - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * x_mid * q - (x_acc1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = x_mid;
                e = d;
            }
        } else {
            d = x_mid;
            e = d;
        }

        x_min = root;
        fx_min = froot;
        if d.abs() > x_acc1 {
            root += d;
        } else {
            root += if x_mid >= 0.0 {
                x_acc1.abs()
            } else {
                -x_acc1.abs()
            };
        }
        froot = f(root);
        evals += 1;
    }

    Err(QlError::NotConverged(format!(
        "maximum number of function evaluations ({MAX_EVALUATIONS}) exceeded"
    )))
}
