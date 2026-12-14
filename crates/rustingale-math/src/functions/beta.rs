//! Beta and incomplete beta functions matching `ql/math/beta.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use rustingale_core::{Integer, QL_EPSILON, QlError, Real, Result, ql_require};

/// Default accuracy for [`beta_continued_fraction`] and [`incomplete_beta`].
pub const DEFAULT_BETA_ACCURACY: Real = 1e-16;

/// Default maximum iteration count for [`beta_continued_fraction`] and [`incomplete_beta`].
pub const DEFAULT_BETA_MAX_ITERATION: Integer = 100;

/// Evaluates the Euler Beta function $B(z, w) = \frac{\Gamma(z)\Gamma(w)}{\Gamma(z + w)}$
/// (`QuantLib::betaFunction`).
pub fn beta(z: Real, w: Real) -> Result<Real> {
    let gamma = GammaFunction;
    Ok((gamma.log_value(z)? + gamma.log_value(w)? - gamma.log_value(z + w)?).exp())
}

/// Alias matching `QuantLib::betaFunction`.
pub fn beta_function(z: Real, w: Real) -> Result<Real> {
    beta(z, w)
}

/// Continued fraction evaluation for the incomplete beta function
/// (`QuantLib::betaContinuedFraction`).
///
/// Algorithm inspired by *Numerical Recipes in C* (2nd ed., chapter 6).
pub fn beta_continued_fraction(
    a: Real,
    b: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < QL_EPSILON {
        d = QL_EPSILON;
    }
    d = 1.0 / d;
    let mut result = d;

    for m in 1..=max_iteration {
        let mf = Real::from(m);
        let m2 = Real::from(2 * m);
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < QL_EPSILON {
            d = QL_EPSILON;
        }
        c = 1.0 + aa / c;
        if c.abs() < QL_EPSILON {
            c = QL_EPSILON;
        }
        d = 1.0 / d;
        result *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < QL_EPSILON {
            d = QL_EPSILON;
        }
        c = 1.0 + aa / c;
        if c.abs() < QL_EPSILON {
            c = QL_EPSILON;
        }
        d = 1.0 / d;
        let del = d * c;
        result *= del;
        if (del - 1.0).abs() < accuracy {
            return Ok(result);
        }
    }

    Err(QlError::NotConverged(
        "a or b too big, or maxIteration too small in betacf".to_string(),
    ))
}

/// Evaluates the regularized incomplete beta function $I_x(a, b)$
/// (`QuantLib::incompleteBetaFunction`).
///
/// Algorithm inspired by *Numerical Recipes in C* (2nd ed., chapter 6).
pub fn incomplete_beta(
    a: Real,
    b: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    ql_require!(a > 0.0, "a must be greater than zero");
    ql_require!(b > 0.0, "b must be greater than zero");

    if x == 0.0 {
        return Ok(0.0);
    }
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    if x == 1.0 {
        return Ok(1.0);
    }
    ql_require!(x > 0.0 && x < 1.0, "x must be in [0,1]");

    let gamma = GammaFunction;
    let result = (gamma.log_value(a + b)? - gamma.log_value(a)? - gamma.log_value(b)?
        + a * x.ln()
        + b * (1.0 - x).ln())
    .exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok(result * beta_continued_fraction(a, b, x, accuracy, max_iteration)? / a)
    } else {
        Ok(1.0 - result * beta_continued_fraction(b, a, 1.0 - x, accuracy, max_iteration)? / b)
    }
}

/// Evaluates [`incomplete_beta`] with QuantLib's default accuracy (`1e-16`) and
/// maximum iterations (`100`).
pub fn incomplete_beta_default(a: Real, b: Real, x: Real) -> Result<Real> {
    incomplete_beta(a, b, x, DEFAULT_BETA_ACCURACY, DEFAULT_BETA_MAX_ITERATION)
}

/// Alias matching `QuantLib::incompleteBetaFunction`.
pub fn incomplete_beta_function(
    a: Real,
    b: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    incomplete_beta(a, b, x, accuracy, max_iteration)
}
