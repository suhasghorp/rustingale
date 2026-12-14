//! Incomplete Gamma function matching `ql/math/incompletegamma.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use rustingale_core::{Integer, QL_EPSILON, QlError, Real, Result, ql_require};

/// Default accuracy for [`incomplete_gamma_function`].
pub const DEFAULT_INCOMPLETE_GAMMA_ACCURACY: Real = 1.0e-13;

/// Default maximum iteration count for [`incomplete_gamma_function`].
pub const DEFAULT_INCOMPLETE_GAMMA_MAX_ITERATION: Integer = 100;

/// Evaluates the regularized lower incomplete gamma function $P(a, x)$
/// (`QuantLib::incompleteGammaFunction`).
///
/// Algorithm inspired by *Numerical Recipes in C* (2nd ed., chapter 6).
pub fn incomplete_gamma_function(
    a: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    ql_require!(a > 0.0, "non-positive a is not allowed");
    ql_require!(x >= 0.0, "negative x non allowed");

    if x < a + 1.0 {
        incomplete_gamma_function_series_repr(a, x, accuracy, max_iteration)
    } else {
        Ok(1.0 - incomplete_gamma_function_continued_fraction_repr(a, x, accuracy, max_iteration)?)
    }
}

/// Evaluates [`incomplete_gamma_function`] with QuantLib's default accuracy (`1e-13`) and
/// maximum iterations (`100`).
pub fn incomplete_gamma_function_default(a: Real, x: Real) -> Result<Real> {
    incomplete_gamma_function(
        a,
        x,
        DEFAULT_INCOMPLETE_GAMMA_ACCURACY,
        DEFAULT_INCOMPLETE_GAMMA_MAX_ITERATION,
    )
}

/// Series representation of the regularized lower incomplete gamma function $P(a, x)$
/// (`QuantLib::incompleteGammaFunctionSeriesRepr`).
pub fn incomplete_gamma_function_series_repr(
    a: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    if x == 0.0 {
        return Ok(0.0);
    }

    let gln = GammaFunction.log_value(a)?;
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 1..=max_iteration {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * accuracy {
            return Ok(sum * (-x + a * x.ln() - gln).exp());
        }
    }
    Err(QlError::NotConverged("accuracy not reached".to_string()))
}

/// Continued fraction representation of the regularized upper incomplete gamma function
/// $Q(a, x) = 1 - P(a, x)$ (`QuantLib::incompleteGammaFunctionContinuedFractionRepr`).
pub fn incomplete_gamma_function_continued_fraction_repr(
    a: Real,
    x: Real,
    accuracy: Real,
    max_iteration: Integer,
) -> Result<Real> {
    let gln = GammaFunction.log_value(a)?;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / QL_EPSILON;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=max_iteration {
        let fi = Real::from(i);
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < QL_EPSILON {
            d = QL_EPSILON;
        }
        c = b + an / c;
        if c.abs() < QL_EPSILON {
            c = QL_EPSILON;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < accuracy {
            return Ok((-x + a * x.ln() - gln).exp() * h);
        }
    }

    Err(QlError::NotConverged("accuracy not reached".to_string()))
}
