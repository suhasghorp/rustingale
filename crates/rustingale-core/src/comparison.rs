//! Floating-point comparison helpers matching `ql/math/comparison.hpp`.

#![expect(
    clippy::float_cmp,
    reason = "exact equality short-circuit and zero checks in Knuth closeness test"
)]

use crate::types::{QL_EPSILON, Real, Size};

/// Default ULP multiplier used by [`close`] and [`close_enough`].
pub const DEFAULT_TOLERANCE_MULTIPLIER: Size = 42;

/// Checks floating-point equality following Knuth's strong closeness test:
/// $|x - y| \le \varepsilon |x| \land |x - y| \le \varepsilon |y|$
/// with $\varepsilon = 42 \cdot \mathrm{QL\_EPSILON}$.
///
/// # Examples
///
/// ```
/// use rustingale_core::{QL_EPSILON, close};
///
/// assert!(close(1.0, 1.0 + 4.0 * QL_EPSILON));
/// assert!(!close(1.0, 2.0));
/// ```
#[must_use]
#[inline]
pub fn close(x: Real, y: Real) -> bool {
    close_n(x, y, DEFAULT_TOLERANCE_MULTIPLIER)
}

/// Checks floating-point equality with custom epsilon multiplier `n`:
/// $|x - y| \le (n \cdot \mathrm{QL\_EPSILON}) |x| \land |x - y| \le (n \cdot \mathrm{QL\_EPSILON}) |y|$.
#[must_use]
#[inline]
pub fn close_n(x: Real, y: Real, n: Size) -> bool {
    if x == y {
        return true;
    }
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    let diff = (x - y).abs();
    let tolerance = (n as Real) * QL_EPSILON;
    if x == 0.0 || y == 0.0 {
        return diff < (tolerance * tolerance);
    }
    diff <= tolerance * x.abs() && diff <= tolerance * y.abs()
}

/// Checks floating-point equality following Knuth's weak closeness test:
/// $|x - y| \le \varepsilon |x| \lor |x - y| \le \varepsilon |y|$
/// with $\varepsilon = 42 \cdot \mathrm{QL\_EPSILON}$.
#[must_use]
#[inline]
pub fn close_enough(x: Real, y: Real) -> bool {
    close_enough_n(x, y, DEFAULT_TOLERANCE_MULTIPLIER)
}

/// Checks floating-point equality (weak test) with custom epsilon multiplier `n`:
/// $|x - y| \le (n \cdot \mathrm{QL\_EPSILON}) |x| \lor |x - y| \le (n \cdot \mathrm{QL\_EPSILON}) |y|$.
#[must_use]
#[inline]
pub fn close_enough_n(x: Real, y: Real, n: Size) -> bool {
    if x == y {
        return true;
    }
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    let diff = (x - y).abs();
    let tolerance = (n as Real) * QL_EPSILON;
    if x == 0.0 || y == 0.0 {
        return diff < (tolerance * tolerance);
    }
    diff <= tolerance * x.abs() || diff <= tolerance * y.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_and_zero_closeness() {
        assert!(close(1.0, 1.0));
        assert!(close(0.0, -0.0));
        assert!(close(1.0, 1.0 + 10.0 * QL_EPSILON));
        assert!(!close(1.0, 1.0 + 100.0 * QL_EPSILON));
        assert!(close(0.0, 1e-35));
        assert!(!close(0.0, 1e-10));
        assert!(close_enough_n(1.0, 1.0 + 100.0 * QL_EPSILON, 150));
    }

    #[test]
    fn non_finite_values() {
        assert!(close(Real::INFINITY, Real::INFINITY));
        assert!(close(Real::NEG_INFINITY, Real::NEG_INFINITY));
        assert!(!close(Real::INFINITY, Real::NEG_INFINITY));
        assert!(!close_enough(Real::INFINITY, Real::NEG_INFINITY));
        assert!(!close_enough(1.0, Real::INFINITY));
        assert!(!close(Real::NAN, Real::NAN));
        assert!(!close_enough(Real::NAN, 0.0));
    }
}
