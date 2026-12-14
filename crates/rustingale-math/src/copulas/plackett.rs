//! Plackett copula matching `ql/math/copulas/plackettcopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use rustingale_core::{Real, Result, ql_require};

/// Plackett bivariate copula (`QuantLib::PlackettCopula`).
///
/// Defined for $\theta \ge 0, \theta \ne 1$ as
/// $$C_\theta(x, y) = \frac{[1 + (\theta - 1)(x + y)] - \sqrt{[1 + (\theta - 1)(x + y)]^2 - 4 x y \theta (\theta - 1)}}{2(\theta - 1)}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlackettCopula {
    theta: Real,
}

impl PlackettCopula {
    /// Creates a Plackett copula with parameter `theta >= 0.0` and `theta != 1.0`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(
            theta >= 0.0,
            "theta ({theta}) must be greater or equal to 0"
        );
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        {
            ql_require!(theta != 1.0, "theta ({theta}) must be different from 1");
        }
        Ok(Self { theta })
    }

    /// Copula parameter $\theta$.
    #[must_use]
    pub const fn theta(&self) -> Real {
        self.theta
    }

    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`.
    pub fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        validate_unit_interval(x, y)?;
        let tm1 = self.theta - 1.0;
        let term = 1.0 + tm1 * (x + y);
        Ok((term - (term * term - 4.0 * x * y * self.theta * tm1).sqrt()) / (2.0 * tm1))
    }

    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`.
    ///
    /// # Panics
    /// Panics if `x` or `y` is outside `[0, 1]`.
    #[must_use]
    pub fn value(&self, x: Real, y: Real) -> Real {
        self.try_value(x, y).unwrap_or_else(|e| panic!("{e}"))
    }
}

impl Copula for PlackettCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
