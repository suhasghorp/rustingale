//! Galambos copula matching `ql/math/copulas/galamboscopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use rustingale_core::{Real, Result, ql_require};

/// Galambos extreme-value bivariate copula (`QuantLib::GalambosCopula`).
///
/// Defined for $\theta \ge 0$ as
/// $$C_\theta(x, y) = x y \exp\left(\left((-\ln x)^{-\theta} + (-\ln y)^{-\theta}\right)^{-1/\theta}\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GalambosCopula {
    theta: Real,
}

impl GalambosCopula {
    /// Creates a Galambos copula with parameter `theta >= 0.0`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(
            theta >= 0.0,
            "theta ({theta}) must be greater or equal to 0"
        );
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
        if x == 0.0 || y == 0.0 {
            return Ok(0.0);
        }
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if x == 1.0 {
            return Ok(y);
        }
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if y == 1.0 {
            return Ok(x);
        }
        Ok(x * y
            * ((-x.ln()).powf(-self.theta) + (-y.ln()).powf(-self.theta))
                .powf(-1.0 / self.theta)
                .exp())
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

impl Copula for GalambosCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
