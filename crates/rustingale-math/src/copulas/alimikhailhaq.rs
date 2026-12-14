//! Ali–Mikhail–Haq copula matching `ql/math/copulas/alimikhailhaqcopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use rustingale_core::{Real, Result, ql_require};

/// Ali–Mikhail–Haq bivariate copula (`QuantLib::AliMikhailHaqCopula`).
///
/// Defined for $\theta \in [-1, 1]$ as
/// $$C_\theta(x, y) = \frac{xy}{1 - \theta (1 - x)(1 - y)}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AliMikhailHaqCopula {
    theta: Real,
}

impl AliMikhailHaqCopula {
    /// Creates an Ali–Mikhail–Haq copula with parameter `theta` in `[-1, 1]`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&theta),
            "theta ({theta}) must be in [-1,1]"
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
        Ok((x * y) / (1.0 - self.theta * (1.0 - x) * (1.0 - y)))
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

impl Copula for AliMikhailHaqCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
