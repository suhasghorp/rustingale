//! Marshall–Olkin copula matching `ql/math/copulas/marshallolkincopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use rustingale_core::{Real, Result, ql_require};

/// Marshall–Olkin bivariate copula (`QuantLib::MarshallOlkinCopula`).
///
/// Defined for $a_1, a_2 \ge 0$ as
/// $$C_{a_1, a_2}(x, y) = \min\left(y x^{1 - a_1},\, x y^{1 - a_2}\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarshallOlkinCopula {
    a1: Real,
    a2: Real,
}

impl MarshallOlkinCopula {
    /// Creates a Marshall–Olkin copula with non-negative parameters `a1 >= 0.0`, `a2 >= 0.0`.
    pub fn new(a1: Real, a2: Real) -> Result<Self> {
        ql_require!(a1 >= 0.0, "1st parameter ({a1}) must be non-negative");
        ql_require!(a2 >= 0.0, "2nd parameter ({a2}) must be non-negative");
        Ok(Self {
            a1: 1.0 - a1,
            a2: 1.0 - a2,
        })
    }

    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`.
    pub fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        validate_unit_interval(x, y)?;
        Ok((y * x.powf(self.a1)).min(x * y.powf(self.a2)))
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

impl Copula for MarshallOlkinCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
