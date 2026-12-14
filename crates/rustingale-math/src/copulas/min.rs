//! Min (countermonotonicity / Fréchet–Hoeffding lower bound) copula matching
//! `ql/math/copulas/mincopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use rustingale_core::{Real, Result};

/// Fréchet–Hoeffding lower-bound (countermonotonicity) copula (`QuantLib::MinCopula`).
///
/// Defined as $W(x, y) = \max(x + y - 1, 0)$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinCopula;

impl MinCopula {
    /// Creates a min copula.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`.
    pub fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        validate_unit_interval(x, y)?;
        Ok((x + y - 1.0).max(0.0))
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

impl Copula for MinCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
