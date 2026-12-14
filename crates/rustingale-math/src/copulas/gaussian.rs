//! Gaussian copula matching `ql/math/copulas/gaussiancopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use crate::distributions::{BivariateCumulativeNormalDistributionWe04DP, InverseCumulativeNormal};
use rustingale_core::{Real, Result, ql_require};

/// Gaussian bivariate copula (`QuantLib::GaussianCopula`).
///
/// Defined for $\rho \in [-1, 1]$ as
/// $$C_\rho(x, y) = \Phi_2(\Phi^{-1}(x), \Phi^{-1}(y); \rho).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianCopula {
    rho: Real,
    bivariate_normal_cdf: BivariateCumulativeNormalDistributionWe04DP,
    inv_cum_normal: InverseCumulativeNormal,
}

impl GaussianCopula {
    /// Creates a Gaussian copula with correlation `rho` in `[-1, 1]`.
    pub fn new(rho: Real) -> Result<Self> {
        ql_require!((-1.0..=1.0).contains(&rho), "rho ({rho}) must be in [-1,1]");
        let bivariate_normal_cdf = BivariateCumulativeNormalDistributionWe04DP::new(rho)?;
        Ok(Self {
            rho,
            bivariate_normal_cdf,
            inv_cum_normal: InverseCumulativeNormal::standard(),
        })
    }

    /// Correlation parameter $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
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
        let zx = self.inv_cum_normal.try_value(x)?;
        let zy = self.inv_cum_normal.try_value(y)?;
        Ok(self.bivariate_normal_cdf.value(zx, zy))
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

impl Copula for GaussianCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
