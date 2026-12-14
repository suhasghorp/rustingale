//! Hüsler–Reiss copula matching `ql/math/copulas/huslerreisscopula.{hpp,cpp}`.

use crate::copulas::{Copula, validate_unit_interval};
use crate::distributions::CumulativeNormalDistribution;
use rustingale_core::{Real, Result, ql_require};

/// Hüsler–Reiss extreme-value bivariate copula (`QuantLib::HuslerReissCopula`).
///
/// Defined for $\theta \ge 0$ as
/// $$C_\theta(x, y) = x^{\Phi\left(\frac{1}{\theta} + \frac{\theta}{2}\ln\frac{-\ln x}{-\ln y}\right)}
/// \, y^{\Phi\left(\frac{1}{\theta} + \frac{\theta}{2}\ln\frac{-\ln y}{-\ln x}\right)}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuslerReissCopula {
    theta: Real,
    cum_normal: CumulativeNormalDistribution,
}

impl HuslerReissCopula {
    /// Creates a Hüsler–Reiss copula with parameter `theta >= 0.0`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(
            theta >= 0.0,
            "theta ({theta}) must be greater or equal to 0"
        );
        Ok(Self {
            theta,
            cum_normal: CumulativeNormalDistribution::standard(),
        })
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
        let lx = -x.ln();
        let ly = -y.ln();
        let p1 = self
            .cum_normal
            .value(1.0 / self.theta + 0.5 * self.theta * (lx / ly).ln());
        let p2 = self
            .cum_normal
            .value(1.0 / self.theta + 0.5 * self.theta * (ly / lx).ln());
        Ok(x.powf(p1) * y.powf(p2))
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

impl Copula for HuslerReissCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}
