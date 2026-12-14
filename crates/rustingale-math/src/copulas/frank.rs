//! Frank copula and random number generator matching
//! `ql/math/copulas/frankcopula.{hpp,cpp}` and `ql/experimental/math/frankcopularng.hpp`.

use crate::copulas::{Copula, validate_unit_interval};
use crate::randomnumbers::UniformRng;
use crate::statistics::Sample;
use rustingale_core::{Real, Result, ql_require};

/// Frank bivariate copula (`QuantLib::FrankCopula`).
///
/// Defined for $\theta \ne 0$ as
/// $$C_\theta(x, y) = -\frac{1}{\theta} \ln\left(1 + \frac{(e^{-\theta x} - 1)(e^{-\theta y} - 1)}{e^{-\theta} - 1}\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrankCopula {
    theta: Real,
}

impl FrankCopula {
    /// Creates a Frank copula with parameter `theta != 0.0`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(theta.is_finite(), "theta ({theta}) must be finite");
        {
            ql_require!(theta != 0.0, "theta ({theta}) must be different from 0");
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
        Ok(-1.0 / self.theta
            * (1.0
                + ((-self.theta * x).exp() - 1.0) * ((-self.theta * y).exp() - 1.0)
                    / ((-self.theta).exp() - 1.0))
                .ln())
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

impl Copula for FrankCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}

/// Frank copula random-number generator (`QuantLib::FrankCopulaRng<RNG>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrankCopulaRng<RNG> {
    theta: Real,
    uniform_generator: RNG,
}

impl<RNG: UniformRng> FrankCopulaRng<RNG> {
    /// Creates a Frank copula RNG wrapping `uniform_generator` with parameter `theta != 0.0`.
    pub fn new(uniform_generator: RNG, theta: Real) -> Result<Self> {
        ql_require!(theta.is_finite(), "theta ({theta}) must be finite");
        {
            ql_require!(theta != 0.0, "theta ({theta}) must be different from 0");
        }
        Ok(Self {
            theta,
            uniform_generator,
        })
    }

    /// Copula parameter $\theta$.
    #[must_use]
    pub const fn theta(&self) -> Real {
        self.theta
    }

    /// Draws the next 2-dimensional sample `(u1, u2)` from the Frank copula.
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors QuantLib next() method"
    )]
    pub fn next(&mut self) -> Sample<Vec<Real>> {
        let v1 = self.uniform_generator.next();
        let v2 = self.uniform_generator.next();
        let u1 = v1.value;
        let exp_tv1 = (-self.theta * u1).exp();
        let u2 = (-1.0 / self.theta)
            * (1.0
                + (v2.value * (1.0 - (-self.theta).exp()))
                    / (v2.value * (exp_tv1 - 1.0) - exp_tv1))
                .ln();
        Sample::new(vec![u1, u2], v1.weight * v2.weight)
    }
}
