//! Clayton copula and random number generator matching
//! `ql/math/copulas/claytoncopula.{hpp,cpp}` and `ql/experimental/math/claytoncopularng.hpp`.

use crate::copulas::{Copula, validate_unit_interval};
use crate::randomnumbers::UniformRng;
use crate::statistics::Sample;
use rustingale_core::{Real, Result, ql_require};

/// Clayton bivariate copula (`QuantLib::ClaytonCopula`).
///
/// Defined for $\theta \ge -1, \theta \ne 0$ as
/// $$C_\theta(x, y) = \max\left((x^{-\theta} + y^{-\theta} - 1)^{-1/\theta},\, 0\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClaytonCopula {
    theta: Real,
}

impl ClaytonCopula {
    /// Creates a Clayton copula with parameter `theta >= -1.0` and `theta != 0.0`.
    pub fn new(theta: Real) -> Result<Self> {
        ql_require!(
            theta >= -1.0,
            "theta ({theta}) must be greater or equal to -1"
        );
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
        Ok((x.powf(-self.theta) + y.powf(-self.theta) - 1.0)
            .powf(-1.0 / self.theta)
            .max(0.0))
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

impl Copula for ClaytonCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}

/// Clayton copula random-number generator (`QuantLib::ClaytonCopulaRng<RNG>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClaytonCopulaRng<RNG> {
    theta: Real,
    uniform_generator: RNG,
}

impl<RNG: UniformRng> ClaytonCopulaRng<RNG> {
    /// Creates a Clayton copula RNG wrapping `uniform_generator` with parameter
    /// `theta >= -1.0` and `theta != 0.0`.
    pub fn new(uniform_generator: RNG, theta: Real) -> Result<Self> {
        ql_require!(
            theta >= -1.0,
            "theta ({theta}) must be greater or equal to -1"
        );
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

    /// Draws the next 2-dimensional sample `(u1, u2)` from the Clayton copula.
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors QuantLib next() method"
    )]
    pub fn next(&mut self) -> Sample<Vec<Real>> {
        let v1 = self.uniform_generator.next();
        let v2 = self.uniform_generator.next();
        let u1 = v1.value;
        let u2 = (v1.value.powf(-self.theta)
            * (v2.value.powf(-self.theta / (self.theta + 1.0)) - 1.0)
            + 1.0)
            .powf(-1.0 / self.theta);
        Sample::new(vec![u1, u2], v1.weight * v2.weight)
    }
}
