//! Farlie–Gumbel–Morgenstern copula and random number generator matching
//! `ql/math/copulas/farliegumbelmorgensterncopula.{hpp,cpp}` and
//! `ql/experimental/math/farliegumbelmorgensterncopularng.hpp`.

use crate::copulas::{Copula, validate_unit_interval};
use crate::randomnumbers::UniformRng;
use crate::statistics::Sample;
use rustingale_core::{Real, Result, ql_require};

/// Farlie–Gumbel–Morgenstern bivariate copula (`QuantLib::FarlieGumbelMorgensternCopula`).
///
/// Defined for $\theta \in [-1, 1]$ as
/// $$C_\theta(x, y) = xy + \theta xy (1 - x)(1 - y).$$
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FarlieGumbelMorgensternCopula {
    theta: Real,
}

impl FarlieGumbelMorgensternCopula {
    /// Creates a Farlie–Gumbel–Morgenstern copula with parameter `theta` in `[-1, 1]`.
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
        Ok(x * y + self.theta * x * y * (1.0 - x) * (1.0 - y))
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

impl Copula for FarlieGumbelMorgensternCopula {
    #[inline]
    fn try_value(&self, x: Real, y: Real) -> Result<Real> {
        Self::try_value(self, x, y)
    }
}

/// Farlie–Gumbel–Morgenstern copula random-number generator
/// (`QuantLib::FarlieGumbelMorgensternCopulaRng<RNG>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FarlieGumbelMorgensternCopulaRng<RNG> {
    theta: Real,
    uniform_generator: RNG,
}

impl<RNG: UniformRng> FarlieGumbelMorgensternCopulaRng<RNG> {
    /// Creates an FGM copula RNG wrapping `uniform_generator` with parameter `theta` in `[-1, 1]`.
    pub fn new(uniform_generator: RNG, theta: Real) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&theta),
            "theta ({theta}) must be in [-1,1]"
        );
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

    /// Draws the next 2-dimensional sample `(u1, u2)` from the FGM copula.
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors QuantLib next() method"
    )]
    pub fn next(&mut self) -> Sample<Vec<Real>> {
        let v1 = self.uniform_generator.next();
        let v2 = self.uniform_generator.next();
        let u1 = v1.value;
        let a = self.theta * (2.0 * u1 - 1.0);
        let b = (1.0 - a).powi(2) + 4.0 * self.theta * v2.value * (2.0 * u1 - 1.0);
        let u2 = (2.0 * v2.value) / (b.sqrt() + 1.0 - a);
        Sample::new(vec![u1, u2], v1.weight * v2.weight)
    }
}
