//! Pareto type I distribution matching `ql/experimental/math/levyflightdistribution.hpp`.

use crate::randomnumbers::UniformRng;
use rustingale_core::{Real, Result, ql_require};

/// Distribution of the steps of a Lévy flight, or Pareto type I
/// (`QuantLib::LevyFlightDistribution`).
///
/// Its density is $p(x) = \alpha x_m^\alpha / x^{\alpha+1}$ for $x \ge x_m$. The variance is
/// infinite for $\alpha \le 2$, the usual case for Lévy flights.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LevyFlightDistribution {
    xm: Real,
    alpha: Real,
}

impl LevyFlightDistribution {
    /// Creates the distribution with minimum `xm` and exponent `alpha`.
    ///
    /// # Errors
    /// Returns an error unless both are positive.
    pub fn new(xm: Real, alpha: Real) -> Result<Self> {
        ql_require!(xm > 0.0, "xm must be larger than 0");
        ql_require!(alpha > 0.0, "alpha must be larger than 0");
        Ok(Self { xm, alpha })
    }

    /// Smallest value that the distribution can produce.
    pub const fn xm(&self) -> Real {
        self.xm
    }

    /// Exponent of the tail.
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// Probability density at `x`.
    pub fn value(&self, x: Real) -> Real {
        if x < self.xm {
            0.0
        } else {
            self.alpha * (self.xm / x).powf(self.alpha) / x
        }
    }

    /// Draws a value, using one uniform number of `rng`.
    pub fn sample<R: UniformRng + ?Sized>(&self, rng: &mut R) -> Real {
        self.xm * rng.next_real().powf(-1.0 / self.alpha)
    }
}
