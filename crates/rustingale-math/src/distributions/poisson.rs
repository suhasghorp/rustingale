//! Poisson, cumulative Poisson, and inverse cumulative Poisson distributions
//! matching `ql/math/distributions/poissondistribution.hpp`.

use crate::functions::factorial::Factorial;
use crate::functions::gamma::GammaFunction;
use crate::functions::incomplete_gamma::incomplete_gamma_function_default;
pub use crate::randomnumbers::InverseCumulativePoisson;
use rustingale_core::{BigNatural, Natural, Real, Result, ql_require};

/// Computes $\ln(n!)$ for any `BigNatural` (`u64`).
#[inline]
fn factorial_ln(n: BigNatural) -> Real {
    if let Ok(n32) = Natural::try_from(n) {
        Factorial::ln(n32)
    } else {
        GammaFunction
            .log_value((n as Real) + 1.0)
            .unwrap_or(Real::INFINITY)
    }
}

/// Poisson probability mass function (`QuantLib::PoissonDistribution`).
///
/// Given a non-negative integer $k$, returns $\frac{\mu^k e^{-\mu}}{k!}$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoissonDistribution {
    mu: Real,
    log_mu: Real,
}

impl PoissonDistribution {
    /// Creates a Poisson distribution with mean `mu >= 0.0`.
    pub fn new(mu: Real) -> Result<Self> {
        ql_require!(mu >= 0.0, "mu must be non negative ({mu} not allowed)");
        let log_mu = if mu == 0.0 { 0.0 } else { mu.ln() };
        Ok(Self { mu, log_mu })
    }

    /// Mean parameter $\mu$.
    #[must_use]
    pub const fn mu(&self) -> Real {
        self.mu
    }

    /// Evaluates the Poisson probability mass function $P(X = k)$.
    #[must_use]
    pub fn value(&self, k: BigNatural) -> Real {
        if self.mu == 0.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }
        let log_factorial = factorial_ln(k);
        ((k as Real) * self.log_mu - log_factorial - self.mu).exp()
    }
}

/// Cumulative Poisson distribution function (`QuantLib::CumulativePoissonDistribution`).
///
/// Evaluates $P(X \le k) = 1 - P(k + 1, \mu)$ via the regularized incomplete gamma function.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativePoissonDistribution {
    mu: Real,
}

impl CumulativePoissonDistribution {
    /// Creates a cumulative Poisson distribution with mean `mu >= 0.0`.
    pub fn new(mu: Real) -> Result<Self> {
        ql_require!(mu >= 0.0, "mu must be non negative ({mu} not allowed)");
        Ok(Self { mu })
    }

    /// Mean parameter $\mu$.
    #[must_use]
    pub const fn mu(&self) -> Real {
        self.mu
    }

    /// Evaluates the cumulative Poisson probability $P(X \le k)$.
    #[must_use]
    pub fn value(&self, k: BigNatural) -> Real {
        1.0 - incomplete_gamma_function_default((k + 1) as Real, self.mu).unwrap_or(Real::NAN)
    }
}
