//! Binomial distribution, cumulative binomial distribution, and binomial coefficients
//! matching `ql/math/distributions/binomialdistribution.hpp`.

use crate::functions::beta::incomplete_beta_default;
use crate::functions::factorial::Factorial;
use crate::functions::gamma::GammaFunction;
use rustingale_core::{BigNatural, Natural, Probability, QL_MAX_REAL, Real, Result, ql_require};

/// Computes $\ln(n!)$ for any `BigNatural` (`u64`), using [`Factorial::ln`] within `u32`
/// range and [`GammaFunction::log_value`] above.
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

/// Natural logarithm of the binomial coefficient $\ln \binom{n}{k}$
/// (`QuantLib::binomialCoefficientLn`).
pub fn binomial_coefficient_ln(n: BigNatural, k: BigNatural) -> Result<Real> {
    ql_require!(n >= k, "n<k not allowed");
    Ok(factorial_ln(n) - factorial_ln(k) - factorial_ln(n - k))
}

/// Binomial coefficient $\binom{n}{k}$ (`QuantLib::binomialCoefficient`).
pub fn binomial_coefficient(n: BigNatural, k: BigNatural) -> Result<Real> {
    Ok((0.5 + binomial_coefficient_ln(n, k)?.exp()).floor())
}

/// Binomial probability mass function (`QuantLib::BinomialDistribution`).
///
/// Given a non-negative integer $k$, returns $\binom{n}{k} p^k (1 - p)^{n - k}$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BinomialDistribution {
    n: BigNatural,
    log_p: Real,
    log_one_minus_p: Real,
}

impl BinomialDistribution {
    /// Creates a binomial PMF with success probability `p` in `[0, 1]` and `n` trials.
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    pub fn new(p: Probability, n: BigNatural) -> Result<Self> {
        let (log_p, log_one_minus_p) = if p == 0.0 {
            (-QL_MAX_REAL, 0.0)
        } else if p == 1.0 {
            (0.0, -QL_MAX_REAL)
        } else {
            ql_require!(p > 0.0, "negative p not allowed");
            ql_require!(p < 1.0, "p>1.0 not allowed");
            (p.ln(), (1.0 - p).ln())
        };
        Ok(Self {
            n,
            log_p,
            log_one_minus_p,
        })
    }

    /// Number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> BigNatural {
        self.n
    }

    /// Evaluates the binomial probability mass function $P(X = k)$.
    #[must_use]
    pub fn value(&self, k: BigNatural) -> Real {
        if k > self.n {
            return 0.0;
        }
        if self.log_p == 0.0 {
            return if k == self.n { 1.0 } else { 0.0 };
        }
        if self.log_one_minus_p == 0.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }
        let coeff_ln = binomial_coefficient_ln(self.n, k).unwrap_or(0.0);
        (coeff_ln + (k as Real) * self.log_p + ((self.n - k) as Real) * self.log_one_minus_p).exp()
    }
}

/// Cumulative binomial distribution function (`QuantLib::CumulativeBinomialDistribution`).
///
/// Evaluates $P(X \le k) = 1 - I_p(k + 1, n - k)$ for $k < n$ and $1$ for $k \ge n$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativeBinomialDistribution {
    n: BigNatural,
    p: Probability,
}

impl CumulativeBinomialDistribution {
    /// Creates a cumulative binomial distribution with success probability `p` in `[0, 1]`
    /// and `n` trials.
    pub fn new(p: Probability, n: BigNatural) -> Result<Self> {
        ql_require!(p >= 0.0, "negative p not allowed");
        ql_require!(p <= 1.0, "p>1.0 not allowed");
        Ok(Self { n, p })
    }

    /// Number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> BigNatural {
        self.n
    }

    /// Success probability $p$.
    #[must_use]
    pub const fn p(&self) -> Probability {
        self.p
    }

    /// Evaluates the cumulative binomial probability $P(X \le k)$.
    #[must_use]
    pub fn value(&self, k: BigNatural) -> Real {
        if k >= self.n {
            1.0
        } else {
            1.0 - incomplete_beta_default((k + 1) as Real, (self.n - k) as Real, self.p)
                .unwrap_or(Real::NAN)
        }
    }
}

/// Peizer–Pratt method 2 inversion (`QuantLib::PeizerPrattMethod2Inversion`).
///
/// Given an odd integer `n` and a real number `z`, returns $p$ such that:
/// $$1 - \mathrm{CumulativeBinomialDistribution}\left(\frac{n-1}{2}, n, p\right)
/// \approx \mathrm{CumulativeNormalDistribution}(z).$$
pub fn peizer_pratt_method2_inversion(z: Real, n: BigNatural) -> Result<Real> {
    ql_require!(n % 2 == 1, "n must be an odd number: {n} not allowed");

    let nf = n as Real;
    let mut result = z / (nf + 1.0 / 3.0 + 0.1 / (nf + 1.0));
    result *= result;
    result = (-result * (nf + 1.0 / 6.0)).exp();
    let root = (1.0 - result).sqrt();
    // 0.5*(1.0-root) rewritten to keep its digits as root nears 1
    if z > 0.0 {
        Ok(f64::midpoint(1.0, root))
    } else {
        Ok(0.5 * result / (1.0 + root))
    }
}
