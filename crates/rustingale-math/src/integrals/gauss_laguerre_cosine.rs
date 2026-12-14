//! Gauss-Laguerre-Cosine and Gauss-Laguerre-Sine orthogonal polynomials matching
//! `ql/math/integrals/gausslaguerrecosinepolynomial.hpp`.

use crate::integrals::gaussian_orthogonal_polynomial::GaussianOrthogonalPolynomial;
use crate::integrals::moment_based::{MomentBasedGaussianPolynomial, MomentProvider};
use rustingale_core::{Real, Size};

#[derive(Debug, Clone, Copy)]
struct TrigLaguerreMoments {
    u: Real,
    m0_norm: Real,
    is_cosine: bool,
}

impl TrigLaguerreMoments {
    fn moment_m(&self, n: Size) -> Real {
        let denom = 1.0 + self.u * self.u;
        let m0 = if self.is_cosine {
            1.0 / denom
        } else {
            self.u / denom
        };
        if n == 0 {
            return m0;
        }
        let m1 = if self.is_cosine {
            (1.0 - self.u * self.u) / (denom * denom)
        } else {
            2.0 * self.u / (denom * denom)
        };
        if n == 1 {
            return m1;
        }
        let mut prev2 = m0;
        let mut prev1 = m1;
        for k in 2..=n {
            let kf = k as Real;
            let curr = (2.0 * kf * prev1 - kf * (kf - 1.0) * prev2) / denom;
            prev2 = prev1;
            prev1 = curr;
        }
        prev1
    }

    fn fact(n: Size) -> Real {
        let mut res = 1.0;
        for k in 2..=n {
            res *= k as Real;
        }
        res
    }
}

impl MomentProvider for TrigLaguerreMoments {
    fn moment(&self, i: Size) -> Real {
        (self.moment_m(i) + Self::fact(i)) / self.m0_norm
    }

    fn w(&self, x: Real) -> Real {
        let osc = if self.is_cosine {
            (self.u * x).cos()
        } else {
            (self.u * x).sin()
        };
        (-x).exp() * (1.0 + osc) / self.m0_norm
    }
}

/// Gauss-Laguerre-Cosine orthogonal polynomial (`QuantLib::GaussLaguerreCosinePolynomial`)
/// with normalized weight $w(x; u) = e^{-x}(1 + \cos(ux)) / \mu_0$ on $[0, \infty)$.
#[derive(Debug, Clone)]
pub struct GaussLaguerreCosinePolynomial {
    inner: MomentBasedGaussianPolynomial<TrigLaguerreMoments>,
}

impl GaussLaguerreCosinePolynomial {
    /// Creates a new `GaussLaguerreCosinePolynomial` with frequency `u`.
    pub fn new(u: Real) -> Self {
        let m0_norm = 1.0 + 1.0 / (1.0 + u * u);
        Self {
            inner: MomentBasedGaussianPolynomial::new(TrigLaguerreMoments {
                u,
                m0_norm,
                is_cosine: true,
            }),
        }
    }

    /// Evaluates the $n$-th raw moment.
    pub fn moment(&self, n: Size) -> Real {
        self.inner.moment(n)
    }
}

impl GaussianOrthogonalPolynomial for GaussLaguerreCosinePolynomial {
    fn mu_0(&self) -> Real {
        self.inner.mu_0()
    }
    fn alpha(&self, i: Size) -> Real {
        self.inner.alpha(i)
    }
    fn beta(&self, i: Size) -> Real {
        self.inner.beta(i)
    }
    fn w(&self, x: Real) -> Real {
        self.inner.w(x)
    }
    fn log_w(&self, x: Real) -> Real {
        self.inner.log_w(x)
    }
}

/// Gauss-Laguerre-Sine orthogonal polynomial (`QuantLib::GaussLaguerreSinePolynomial`)
/// with normalized weight $w(x; u) = e^{-x}(1 + \sin(ux)) / \mu_0$ on $[0, \infty)$.
#[derive(Debug, Clone)]
pub struct GaussLaguerreSinePolynomial {
    inner: MomentBasedGaussianPolynomial<TrigLaguerreMoments>,
}

impl GaussLaguerreSinePolynomial {
    /// Creates a new `GaussLaguerreSinePolynomial` with frequency `u`.
    pub fn new(u: Real) -> Self {
        let m0_norm = 1.0 + u / (1.0 + u * u);
        Self {
            inner: MomentBasedGaussianPolynomial::new(TrigLaguerreMoments {
                u,
                m0_norm,
                is_cosine: false,
            }),
        }
    }

    /// Evaluates the $n$-th raw moment.
    pub fn moment(&self, n: Size) -> Real {
        self.inner.moment(n)
    }
}

impl GaussianOrthogonalPolynomial for GaussLaguerreSinePolynomial {
    fn mu_0(&self) -> Real {
        self.inner.mu_0()
    }
    fn alpha(&self, i: Size) -> Real {
        self.inner.alpha(i)
    }
    fn beta(&self, i: Size) -> Real {
        self.inner.beta(i)
    }
    fn w(&self, x: Real) -> Real {
        self.inner.w(x)
    }
    fn log_w(&self, x: Real) -> Real {
        self.inner.log_w(x)
    }
}
