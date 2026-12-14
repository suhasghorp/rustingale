//! Orthogonal polynomials for Gaussian quadratures matching
//! `ql/math/integrals/gaussianorthogonalpolynomial.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use rustingale_core::constants::{M_LN2, M_PI, M_PI_2};
use rustingale_core::{Real, Result, Size, close_enough, ql_require};

/// Orthogonal polynomial family defined by the three-term recurrence
/// $P_{k+1}(x) = (x - \alpha_k) P_k(x) - \beta_k P_{k-1}(x)$ and
/// $\mu_0 = \int w(x)\,dx$ (`QuantLib::GaussianOrthogonalPolynomial`).
pub trait GaussianOrthogonalPolynomial: Send + Sync {
    /// Zeroth moment $\mu_0 = \int w(x)\,dx$.
    fn mu_0(&self) -> Real;

    /// Recurrence coefficient $\alpha_i$.
    fn alpha(&self, i: Size) -> Real;

    /// Recurrence coefficient $\beta_i$.
    fn beta(&self, i: Size) -> Real;

    /// Weight function $w(x)$.
    fn w(&self, x: Real) -> Real;

    /// Natural logarithm $\ln w(x)$, kept finite past the range where $w(x)$ underflows.
    fn log_w(&self, x: Real) -> Real {
        self.w(x).ln()
    }

    /// Evaluates the monic orthogonal polynomial $P_n(x)$.
    fn value(&self, n: Size, x: Real) -> Real {
        match n {
            0 => 1.0,
            1 => x - self.alpha(0),
            _ => {
                (x - self.alpha(n - 1)) * self.value(n - 1, x)
                    - self.beta(n - 1) * self.value(n - 2, x)
            }
        }
    }

    /// Evaluates $\sqrt{w(x)} \, P_n(x)$.
    fn weighted_value(&self, n: Size, x: Real) -> Real {
        self.w(x).sqrt() * self.value(n, x)
    }
}

/// Generalized Gauss-Laguerre polynomial (`QuantLib::GaussLaguerrePolynomial`)
/// with weight $w(x; s) = x^s e^{-x}$ on $[0, \infty)$ for $s > -1$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussLaguerrePolynomial {
    s: Real,
}

impl Default for GaussLaguerrePolynomial {
    fn default() -> Self {
        Self { s: 0.0 }
    }
}

impl GaussLaguerrePolynomial {
    /// Creates a new `GaussLaguerrePolynomial` with parameter `s > -1`.
    pub fn new(s: Real) -> Result<Self> {
        ql_require!(s > -1.0, "s must be bigger than -1");
        Ok(Self { s })
    }

    /// Returns parameter `s`.
    pub const fn s(&self) -> Real {
        self.s
    }
}

impl GaussianOrthogonalPolynomial for GaussLaguerrePolynomial {
    fn mu_0(&self) -> Real {
        GammaFunction
            .log_value(self.s + 1.0)
            .expect("s + 1 > 0")
            .exp()
    }

    fn alpha(&self, i: Size) -> Real {
        2.0 * (i as Real) + 1.0 + self.s
    }

    fn beta(&self, i: Size) -> Real {
        let fi = i as Real;
        fi * (fi + self.s)
    }

    fn w(&self, x: Real) -> Real {
        x.powf(self.s) * (-x).exp()
    }

    fn log_w(&self, x: Real) -> Real {
        self.s * x.ln() - x
    }
}

/// Generalized Gauss-Hermite polynomial (`QuantLib::GaussHermitePolynomial`)
/// with weight $w(x; \mu) = |x|^{2\mu} e^{-x^2}$ on $(-\infty, \infty)$ for $\mu > -0.5$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussHermitePolynomial {
    mu: Real,
}

impl Default for GaussHermitePolynomial {
    fn default() -> Self {
        Self { mu: 0.0 }
    }
}

impl GaussHermitePolynomial {
    /// Creates a new `GaussHermitePolynomial` with parameter `mu > -0.5`.
    pub fn new(mu: Real) -> Result<Self> {
        ql_require!(mu > -0.5, "mu must be bigger than -0.5");
        Ok(Self { mu })
    }

    /// Returns parameter `mu`.
    pub const fn mu(&self) -> Real {
        self.mu
    }
}

impl GaussianOrthogonalPolynomial for GaussHermitePolynomial {
    fn mu_0(&self) -> Real {
        GammaFunction
            .log_value(self.mu + 0.5)
            .expect("mu + 0.5 > 0")
            .exp()
    }

    fn alpha(&self, _i: Size) -> Real {
        0.0
    }

    fn beta(&self, i: Size) -> Real {
        if i % 2 == 0 {
            (i as Real) / 2.0
        } else {
            (i as Real) / 2.0 + self.mu
        }
    }

    fn w(&self, x: Real) -> Real {
        x.abs().powf(2.0 * self.mu) * (-x * x).exp()
    }

    fn log_w(&self, x: Real) -> Real {
        2.0 * self.mu * x.abs().ln() - x * x
    }
}

/// Gauss-Jacobi polynomial (`QuantLib::GaussJacobiPolynomial`)
/// with weight $w(x; \alpha, \beta) = (1 - x)^\alpha (1 + x)^\beta$ on $[-1, 1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussJacobiPolynomial {
    alpha: Real,
    beta: Real,
}

impl GaussJacobiPolynomial {
    /// Creates a new `GaussJacobiPolynomial` with `alpha > -1`, `beta > -1`, and `alpha + beta > -2`.
    pub fn new(alpha: Real, beta: Real) -> Result<Self> {
        ql_require!(alpha + beta > -2.0, "alpha+beta must be bigger than -2");
        ql_require!(alpha > -1.0, "alpha must be bigger than -1");
        ql_require!(beta > -1.0, "beta must be bigger than -1");
        Ok(Self { alpha, beta })
    }

    /// Returns parameter `alpha`.
    pub const fn param_alpha(&self) -> Real {
        self.alpha
    }

    /// Returns parameter `beta`.
    pub const fn param_beta(&self) -> Real {
        self.beta
    }
}

impl GaussianOrthogonalPolynomial for GaussJacobiPolynomial {
    fn mu_0(&self) -> Real {
        let g = GammaFunction;
        2.0_f64.powf(self.alpha + self.beta + 1.0)
            * (g.log_value(self.alpha + 1.0).expect("alpha + 1 > 0")
                + g.log_value(self.beta + 1.0).expect("beta + 1 > 0")
                - g.log_value(self.alpha + self.beta + 2.0)
                    .expect("alpha + beta + 2 > 0"))
            .exp()
    }

    fn alpha(&self, i: Size) -> Real {
        let fi = i as Real;
        let mut num = self.beta * self.beta - self.alpha * self.alpha;
        let mut denom =
            (2.0 * fi + self.alpha + self.beta) * (2.0 * fi + self.alpha + self.beta + 2.0);

        if close_enough(denom, 0.0) {
            assert!(
                close_enough(num, 0.0),
                "can't compute a_k for jacobi integration"
            );
            num = 2.0 * self.beta;
            denom = 2.0 * (2.0 * fi + self.alpha + self.beta + 1.0);
            assert!(
                !close_enough(denom, 0.0),
                "can't compute a_k for jacobi integration"
            );
        }

        num / denom
    }

    fn beta(&self, i: Size) -> Real {
        let fi = i as Real;
        let mut num =
            4.0 * fi * (fi + self.alpha) * (fi + self.beta) * (fi + self.alpha + self.beta);
        let s = 2.0 * fi + self.alpha + self.beta;
        let mut denom = s * s * (s * s - 1.0);

        if close_enough(denom, 0.0) {
            assert!(
                close_enough(num, 0.0),
                "can't compute b_k for jacobi integration"
            );
            num = 4.0 * fi * (fi + self.beta) * (2.0 * fi + 2.0 * self.alpha + self.beta);
            denom = 2.0 * s;
            denom *= denom - 1.0;
            assert!(
                !close_enough(denom, 0.0),
                "can't compute b_k for jacobi integration"
            );
        }

        num / denom
    }

    fn w(&self, x: Real) -> Real {
        (1.0 - x).powf(self.alpha) * (1.0 + x).powf(self.beta)
    }
}

/// Gauss-Legendre polynomial (`QuantLib::GaussLegendrePolynomial`),
/// corresponding to Jacobi $(\alpha=0, \beta=0)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussLegendrePolynomial {
    inner: GaussJacobiPolynomial,
}

impl Default for GaussLegendrePolynomial {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussLegendrePolynomial {
    /// Creates a new `GaussLegendrePolynomial`.
    pub fn new() -> Self {
        Self {
            inner: GaussJacobiPolynomial::new(0.0, 0.0).expect("valid Legendre parameters"),
        }
    }
}

impl GaussianOrthogonalPolynomial for GaussLegendrePolynomial {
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
}

/// Gauss-Chebyshev polynomial of the first kind (`QuantLib::GaussChebyshevPolynomial`),
/// corresponding to Jacobi $(\alpha=-0.5, \beta=-0.5)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussChebyshevPolynomial {
    inner: GaussJacobiPolynomial,
}

impl Default for GaussChebyshevPolynomial {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussChebyshevPolynomial {
    /// Creates a new `GaussChebyshevPolynomial`.
    pub fn new() -> Self {
        Self {
            inner: GaussJacobiPolynomial::new(-0.5, -0.5).expect("valid Chebyshev parameters"),
        }
    }
}

impl GaussianOrthogonalPolynomial for GaussChebyshevPolynomial {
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
}

/// Gauss-Chebyshev polynomial of the second kind (`QuantLib::GaussChebyshev2ndPolynomial`),
/// corresponding to Jacobi $(\alpha=0.5, \beta=0.5)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussChebyshev2ndPolynomial {
    inner: GaussJacobiPolynomial,
}

impl Default for GaussChebyshev2ndPolynomial {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussChebyshev2ndPolynomial {
    /// Creates a new `GaussChebyshev2ndPolynomial`.
    pub fn new() -> Self {
        Self {
            inner: GaussJacobiPolynomial::new(0.5, 0.5).expect("valid Chebyshev 2nd parameters"),
        }
    }
}

impl GaussianOrthogonalPolynomial for GaussChebyshev2ndPolynomial {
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
}

/// Gauss-Gegenbauer polynomial (`QuantLib::GaussGegenbauerPolynomial`),
/// corresponding to Jacobi $(\alpha=\lambda-0.5, \beta=\lambda-0.5)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussGegenbauerPolynomial {
    inner: GaussJacobiPolynomial,
}

impl GaussGegenbauerPolynomial {
    /// Creates a new `GaussGegenbauerPolynomial` with parameter `lambda > -0.5`.
    pub fn new(lambda: Real) -> Result<Self> {
        Ok(Self {
            inner: GaussJacobiPolynomial::new(lambda - 0.5, lambda - 0.5)?,
        })
    }
}

impl GaussianOrthogonalPolynomial for GaussGegenbauerPolynomial {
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
}

/// Gauss-hyperbolic polynomial (`QuantLib::GaussHyperbolicPolynomial`)
/// with weight $w(x) = 1/\cosh(x)$ on $(-\infty, \infty)$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GaussHyperbolicPolynomial;

impl GaussHyperbolicPolynomial {
    /// Creates a new `GaussHyperbolicPolynomial`.
    pub const fn new() -> Self {
        Self
    }
}

impl GaussianOrthogonalPolynomial for GaussHyperbolicPolynomial {
    fn mu_0(&self) -> Real {
        M_PI
    }

    fn alpha(&self, _i: Size) -> Real {
        0.0
    }

    fn beta(&self, i: Size) -> Real {
        if i != 0 {
            let fi = i as Real;
            M_PI_2 * M_PI_2 * fi * fi
        } else {
            M_PI
        }
    }

    fn w(&self, x: Real) -> Real {
        1.0 / x.cosh()
    }

    fn log_w(&self, x: Real) -> Real {
        let ax = x.abs();
        -(ax - M_LN2 + (-2.0 * ax).exp().ln_1p())
    }
}
