//! Gaussian non-central chi-squared orthogonal polynomial matching
//! `ql/experimental/math/gaussiannoncentralchisquaredpolynomial.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use crate::functions::modified_bessel::modified_bessel_function_i_exponentially_weighted;
use crate::integrals::gaussian_orthogonal_polynomial::GaussianOrthogonalPolynomial;
use crate::integrals::moment_based::{MomentBasedGaussianPolynomial, MomentProvider};
use rustingale_core::constants::M_LN2;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};

const MAX_SUPPORTED_MOMENTS: Size = 28;

/// Computes `(ln_w_star, rel_sum)` for the Poisson-weighted Gamma density series
/// of `chi^2(nu, lambda)` at `x > 0` centered at its modal index `k*`, avoiding
/// overflow/underflow and Hankel asymptotic divergence at intermediate `z = sqrt(lambda * x)`.
fn non_central_chi_squared_central_series(nu: Real, lambda: Real, x: Real) -> (Real, Real) {
    let half_nu = 0.5 * nu;
    let y = 0.25 * lambda * x;
    let b = half_nu - 1.0;

    let k_star = if y <= half_nu {
        0_usize
    } else {
        let disc = (b * b + 4.0 * y).sqrt();
        let kf = if b >= 0.0 {
            (2.0 * y) / (b + disc)
        } else {
            f64::midpoint(-b, disc)
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "kf is finite and non-negative"
        )]
        let k = kf.floor() as usize;
        k.max(1)
    };

    let kf = k_star as Real;
    let gamma_fn = GammaFunction;
    let ln_gamma_k = gamma_fn
        .log_value(kf + 1.0)
        .expect("k_star + 1 >= 1 => positive");
    let ln_gamma_nu_k = gamma_fn
        .log_value(half_nu + kf)
        .expect("nu > 0 => half_nu + k_star > 0");
    let k_ln_y = if k_star > 0 { kf * y.ln() } else { 0.0 };

    let ln_w_star =
        -0.5 * (x + lambda) + k_ln_y + b * (x.ln() - M_LN2) - M_LN2 - ln_gamma_k - ln_gamma_nu_k;

    let mut sum = 1.0;

    // Sum upward from k_star + 1.
    let mut term = 1.0;
    for step in 1..10_000_usize {
        let k = (k_star + step) as Real;
        term *= y / (k * (b + k));
        sum += term;
        if term <= sum * QL_EPSILON {
            break;
        }
    }

    // Sum downward from k_star - 1 down to 0.
    term = 1.0;
    for k in (1..=k_star).rev() {
        let kf_down = k as Real;
        term *= (kf_down * (b + kf_down)) / y;
        sum += term;
        if term <= sum * QL_EPSILON {
            break;
        }
    }

    (ln_w_star, sum)
}

/// Evaluates the probability density function of the non-central chi-squared
/// distribution with `nu` degrees of freedom and non-centrality parameter `lambda` at `x`.
pub fn non_central_chi_squared_pdf(nu: Real, lambda: Real, x: Real) -> Real {
    if x < 0.0 || nu <= 0.0 || lambda < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        if (nu - 2.0).abs() < 1e-15 {
            return 0.5 * (-0.5 * lambda).exp();
        }
        if nu > 2.0 {
            return 0.0;
        }
        return Real::INFINITY;
    }
    if lambda == 0.0 {
        let half_nu = 0.5 * nu;
        let ln_gamma = GammaFunction
            .log_value(half_nu)
            .expect("nu > 0 => half_nu > 0");
        return ((half_nu - 1.0) * x.ln() - 0.5 * x - half_nu * M_LN2 - ln_gamma).exp();
    }

    let z = (lambda * x).sqrt();
    // Use asymptotic Bessel only where 4*(half_nu - 1)^2 << 8*z so the 30-term Hankel
    // series is well within its convergent regime; otherwise use the central Poisson-Gamma series.
    let order = 0.5 * nu - 1.0;
    if z >= 13.0 && z > 10.0 * (order * order + 1.0) {
        let sqrt_x = x.sqrt();
        let sqrt_l = lambda.sqrt();
        let bessel_ew = modified_bessel_function_i_exponentially_weighted(order, z).unwrap_or(0.0);
        let diff = sqrt_x - sqrt_l;
        return 0.5 * (-0.5 * diff * diff).exp() * (x / lambda).powf(0.25 * nu - 0.5) * bessel_ew;
    }

    let (ln_w_star, sum) = non_central_chi_squared_central_series(nu, lambda, x);
    ln_w_star.exp() * sum
}

fn non_central_chi_squared_log_pdf(nu: Real, lambda: Real, x: Real) -> Real {
    if x <= 0.0 {
        return Real::NEG_INFINITY;
    }
    if lambda == 0.0 {
        let half_nu = 0.5 * nu;
        let ln_gamma = GammaFunction
            .log_value(half_nu)
            .expect("nu > 0 => half_nu > 0");
        return (half_nu - 1.0) * x.ln() - 0.5 * x - half_nu * M_LN2 - ln_gamma;
    }

    let z = (lambda * x).sqrt();
    let order = 0.5 * nu - 1.0;
    if z >= 13.0 && z > 10.0 * (order * order + 1.0) {
        let sqrt_x = x.sqrt();
        let sqrt_l = lambda.sqrt();
        let bessel_ew = modified_bessel_function_i_exponentially_weighted(order, z).unwrap_or(0.0);
        let diff = sqrt_x - sqrt_l;
        return -M_LN2 - 0.5 * diff * diff + (0.25 * nu - 0.5) * (x / lambda).ln() + bessel_ew.ln();
    }

    let (ln_w_star, sum) = non_central_chi_squared_central_series(nu, lambda, x);
    ln_w_star + sum.ln()
}

/// The `n`-th moment of the variable with mean `mean` and the higher
/// cumulants of the non-central chi-squared one, both in units of `scale`.
///
/// Uses the cumulant-moment recurrence
/// $\kappa_r = 2^{r-1} (r-1)! (\nu + r\lambda)$,
/// $\mu_n = \sum_{k=0}^{n-1} \binom{n-1}{k} \kappa_{n-k} \mu_k$.
fn chi_squared_moment(nu: Real, lambda: Real, mean: Real, scale: Real, n: Size) -> Real {
    let mut mu = vec![0.0; n + 1];
    mu[0] = 1.0;

    let mut kappa = vec![0.0; n + 1];
    let mut factor = 1.0 / scale; // 2^(r-1) * (r-1)! / scale^r
    for (r, slot) in kappa.iter_mut().enumerate().skip(1) {
        if r > 1 {
            factor *= 2.0 * ((r - 1) as Real) / scale;
        }
        *slot = factor * (nu + (r as Real) * lambda);
    }
    if n > 0 {
        kappa[1] = mean / scale;
    }

    // Pascal row for binomial coefficients C(m-1, k)
    let mut binom = vec![0.0; n + 1];
    binom[0] = 1.0;

    for m in 1..=n {
        // Currently `binom[k] == C(m - 1, k)` for `k in 0..m`.
        mu[m] = (0..m).map(|k| binom[k] * kappa[m - k] * mu[k]).sum();

        // Advance Pascal row to `C(m, k)` for the next iteration.
        for k in (1..=m).rev() {
            binom[k] += binom[k - 1];
        }
    }

    mu[n]
}

/// The non-central chi-squared variable less its mean, in units of its
/// standard deviation.
#[derive(Debug, Clone, Copy)]
struct StandardizedChiSquared {
    nu: Real,
    lambda: Real,
    mean: Real,
    deviation: Real,
}

impl MomentProvider for StandardizedChiSquared {
    fn moment(&self, i: Size) -> Real {
        assert!(
            i < MAX_SUPPORTED_MOMENTS,
            "only moments up to {MAX_SUPPORTED_MOMENTS} are supported."
        );
        chi_squared_moment(self.nu, self.lambda, 0.0, self.deviation, i)
    }

    fn w(&self, x: Real) -> Real {
        let x = self.mean + self.deviation * x;
        self.deviation * non_central_chi_squared_pdf(self.nu, self.lambda, x)
    }

    fn log_w(&self, x: Real) -> Real {
        let x = self.mean + self.deviation * x;
        self.deviation.ln() + non_central_chi_squared_log_pdf(self.nu, self.lambda, x)
    }
}

/// Moment-based orthogonal polynomial for the non-central chi-squared distribution
/// (`QuantLib::GaussNonCentralChiSquaredPolynomial`).
///
/// Deviation: the recurrence is derived from the moments of the
/// standardized variable and then shifted and scaled back. C++ uses the raw
/// moments, which cancel in double precision when `lambda` is large: at
/// `nu = 9`, `lambda = 176` its 8-point nodes are off by up to 0.01.
#[derive(Debug, Clone)]
pub struct GaussNonCentralChiSquaredPolynomial {
    nu: Real,
    lambda: Real,
    standardized: MomentBasedGaussianPolynomial<StandardizedChiSquared>,
    mean: Real,
    deviation: Real,
}

impl GaussNonCentralChiSquaredPolynomial {
    /// Creates a new `GaussNonCentralChiSquaredPolynomial` with degrees of freedom `nu`
    /// and non-centrality `lambda`.
    pub fn new(nu: Real, lambda: Real) -> Self {
        let mean = nu + lambda;
        let deviation = (2.0 * (nu + 2.0 * lambda)).sqrt();
        Self {
            nu,
            lambda,
            standardized: MomentBasedGaussianPolynomial::new(StandardizedChiSquared {
                nu,
                lambda,
                mean,
                deviation,
            }),
            mean,
            deviation,
        }
    }

    /// Evaluates the $i$-th raw moment ($i < 28$).
    pub fn moment(&self, i: Size) -> Result<Real> {
        ql_require!(
            i < MAX_SUPPORTED_MOMENTS,
            "only moments up to {MAX_SUPPORTED_MOMENTS} are supported."
        );
        Ok(chi_squared_moment(self.nu, self.lambda, self.mean, 1.0, i))
    }
}

impl GaussianOrthogonalPolynomial for GaussNonCentralChiSquaredPolynomial {
    fn mu_0(&self) -> Real {
        self.standardized.mu_0()
    }
    fn alpha(&self, i: Size) -> Real {
        self.mean + self.deviation * self.standardized.alpha(i)
    }
    fn beta(&self, i: Size) -> Real {
        // beta(0) is the total mass, not a squared length
        let scale = if i == 0 { 1.0 } else { self.deviation };
        scale * scale * self.standardized.beta(i)
    }
    fn w(&self, x: Real) -> Real {
        non_central_chi_squared_pdf(self.nu, self.lambda, x)
    }
    fn log_w(&self, x: Real) -> Real {
        non_central_chi_squared_log_pdf(self.nu, self.lambda, x)
    }
}
