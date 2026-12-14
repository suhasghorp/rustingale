//! Bivariate cumulative Student t-distribution matching
//! `ql/math/distributions/bivariatestudenttdistribution.{hpp,cpp}`.

use rustingale_core::constants::{M_PI, M_TWOPI};
use rustingale_core::{Natural, Real, Result, ql_require};

const EPSILON: Real = 1.0e-8;

#[inline]
fn sign(val: Real) -> Real {
    if val == 0.0 {
        0.0
    } else if val < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// Unlike standard `atan2` in `[-pi, pi]`, returns a value in `[0, 2*pi]`.
#[inline]
fn arctan(x: Real, y: Real) -> Real {
    let res = x.atan2(y);
    if res >= 0.0 { res } else { res + M_TWOPI }
}

/// Function `x(m, h, k)` defined on top of page 155 of Dunnett & Sobel (1954).
#[inline]
fn f_x(m: Real, h: Real, k: Real, rho: Real) -> Real {
    let un_cor = 1.0 - rho * rho;
    let sub = (h - rho * k).powi(2);
    let denom = sub + un_cor * (m + k * k);
    if denom < EPSILON {
        0.0 // limit case for rho = +/-1.0
    } else {
        sub / denom
    }
}

fn p_n(h: Real, k: Real, n: Natural, rho: Real) -> Real {
    let nf = Real::from(n);
    let un_cor = 1.0 - rho * rho;

    let div = 4.0 * (nf * M_PI).sqrt();
    let x_hk = f_x(nf, h, k, rho);
    let x_kh = f_x(nf, k, h, rho);
    let div_h = 1.0 + h * h / nf;
    let div_k = 1.0 + k * k / nf;
    let sgn_hk = sign(h - rho * k);
    let sgn_kh = sign(k - rho * h);

    if n % 2 == 0 {
        // n is even, equation (10)
        let mut res = arctan(un_cor.max(0.0).sqrt(), -rho) / M_TWOPI;

        // second line of (10)
        let mut dg_m = 2.0 * (1.0 - x_hk);
        let mut gj_m = sgn_hk * 2.0 / M_PI;
        let mut f_j = (M_PI / div_k).sqrt();
        let mut g_j = 1.0 + gj_m * arctan(x_hk.sqrt(), (1.0 - x_hk).max(0.0).sqrt());
        let mut sum = f_j * g_j;
        if n >= 4 {
            f_j *= 0.5 / div_k;
            let mut dgj = gj_m * (x_hk * (1.0 - x_hk)).max(0.0).sqrt();
            g_j += dgj;
            sum += f_j * g_j;
            for j in 3..=(n / 2) {
                let jf = Real::from(j);
                f_j *= (jf - 1.5) / (jf - 1.0) / div_k;
                dgj *= (jf - 2.0) / (2.0 * jf - 3.0) * dg_m;
                g_j += dgj;
                sum += f_j * g_j;
            }
        }
        res += k / div * sum;

        // third line of (10)
        dg_m = 2.0 * (1.0 - x_kh);
        gj_m = sgn_kh * 2.0 / M_PI;
        f_j = (M_PI / div_h).sqrt();
        g_j = 1.0 + gj_m * arctan(x_kh.sqrt(), (1.0 - x_kh).max(0.0).sqrt());
        sum = f_j * g_j;
        if n >= 4 {
            f_j *= 0.5 / div_h;
            let mut dgj = gj_m * (x_kh * (1.0 - x_kh)).max(0.0).sqrt();
            g_j += dgj;
            sum += f_j * g_j;
            for j in 3..=(n / 2) {
                let jf = Real::from(j);
                f_j *= (jf - 1.5) / (jf - 1.0) / div_h;
                dgj *= (jf - 2.0) / (2.0 * jf - 3.0) * dg_m;
                g_j += dgj;
                sum += f_j * g_j;
            }
        }
        res += h / div * sum;
        res
    } else {
        // n is odd, equation (11)
        let hk = h * k;
        let hkcn = hk + rho * nf;
        let sqrt_expr = (h * h - 2.0 * rho * hk + k * k + nf * un_cor).sqrt();
        let mut res = arctan(
            nf.sqrt() * (-(h + k) * hkcn - (hk - nf) * sqrt_expr),
            (hk - nf) * hkcn - nf * (h + k) * sqrt_expr,
        ) / M_TWOPI;

        if n > 1 {
            // second line of (11)
            let mut mult = (1.0 - x_hk) / 2.0;
            let mut f_j = 2.0 / M_PI.sqrt() / div_k;
            let mut dgj = sgn_hk * x_hk.sqrt();
            let mut g_j = 1.0 + dgj;
            let mut sum = f_j * g_j;
            for j in 2..=((n - 1) / 2) {
                let jf = Real::from(j);
                f_j *= (jf - 1.0) / (jf - 0.5) / div_k;
                dgj *= (2.0 * jf - 3.0) / (jf - 1.0) * mult;
                g_j += dgj;
                sum += f_j * g_j;
            }
            res += k / div * sum;

            // third line of (11)
            mult = (1.0 - x_kh) / 2.0;
            f_j = 2.0 / M_PI.sqrt() / div_h;
            dgj = sgn_kh * x_kh.sqrt();
            g_j = 1.0 + dgj;
            sum = f_j * g_j;
            for j in 2..=((n - 1) / 2) {
                let jf = Real::from(j);
                f_j *= (jf - 1.0) / (jf - 0.5) / div_h;
                dgj *= (2.0 * jf - 3.0) / (jf - 1.0) * mult;
                g_j += dgj;
                sum += f_j * g_j;
            }
            res += h / div * sum;
        }
        res
    }
}

/// Bivariate cumulative Student t-distribution
/// (`QuantLib::BivariateCumulativeStudentDistribution`).
///
/// Implemented following Dunnett, C.W. and Sobel, M. (1954),
/// *A bivariate generalization of Student t-distribution with tables for certain
/// special cases*, Biometrika 41, 153–169.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BivariateCumulativeStudentDistribution {
    n: Natural,
    rho: Real,
}

impl BivariateCumulativeStudentDistribution {
    /// Creates a bivariate cumulative Student t-distribution with `n > 0` degrees of freedom
    /// and correlation `rho` in `[-1, 1]`.
    pub fn new(n: Natural, rho: Real) -> Result<Self> {
        ql_require!(n > 0, "degrees of freedom must be positive");
        ql_require!(
            (-1.0..=1.0).contains(&rho),
            "rho must be in [-1, 1] ({rho} not allowed)"
        );
        Ok(Self { n, rho })
    }

    /// Degrees of freedom $n$.
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> Natural {
        self.n
    }

    /// Correlation parameter $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Evaluates the bivariate cumulative Student t-distribution at `(x, y)`.
    #[must_use]
    pub fn value(&self, x: Real, y: Real) -> Real {
        p_n(x, y, self.n, self.rho)
    }
}
