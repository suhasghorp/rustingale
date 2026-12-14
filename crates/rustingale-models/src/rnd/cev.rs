//! Risk-neutral density calculator for the Constant Elasticity of Variance (CEV) process
//! (`QuantLib::CEVRNDCalculator`).

use crate::rnd::{InvCdfHelper, RiskNeutralDensityCalculator};
use rustingale_core::{QL_EPSILON, Real, Result, Time, close, ql_require};
use rustingale_math::distributions::{
    InverseCumulativeNormal, InverseNonCentralCumulativeChiSquareDistribution,
    NonCentralCumulativeChiSquareDistribution,
};
use rustingale_math::functions::incomplete_gamma::incomplete_gamma_function_default;
use rustingale_math::integrals::gaussian_noncentral_chisquared::non_central_chi_squared_pdf;
use rustingale_math::solvers1d::Brent;

/// Risk-neutral density calculator in forward space $f_t$ for the CEV process
/// $df_t = \alpha f_t^\beta\,dW_t$ with absorbing boundary at $f = 0$
/// (`QuantLib::CEVRNDCalculator`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CevRndCalculator {
    f0: Real,
    alpha: Real,
    beta: Real,
    delta: Real,
    x0: Real,
}

impl CevRndCalculator {
    /// Creates a `CevRndCalculator`. Requires `beta != 1.0`.
    pub fn new(f0: Real, alpha: Real, beta: Real) -> Result<Self> {
        ql_require!(!close(beta, 1.0), "beta can not be one");
        ql_require!(alpha > 0.0, "alpha must be positive");
        let delta = (1.0 - 2.0 * beta) / (1.0 - beta);
        let x0 = Self::transform_x(f0, alpha, beta);
        Ok(Self {
            f0,
            alpha,
            beta,
            delta,
            x0,
        })
    }

    fn transform_x(f: Real, alpha: Real, beta: Real) -> Real {
        let ab = alpha * (1.0 - beta);
        f.powf(2.0 * (1.0 - beta)) / (ab * ab)
    }

    fn inv_x(&self, x: Real) -> Real {
        let ab = self.alpha * (1.0 - self.beta);
        (x * ab * ab).powf(1.0 / (2.0 * (1.0 - self.beta)))
    }

    /// Probability mass absorbed at $f = 0$ by time $t$.
    pub fn mass_at_zero(&self, t: Time) -> Result<Real> {
        if self.delta < 2.0 {
            let p =
                incomplete_gamma_function_default(-0.5 * self.delta + 1.0, self.x0 / (2.0 * t))?;
            Ok(1.0 - p)
        } else {
            Ok(0.0)
        }
    }

    fn sankaran_approx(&self, mut c: Real, t: Time, x: Real) -> Real {
        let a = self.x0 / t;
        let b = 2.0 - self.delta;
        c = c.max(-0.45 * b);

        let b_plus_c = b + c;
        let b_plus_2c = b + 2.0 * c;
        let b_plus_3c = b + 3.0 * c;
        let h = 1.0 - 2.0 * b_plus_c * b_plus_3c / (3.0 * b_plus_2c * b_plus_2c);
        let p = b_plus_2c / (b_plus_c * b_plus_c);
        let m = (h - 1.0) * (1.0 - 3.0 * h);

        let u = ((a / b_plus_c).powf(h) - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)))
            / (h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p));
        u - x
    }
}

impl RiskNeutralDensityCalculator for CevRndCalculator {
    fn pdf(&self, f: Real, t: Time) -> Result<Real> {
        let y = Self::transform_x(f, self.alpha, self.beta);
        if self.delta < 2.0 {
            Ok(
                non_central_chi_squared_pdf(4.0 - self.delta, y / t, self.x0 / t) / t
                    * 2.0
                    * (1.0 - self.beta)
                    * y
                    / f,
            )
        } else {
            Ok(
                non_central_chi_squared_pdf(self.delta, self.x0 / t, y / t) / t
                    * 2.0
                    * (self.beta - 1.0)
                    * y
                    / f,
            )
        }
    }

    fn cdf(&self, f: Real, t: Time) -> Result<Real> {
        let y = Self::transform_x(f, self.alpha, self.beta);
        if self.delta < 2.0 {
            let dist = NonCentralCumulativeChiSquareDistribution::new(2.0 - self.delta, y / t)?;
            Ok(1.0 - dist.try_value(self.x0 / t)?)
        } else {
            let dist = NonCentralCumulativeChiSquareDistribution::new(self.delta, self.x0 / t)?;
            Ok(1.0 - dist.try_value(y / t)?)
        }
    }

    fn invcdf(&self, q: Real, t: Time) -> Result<Real> {
        if self.delta < 2.0 {
            if self.f0 < QL_EPSILON || q < self.mass_at_zero(t)? {
                return Ok(0.0);
            }
            let x = InverseCumulativeNormal::standard().value(1.0 - q);
            let y0 = Self::transform_x(self.f0, self.alpha, self.beta) / t;
            let mut brent = Brent::new();
            brent.set_max_evaluations(20);
            if let Ok(sol) =
                brent.solve_with_step(|c| self.sankaran_approx(c, t, x), 1.0e-8, y0, 0.02 * y0)
            {
                let guess = self.inv_x(sol * t);
                if guess.is_finite()
                    && guess > 0.0
                    && let Ok(res) =
                        InvCdfHelper::with_default_step(self, guess, 1.0e-8, 100).inverse_cdf(q, t)
                {
                    return Ok(res);
                }
            }
            InvCdfHelper::with_default_step(self, self.f0, 1.0e-8, 100).inverse_cdf(q, t)
        } else {
            let inv = InverseNonCentralCumulativeChiSquareDistribution::new(
                self.delta,
                self.x0 / t,
                100,
                1.0e-12,
            )?;
            let x = t * inv.try_value(1.0 - q)?;
            Ok(self.inv_x(x))
        }
    }
}
