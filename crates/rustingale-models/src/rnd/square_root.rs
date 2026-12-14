//! Risk-neutral terminal density calculator for the CIR / Feller square-root process
//! (`QuantLib::SquareRootProcessRNDCalculator`).

use crate::rnd::RiskNeutralDensityCalculator;
use rustingale_core::{Real, Result, Time, ql_require};
use rustingale_math::distributions::{
    InverseNonCentralCumulativeChiSquareDistribution, NonCentralCumulativeChiSquareDistribution,
};
use rustingale_math::functions::gamma::GammaFunction;
use rustingale_math::functions::incomplete_gamma::{
    incomplete_gamma_function, incomplete_gamma_function_default,
};
use rustingale_math::integrals::gaussian_noncentral_chisquared::non_central_chi_squared_pdf;
use rustingale_math::solvers1d::Brent;

/// Risk-neutral density calculator for the Cox–Ingersoll–Ross / Feller square-root process
/// $dv_t = \kappa(\theta - v_t)\,dt + \sigma \sqrt{v_t}\,dW_t$
/// (`QuantLib::SquareRootProcessRNDCalculator`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SquareRootProcessRndCalculator {
    v0: Real,
    kappa: Real,
    theta: Real,
    d: Real,
    df: Real,
}

impl SquareRootProcessRndCalculator {
    /// Creates a `SquareRootProcessRndCalculator`.
    pub fn new(v0: Real, kappa: Real, theta: Real, sigma: Real) -> Result<Self> {
        ql_require!(sigma > 0.0, "sigma must be positive");
        ql_require!(theta > 0.0, "theta must be positive");
        let d = 4.0 * kappa / (sigma * sigma);
        let df = d * theta;
        Ok(Self {
            v0,
            kappa,
            theta,
            d,
            df,
        })
    }

    fn time_params(&self, t: Time) -> (Real, Real) {
        let e = (-self.kappa * t).exp();
        let k = self.d / (1.0 - e);
        let ncp = k * self.v0 * e;
        (k, ncp)
    }

    /// Stationary Gamma limit density $t \to \infty$ (`stationary_pdf`).
    pub fn stationary_pdf(&self, v: Real) -> Result<Real> {
        let alpha = 0.5 * self.df;
        let beta = alpha / self.theta;
        let lgamma = GammaFunction.log_value(alpha)?;
        Ok(beta.powf(alpha) * v.powf(alpha - 1.0) * (-beta * v - lgamma).exp())
    }

    /// Stationary Gamma limit CDF $t \to \infty$ (`stationary_cdf`).
    pub fn stationary_cdf(&self, v: Real) -> Result<Real> {
        let alpha = 0.5 * self.df;
        let beta = alpha / self.theta;
        incomplete_gamma_function_default(alpha, beta * v)
    }

    /// Stationary Gamma limit quantile $t \to \infty$ (`stationary_invcdf`).
    pub fn stationary_invcdf(&self, q: Real) -> Result<Real> {
        ql_require!(q > 0.0 && q < 1.0, "quantile p={q} must be in (0, 1)");
        let alpha = 0.5 * self.df;
        let beta = alpha / self.theta;
        let mut solver = Brent::new();
        solver.set_max_evaluations(100);
        let lower = 0.0;
        let mut upper = alpha.max(1.0);
        while incomplete_gamma_function(alpha, upper, 1.0e-15, 1_000)? < q {
            upper *= 2.0;
        }
        let y = solver.solve_with_bracket(
            |x| incomplete_gamma_function(alpha, x, 1.0e-15, 1_000).unwrap_or(Real::NAN) - q,
            1.0e-14,
            0.5 * upper,
            lower,
            upper,
        )?;
        Ok(y / beta)
    }
}

impl RiskNeutralDensityCalculator for SquareRootProcessRndCalculator {
    fn pdf(&self, v: Real, t: Time) -> Result<Real> {
        let (k, ncp) = self.time_params(t);
        let val = non_central_chi_squared_pdf(self.df, ncp, v * k) * k;
        Ok(if val.is_finite() { val } else { 0.0 })
    }

    fn cdf(&self, v: Real, t: Time) -> Result<Real> {
        let (k, ncp) = self.time_params(t);
        let dist = NonCentralCumulativeChiSquareDistribution::new(self.df, ncp)?;
        dist.try_value(v * k)
    }

    fn invcdf(&self, q: Real, t: Time) -> Result<Real> {
        let (k, ncp) = self.time_params(t);
        let inv =
            InverseNonCentralCumulativeChiSquareDistribution::new(self.df, ncp, 100, 1.0e-14)?;
        Ok(inv.try_value(q)? / k)
    }
}
