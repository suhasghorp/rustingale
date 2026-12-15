//! Heston, Bates, GJR-GARCH, Heston SLV, and Hybrid Heston-Hull-White stochastic processes.
//!
//! Mirrors `ql/processes/hestonprocess.{hpp,cpp}`,
//! `ql/processes/batesprocess.{hpp,cpp}`,
//! `ql/processes/gjrgarchprocess.{hpp,cpp}`,
//! `ql/processes/hestonslvprocess.{hpp,cpp}`, and
//! `ql/processes/hybridhestonhullwhiteprocess.{hpp,cpp}`.

use crate::processes::short_rate::{ForwardMeasureProcess1D, HullWhiteForwardProcess};
use num_complex::Complex64;
use rustingale_core::constants::{M_2_PI, M_PI};
use rustingale_core::{
    Compounding, DiscountFactor, QL_EPSILON, QlError, Quote, Real, Result, Size, Time, ql_require,
};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal,
    InverseNonCentralCumulativeChiSquareDistribution,
};
use rustingale_math::functions::modified_bessel_function_i;
use rustingale_math::integrals::{
    GaussLaguerreIntegration, GaussLobattoIntegral, Integrator, SegmentIntegral,
    non_central_chi_squared_pdf, si,
};
use rustingale_math::randomnumbers::InverseCumulativePoisson;
use rustingale_math::solvers1d::Brent;
use rustingale_math::{Array, Matrix};
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Frequency};
use std::sync::{Arc, OnceLock};

fn cached_gauss_laguerre_128() -> Result<Arc<GaussLaguerreIntegration>> {
    static CACHE: OnceLock<Arc<GaussLaguerreIntegration>> = OnceLock::new();
    if let Some(gl) = CACHE.get() {
        return Ok(Arc::clone(gl));
    }
    let gl = Arc::new(GaussLaguerreIntegration::with_order(128)?);
    let _ = CACHE.set(Arc::clone(&gl));
    Ok(gl)
}

// ---------------------------------------------------------------------------
// HestonDiscretization & HestonProcess
// ---------------------------------------------------------------------------

/// Discretization scheme for [`HestonProcess`] (`HestonProcess::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HestonDiscretization {
    /// Partial truncation Euler scheme.
    PartialTruncation,
    /// Full truncation Euler scheme.
    FullTruncation,
    /// Reflection Euler scheme.
    Reflection,
    /// Exact non-central chi-square variance with Alan Lewis decorrelation.
    NonCentralChiSquareVariance,
    /// Andersen's Quadratic-Exponential scheme without martingale correction.
    QuadraticExponential,
    /// Andersen's Quadratic-Exponential scheme with martingale correction (default).
    #[default]
    QuadraticExponentialMartingale,
    /// Broadie-Kaya exact simulation using Gauss-Lobatto quadrature.
    BroadieKayaExactSchemeLobatto,
    /// Broadie-Kaya exact simulation using Gauss-Laguerre quadrature.
    BroadieKayaExactSchemeLaguerre,
    /// Broadie-Kaya exact simulation using trapezoidal rule and sine integrals.
    BroadieKayaExactSchemeTrapezoidal,
}

/// Square-root stochastic-volatility Heston process (`QuantLib::HestonProcess`).
///
/// Governed by
/// $$dS(t, S) = \mu S\,dt + \sqrt{v} S\,dW_1, \quad dv(t, v) = \kappa(\theta - v)\,dt + \sigma\sqrt{v}\,dW_2, \quad dW_1\,dW_2 = \rho\,dt.$$
#[derive(Clone)]
pub struct HestonProcess {
    risk_free_rate: Arc<dyn YieldTermStructure>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    s0: Arc<dyn Quote>,
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    discretization: HestonDiscretization,
}

impl std::fmt::Debug for HestonProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonProcess")
            .field("s0", &self.s0.value().ok())
            .field("v0", &self.v0)
            .field("kappa", &self.kappa)
            .field("theta", &self.theta)
            .field("sigma", &self.sigma)
            .field("rho", &self.rho)
            .field("discretization", &self.discretization)
            .finish_non_exhaustive()
    }
}

impl HestonProcess {
    /// Creates a `HestonProcess` with default [`HestonDiscretization::QuadraticExponentialMartingale`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        kappa: Real,
        theta: Real,
        sigma: Real,
        rho: Real,
    ) -> Self {
        Self::with_discretization(
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            HestonDiscretization::QuadraticExponentialMartingale,
        )
    }

    /// Creates a `HestonProcess` with an explicit [`HestonDiscretization`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_discretization(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        kappa: Real,
        theta: Real,
        sigma: Real,
        rho: Real,
        discretization: HestonDiscretization,
    ) -> Self {
        Self {
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            discretization,
        }
    }

    /// Initial variance $v_0$.
    #[must_use]
    pub const fn v0(&self) -> Real {
        self.v0
    }

    /// Correlation $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Mean-reversion speed $\kappa$.
    #[must_use]
    pub const fn kappa(&self) -> Real {
        self.kappa
    }

    /// Long-run variance $\theta$.
    #[must_use]
    pub const fn theta(&self) -> Real {
        self.theta
    }

    /// Volatility of variance $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Discretization scheme.
    #[must_use]
    pub const fn discretization(&self) -> HestonDiscretization {
        self.discretization
    }

    /// Initial spot quote $S_0$.
    pub fn s0(&self) -> &Arc<dyn Quote> {
        &self.s0
    }

    /// Dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.dividend_yield
    }

    /// Risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.risk_free_rate
    }

    /// Semi-analytical Fokker-Planck joint probability density function in $(x = \ln S, v)$ at time $t$.
    pub fn pdf(&self, x: Real, v: Real, t: Time, eps: Real) -> Result<Real> {
        const MAX_UPPER_ITERS: usize = 10_000;
        ql_require!(
            eps.is_finite() && eps > 0.0,
            "eps must be positive and finite: {eps}"
        );
        ql_require!(t.is_finite() && t > 0.0, "t must be positive: {t}");
        let one_minus_rho2 = 1.0 - self.rho * self.rho;
        ql_require!(
            self.kappa != 0.0 && self.sigma > 0.0 && one_minus_rho2 > 0.0,
            "invalid Heston parameters for pdf (kappa={}, sigma={}, rho={})",
            self.kappa,
            self.sigma,
            self.rho
        );
        let k = self.sigma * self.sigma * (1.0 - (-self.kappa * t).exp()) / (4.0 * self.kappa);
        let df_q = self.dividend_yield.discount_time(t, true)?;
        let df_r = self.risk_free_rate.discount_time(t, true)?;
        let a = (df_q / df_r).ln()
            + self.rho / self.sigma * (v - self.v0 - self.kappa * self.theta * t);

        let x0 = self.s0.value()?.ln();
        let mut upper = 0.1_f64.max(-(x - x0 - a) / (0.5 - self.rho * self.kappa / self.sigma));
        let mut f = 0.0;
        let mut df = 1.0;

        for _ in 0..MAX_UPPER_ITERS {
            if !(df > 0.0 || f > 0.1 * eps) {
                break;
            }
            if !upper.is_finite() {
                return Err(QlError::NotConverged(
                    "HestonProcess::pdf upper integration limit overflowed".into(),
                ));
            }
            let f1 = x - x0 - a + upper * (0.5 - self.rho * self.kappa / self.sigma);
            let f2 = -0.5 * f1 * f1 / (upper * one_minus_rho2);

            df = 1.0 / (2.0 * M_PI * one_minus_rho2).sqrt()
                * (-0.5 / (upper * upper.sqrt()) * f2.exp()
                    + 1.0 / upper.sqrt()
                        * f2.exp()
                        * (-0.5 / one_minus_rho2)
                        * (-1.0 / (upper * upper) * f1 * f1
                            + 2.0 / upper * f1 * (0.5 - self.rho * self.kappa / self.sigma)));

            f = f2.exp() / (2.0 * M_PI * one_minus_rho2 * upper).sqrt();
            upper *= 1.5;
        }
        if df > 0.0 || f > 0.1 * eps {
            return Err(QlError::NotConverged(
                "HestonProcess::pdf upper limit search exceeded max iterations".into(),
            ));
        }

        let cf_upper = 2.0 * self.cornish_fisher_eps(self.v0, v, t, 1e-3)?;
        upper = upper.min(cf_upper).max(1.0e-6);
        let seg = SegmentIntegral::new(100)?;
        let integral = seg.integrate(
            &|xi| self.int_ph(a, x, xi, self.v0, v, t).unwrap_or(Real::NAN),
            QL_EPSILON,
            upper,
        )?;

        let df_chi = 4.0 * self.theta * self.kappa / (self.sigma * self.sigma);
        let ncp_chi = 4.0 * self.kappa * (-self.kappa * t).exp()
            / ((self.sigma * self.sigma) * (1.0 - (-self.kappa * t).exp()))
            * self.v0;

        Ok(integral * non_central_chi_squared_pdf(df_chi, ncp_chi, v / k) / k)
    }

    fn variance_distribution(&self, v: Real, dw: Real, dt: Time) -> Result<Real> {
        let df = 4.0 * self.theta * self.kappa / (self.sigma * self.sigma);
        let ncp = 4.0 * self.kappa * (-self.kappa * dt).exp()
            / (self.sigma * self.sigma * (1.0 - (-self.kappa * dt).exp()))
            * v;

        let p = CumulativeNormalDistribution::standard()
            .value(dw)
            .clamp(0.0, 1.0 - QL_EPSILON);

        let inv = InverseNonCentralCumulativeChiSquareDistribution::new(df, ncp, 100, 1.0e-8)?;
        let q = inv.try_value(p)?;
        Ok(self.sigma * self.sigma * (1.0 - (-self.kappa * dt).exp()) / (4.0 * self.kappa) * q)
    }

    fn phi(&self, a: Complex64, nu_0: Real, nu_t: Real, dt: Time) -> Result<Complex64> {
        let sigma2 = self.sigma * self.sigma;
        let ga = (Complex64::from(self.kappa * self.kappa) - a * Complex64::new(0.0, 2.0 * sigma2))
            .sqrt();
        let d = 4.0 * self.theta * self.kappa / sigma2;
        let nu = 0.5 * d - 1.0;

        let exp_ga = (-ga * dt).exp();
        let exp_half_ga = (-ga * (0.5 * dt)).exp();
        let one = Complex64::from(1.0);

        let z = ga * exp_half_ga / (one - exp_ga);
        let log_z = -ga * (0.5 * dt) + (ga / (one - exp_ga)).ln();

        let exp_k = (-self.kappa * dt).exp();
        let exp_half_k = (-0.5 * self.kappa * dt).exp();

        let alpha = (ga * 4.0) * exp_half_ga / ((one - exp_ga) * sigma2);
        let beta = Complex64::from(4.0 * self.kappa * exp_half_k / (sigma2 * (1.0 - exp_k)));

        let bessel_ratio = if nu_t > 1e-8 {
            let arg_scale = (nu_0 * nu_t).sqrt();
            modified_bessel_function_i(nu, alpha * arg_scale)?
                / modified_bessel_function_i(nu, beta * arg_scale)?
        } else {
            (alpha / beta).powf(nu)
        };

        let term1 = ga
            * ((ga - Complex64::from(self.kappa)) * (-0.5 * dt)).exp()
            * Complex64::from(1.0 - exp_k)
            / ((one - exp_ga) * self.kappa);
        let term2 = ((Complex64::from(self.kappa * (1.0 + exp_k) / (1.0 - exp_k))
            - ga * (one + exp_ga) / (one - exp_ga))
            * ((nu_0 + nu_t) / sigma2))
            .exp();
        let term3 = (log_z * nu).exp() / z.powf(nu);

        Ok(term1 * term2 * term3 * bessel_ratio)
    }

    fn ch(&self, x: Real, u: Real, nu_0: Real, nu_t: Real, dt: Time) -> Result<Real> {
        let p = self.phi(Complex64::from(u), nu_0, nu_t, dt)?;
        Ok(M_2_PI * (u * x).sin() / u * p.re)
    }

    fn ph(&self, x: Real, u: Real, nu_0: Real, nu_t: Real, dt: Time) -> Result<Real> {
        let p = self.phi(Complex64::from(u), nu_0, nu_t, dt)?;
        let val = M_2_PI * (u * x).cos() * p.re;
        Ok(if val.is_finite() { val } else { 0.0 })
    }

    fn int_ph(&self, a: Real, x: Real, y: Real, nu_0: Real, nu_t: Real, t: Time) -> Result<Real> {
        let gauss_laguerre = cached_gauss_laguerre_128()?;
        let x0 = self.s0.value()?.ln();
        let integral = gauss_laguerre.integrate(|u| self.ph(y, u, nu_0, nu_t, t).unwrap_or(0.0));
        let diff = x - x0 - a + y * (0.5 - self.rho * self.kappa / self.sigma);
        Ok(
            integral / (2.0 * M_PI * (1.0 - self.rho * self.rho) * y).sqrt()
                * (-0.5 * diff * diff / (y * (1.0 - self.rho * self.rho))).exp(),
        )
    }

    fn cornish_fisher_eps(&self, nu_0: Real, nu_t: Real, dt: Time, eps: Real) -> Result<Real> {
        let v_scale = (f64::midpoint(nu_0, nu_t) * dt).max(1.0e-6);
        let max_d =
            (0.1 * self.kappa * self.kappa / (self.sigma * self.sigma).max(1.0e-12)).max(1.0e-2);
        let d = (0.01 / v_scale).clamp(1.0e-2, max_d);
        let p2 = self.phi(Complex64::new(0.0, -2.0 * d), nu_0, nu_t, dt)?.re;
        let p1 = self.phi(Complex64::new(0.0, -d), nu_0, nu_t, dt)?.re;
        let p0 = self.phi(Complex64::new(0.0, 0.0), nu_0, nu_t, dt)?.re;
        let pm1 = self.phi(Complex64::new(0.0, d), nu_0, nu_t, dt)?.re;
        let pm2 = self.phi(Complex64::new(0.0, 2.0 * d), nu_0, nu_t, dt)?.re;

        let avg = (pm2 - 8.0 * pm1 + 8.0 * p1 - p2) / (12.0 * d);
        let m2 = (-pm2 + 16.0 * pm1 - 30.0 * p0 + 16.0 * p1 - p2) / (12.0 * d * d);
        let var = m2 - avg * avg;
        if var <= QL_EPSILON {
            return Ok(avg.max(QL_EPSILON));
        }
        let std_dev = var.sqrt();

        let m3 = (-0.5 * pm2 + pm1 - p1 + 0.5 * p2) / (d * d * d);
        let skew = (m3 - 3.0 * var * avg - avg * avg * avg) / (var * std_dev);

        let m4 = (pm2 - 4.0 * pm1 + 6.0 * p0 - 4.0 * p1 + p2) / (d * d * d * d);
        let kurt = (m4 - 4.0 * m3 * avg + 6.0 * m2 * avg * avg - 3.0 * avg * avg * avg * avg)
            / (var * var);

        let q = InverseCumulativeNormal::standard().try_value(1.0 - eps)?;
        let w = q + (q * q - 1.0) / 6.0 * skew + (q * q * q - 3.0 * q) / 24.0 * (kurt - 3.0)
            - (2.0 * q * q * q - 5.0 * q) / 36.0 * skew * skew;

        let cf = avg + w * std_dev;
        if cf.is_finite() && cf > 0.0 {
            Ok(cf)
        } else {
            Ok((avg + 5.0 * std_dev).max(QL_EPSILON))
        }
    }

    fn cdf_nu_ds(&self, x: Real, nu_0: Real, nu_t: Real, dt: Time) -> Result<Real> {
        const MAX_UPPER_ITERS: usize = 10_000;
        const MAX_TRAP_ITERS: usize = 1_000_000;
        let eps = 1e-4;
        let u_eps = self
            .cornish_fisher_eps(nu_0, nu_t, dt, eps)?
            .clamp(0.1, 100.0);

        ql_require!(
            eps.is_finite() && eps > 0.0,
            "eps must be positive and finite: {eps}"
        );

        match self.discretization {
            HestonDiscretization::BroadieKayaExactSchemeLaguerre => {
                let gauss_laguerre = cached_gauss_laguerre_128()?;
                let mut upper = u_eps / 2.0;
                for _ in 0..MAX_UPPER_ITERS {
                    if self.phi(Complex64::from(upper), nu_0, nu_t, dt)?.norm() / upper <= eps {
                        break;
                    }
                    upper *= 2.0;
                    if !upper.is_finite() {
                        return Err(QlError::NotConverged(
                            "Broadie-Kaya Laguerre upper limit overflowed".into(),
                        ));
                    }
                }
                if self.phi(Complex64::from(upper), nu_0, nu_t, dt)?.norm() / upper > eps {
                    return Err(QlError::NotConverged(
                        "Broadie-Kaya Laguerre upper limit search exceeded max iterations".into(),
                    ));
                }
                if x < upper {
                    let val =
                        gauss_laguerre.integrate(|u| self.ch(x, u, nu_0, nu_t, dt).unwrap_or(0.0));
                    Ok(val.clamp(0.0, 1.0))
                } else {
                    Ok(1.0)
                }
            }
            HestonDiscretization::BroadieKayaExactSchemeLobatto => {
                let mut upper = u_eps / 2.0;
                for _ in 0..MAX_UPPER_ITERS {
                    if self.phi(Complex64::from(upper), nu_0, nu_t, dt)?.norm() / upper <= eps {
                        break;
                    }
                    upper *= 2.0;
                    if !upper.is_finite() {
                        return Err(QlError::NotConverged(
                            "Broadie-Kaya Lobatto upper limit overflowed".into(),
                        ));
                    }
                }
                if self.phi(Complex64::from(upper), nu_0, nu_t, dt)?.norm() / upper > eps {
                    return Err(QlError::NotConverged(
                        "Broadie-Kaya Lobatto upper limit search exceeded max iterations".into(),
                    ));
                }
                if x < upper {
                    let lobatto = GaussLobattoIntegral::with_defaults(100_000, eps)?;
                    let val = lobatto.integrate(
                        &|xi| self.ch(x, xi, nu_0, nu_t, dt).unwrap_or(0.0),
                        QL_EPSILON,
                        upper,
                    )?;
                    Ok(val.clamp(0.0, 1.0))
                } else {
                    Ok(1.0)
                }
            }
            HestonDiscretization::BroadieKayaExactSchemeTrapezoidal => {
                let h = 0.05;
                let mut si_prev = si(0.5 * h * x);
                let mut s = M_2_PI * si_prev;
                let mut converged = false;
                for j in 1..=MAX_TRAP_ITERS {
                    let u = h * (j as Real);
                    let si_n = si(x * (u + 0.5 * h));
                    let f = self.phi(Complex64::from(u), nu_0, nu_t, dt)?;
                    s += M_2_PI * f.re * (si_n - si_prev);
                    si_prev = si_n;
                    if M_2_PI * f.norm() / (j as Real) <= eps {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    return Err(QlError::NotConverged(
                        "Broadie-Kaya trapezoidal integration exceeded max iterations".into(),
                    ));
                }
                Ok(s)
            }
            _ => Err(QlError::InvalidOperation(
                "unknown integration method for Broadie-Kaya scheme".to_string(),
            )),
        }
    }

    fn fwd_rate_diff(&self, start: Time, end: Time) -> Result<Real> {
        let r = self
            .risk_free_rate
            .forward_rate_time(
                start,
                end,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .dividend_yield
            .forward_rate_time(
                start,
                end,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        Ok(r - q)
    }

    fn evolve_qe(
        &self,
        t0: Time,
        x0: &Array,
        dt: Time,
        dw: &Array,
        martingale: bool,
    ) -> Result<Array> {
        let mut ret_val = Array::new(2);
        let ex = (-self.kappa * dt).exp();
        let m = self.theta + (x0[1] - self.theta) * ex;
        let s2 = x0[1] * self.sigma * self.sigma * ex / self.kappa * (1.0 - ex)
            + self.theta * self.sigma * self.sigma / (2.0 * self.kappa) * (1.0 - ex) * (1.0 - ex);
        let psi = if m > 0.0 {
            s2 / (m * m)
        } else {
            Real::INFINITY
        };

        let g1 = 0.5;
        let g2 = 0.5;
        let mut k0 = -self.rho * self.kappa * self.theta * dt / self.sigma;
        let k1 = g1 * dt * (self.kappa * self.rho / self.sigma - 0.5) - self.rho / self.sigma;
        let k2 = g2 * dt * (self.kappa * self.rho / self.sigma - 0.5) + self.rho / self.sigma;
        let k3 = g1 * dt * (1.0 - self.rho * self.rho);
        let k4 = g2 * dt * (1.0 - self.rho * self.rho);
        let a_coef = k2 + 0.5 * k4;

        if psi < 1.5 {
            let b2 = 2.0 / psi - 1.0 + (2.0 / psi * (2.0 / psi - 1.0)).sqrt();
            let b = b2.sqrt();
            let a = m / (1.0 + b2);
            if martingale {
                ql_require!(a_coef < 1.0 / (2.0 * a), "illegal value in QE martingale");
                k0 = -a_coef * b2 * a / (1.0 - 2.0 * a_coef * a)
                    + 0.5 * (1.0 - 2.0 * a_coef * a).ln()
                    - (k1 + 0.5 * k3) * x0[1];
            }
            ret_val[1] = a * (b + dw[1]) * (b + dw[1]);
        } else if m <= 0.0 {
            if martingale {
                k0 = -(k1 + 0.5 * k3) * x0[1];
            }
            ret_val[1] = 0.0;
        } else {
            let p = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p) / m;
            let u = CumulativeNormalDistribution::standard().value(dw[1]);
            if martingale {
                ql_require!(a_coef < beta, "illegal value in QE martingale");
                k0 = -(p + beta * (1.0 - p) / (beta - a_coef)).ln() - (k1 + 0.5 * k3) * x0[1];
            }
            ret_val[1] = if u <= p {
                0.0
            } else {
                ((1.0 - p) / (1.0 - u)).ln() / beta
            };
        }

        let mu = self.fwd_rate_diff(t0, t0 + dt)?;
        ret_val[0] = x0[0]
            * (mu * dt
                + k0
                + k1 * x0[1]
                + k2 * ret_val[1]
                + (k3 * x0[1] + k4 * ret_val[1]).sqrt() * dw[0])
                .exp();
        Ok(ret_val)
    }

    fn evolve_broadie_kaya(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let nu_0 = x0[1];
        let nu_t = self.variance_distribution(nu_0, dw[1], dt)?;
        let x_target = CumulativeNormalDistribution::standard()
            .value(dw[2])
            .clamp(0.0, 1.0 - QL_EPSILON);

        let vds = Brent::new().solve_with_step(
            |xi| self.cdf_nu_ds(xi, nu_0, nu_t, dt).unwrap_or(Real::NAN) - x_target,
            1e-5,
            self.theta * dt,
            0.1 * self.theta * dt,
        )?;
        let vdw = (nu_t - nu_0 - self.kappa * self.theta * dt + self.kappa * vds) / self.sigma;
        let mu = self.fwd_rate_diff(t0, t0 + dt)? * dt - 0.5 * vds + self.rho * vdw;
        let sig = ((1.0 - self.rho * self.rho) * vds).sqrt();
        Ok(Array::from_vec(vec![
            x0[0] * (mu + sig * dw[0]).exp(),
            nu_t,
        ]))
    }
}

impl StochasticProcess for HestonProcess {
    fn size(&self) -> Size {
        2
    }

    fn factors(&self) -> Size {
        if matches!(
            self.discretization,
            HestonDiscretization::BroadieKayaExactSchemeLobatto
                | HestonDiscretization::BroadieKayaExactSchemeTrapezoidal
                | HestonDiscretization::BroadieKayaExactSchemeLaguerre
        ) {
            3
        } else {
            2
        }
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.s0.value().unwrap_or(Real::NAN), self.v0])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "Heston state vector must have length 2");
        let vol = if x[1] > 0.0 {
            x[1].sqrt()
        } else if self.discretization == HestonDiscretization::Reflection {
            -(-x[1]).sqrt()
        } else {
            0.0
        };
        let r = self
            .risk_free_rate
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let q = self
            .dividend_yield
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let v_drift_term = if self.discretization == HestonDiscretization::PartialTruncation {
            x[1]
        } else {
            vol * vol
        };
        Ok(Array::from_vec(vec![
            r - q - 0.5 * vol * vol,
            self.kappa * (self.theta - v_drift_term),
        ]))
    }

    fn diffusion(&self, _t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 2, "Heston state vector must have length 2");
        let vol = if x[1] > 0.0 {
            x[1].sqrt()
        } else if self.discretization == HestonDiscretization::Reflection {
            -(-x[1]).sqrt()
        } else {
            1e-8
        };
        let sigma2 = self.sigma * vol;
        let sqrhov = (1.0 - self.rho * self.rho).sqrt();
        let mut tmp = Matrix::zeros(2, 2);
        tmp[(0, 0)] = vol;
        tmp[(0, 1)] = 0.0;
        tmp[(1, 0)] = self.rho * sigma2;
        tmp[(1, 1)] = sqrhov * sigma2;
        Ok(tmp)
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == 2 && dx.len() == 2,
            "Heston apply requires length-2 vectors"
        );
        Ok(Array::from_vec(vec![x0[0] * dx[0].exp(), x0[1] + dx[1]]))
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(x0.len() == 2, "Heston state vector must have length 2");
        ql_require!(
            dw.len() >= self.factors(),
            "Heston dw length {} < factors {}",
            dw.len(),
            self.factors()
        );
        ql_require!(dt >= 0.0, "negative dt ({dt}) in HestonProcess::evolve");

        let mut ret_val = Array::new(2);
        let sdt = dt.sqrt();
        let sqrhov = (1.0 - self.rho * self.rho).sqrt();

        match self.discretization {
            HestonDiscretization::PartialTruncation => {
                let vol = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
                let vol2 = self.sigma * vol;
                let mu = self.fwd_rate_diff(t0, t0 + dt)? - 0.5 * vol * vol;
                let nu = self.kappa * (self.theta - x0[1]);
                ret_val[0] = x0[0] * (mu * dt + vol * dw[0] * sdt).exp();
                ret_val[1] = x0[1] + nu * dt + vol2 * sdt * (self.rho * dw[0] + sqrhov * dw[1]);
                Ok(ret_val)
            }
            HestonDiscretization::FullTruncation => {
                let vol = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
                let vol2 = self.sigma * vol;
                let mu = self.fwd_rate_diff(t0, t0 + dt)? - 0.5 * vol * vol;
                let nu = self.kappa * (self.theta - vol * vol);
                ret_val[0] = x0[0] * (mu * dt + vol * dw[0] * sdt).exp();
                ret_val[1] = x0[1] + nu * dt + vol2 * sdt * (self.rho * dw[0] + sqrhov * dw[1]);
                Ok(ret_val)
            }
            HestonDiscretization::Reflection => {
                let vol = x0[1].abs().sqrt();
                let vol2 = self.sigma * vol;
                let mu = self.fwd_rate_diff(t0, t0 + dt)? - 0.5 * vol * vol;
                let nu = self.kappa * (self.theta - vol * vol);
                ret_val[0] = x0[0] * (mu * dt + vol * dw[0] * sdt).exp();
                ret_val[1] = vol * vol + nu * dt + vol2 * sdt * (self.rho * dw[0] + sqrhov * dw[1]);
                Ok(ret_val)
            }
            HestonDiscretization::NonCentralChiSquareVariance => {
                let vol = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
                let mu = self.fwd_rate_diff(t0, t0 + dt)? - 0.5 * vol * vol;
                ret_val[1] = self.variance_distribution(x0[1], dw[1], dt)?;
                let dy = (mu - self.rho / self.sigma * self.kappa * (self.theta - vol * vol)) * dt
                    + vol * sqrhov * dw[0] * sdt;
                ret_val[0] = x0[0] * (dy + self.rho / self.sigma * (ret_val[1] - x0[1])).exp();
                Ok(ret_val)
            }
            HestonDiscretization::QuadraticExponential => self.evolve_qe(t0, x0, dt, dw, false),
            HestonDiscretization::QuadraticExponentialMartingale => {
                self.evolve_qe(t0, x0, dt, dw, true)
            }
            HestonDiscretization::BroadieKayaExactSchemeLobatto
            | HestonDiscretization::BroadieKayaExactSchemeLaguerre
            | HestonDiscretization::BroadieKayaExactSchemeTrapezoidal => {
                self.evolve_broadie_kaya(t0, x0, dt, dw)
            }
        }
    }

    fn time(&self, date: Date) -> Result<Time> {
        Ok(self
            .risk_free_rate
            .day_counter()
            .year_fraction(self.risk_free_rate.reference_date(), date))
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

// ---------------------------------------------------------------------------
// BatesProcess
// ---------------------------------------------------------------------------

/// Bates stochastic-volatility jump-diffusion process (`QuantLib::BatesProcess`).
///
/// Extends [`HestonProcess`] with log-normal compound Poisson jumps on the spot price.
#[derive(Debug, Clone)]
pub struct BatesProcess {
    heston: HestonProcess,
    lambda: Real,
    delta: Real,
    nu: Real,
    m: Real,
}

impl BatesProcess {
    /// Creates a `BatesProcess` with default [`HestonDiscretization::FullTruncation`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        kappa: Real,
        theta: Real,
        sigma: Real,
        rho: Real,
        lambda: Real,
        nu: Real,
        delta: Real,
    ) -> Self {
        Self::with_discretization(
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            lambda,
            nu,
            delta,
            HestonDiscretization::FullTruncation,
        )
    }

    /// Creates a `BatesProcess` with an explicit [`HestonDiscretization`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_discretization(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        kappa: Real,
        theta: Real,
        sigma: Real,
        rho: Real,
        lambda: Real,
        nu: Real,
        delta: Real,
        discretization: HestonDiscretization,
    ) -> Self {
        let heston = HestonProcess::with_discretization(
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            discretization,
        );
        let m = (nu + 0.5 * delta * delta).exp() - 1.0;
        Self {
            heston,
            lambda,
            delta,
            nu,
            m,
        }
    }

    /// Jump arrival intensity $\lambda$.
    #[must_use]
    pub const fn lambda(&self) -> Real {
        self.lambda
    }

    /// Mean log-jump size $\nu$.
    #[must_use]
    pub const fn nu(&self) -> Real {
        self.nu
    }

    /// Log-jump standard deviation $\delta$.
    #[must_use]
    pub const fn delta(&self) -> Real {
        self.delta
    }

    /// Underlying [`HestonProcess`].
    pub const fn heston_process(&self) -> &HestonProcess {
        &self.heston
    }

    /// Initial variance $v_0$.
    #[must_use]
    pub const fn v0(&self) -> Real {
        self.heston.v0()
    }

    /// Correlation $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.heston.rho()
    }

    /// Mean-reversion speed $\kappa$.
    #[must_use]
    pub const fn kappa(&self) -> Real {
        self.heston.kappa()
    }

    /// Long-run variance $\theta$.
    #[must_use]
    pub const fn theta(&self) -> Real {
        self.heston.theta()
    }

    /// Volatility of variance $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.heston.sigma()
    }

    /// Initial spot quote $S_0$.
    pub fn s0(&self) -> &Arc<dyn Quote> {
        self.heston.s0()
    }

    /// Dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        self.heston.dividend_yield()
    }

    /// Risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        self.heston.risk_free_rate()
    }
}

impl StochasticProcess for BatesProcess {
    fn size(&self) -> Size {
        self.heston.size()
    }

    fn factors(&self) -> Size {
        self.heston.factors() + 2
    }

    fn initial_values(&self) -> Array {
        self.heston.initial_values()
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        let mut ret_val = self.heston.drift(t, x)?;
        ret_val[0] -= self.lambda * self.m;
        Ok(ret_val)
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        self.heston.diffusion(t, x)
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        self.heston.apply(x0, dx)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let heston_factors = self.heston.factors();
        ql_require!(
            dw.len() >= heston_factors + 2,
            "Bates dw length {} < factors {}",
            dw.len(),
            heston_factors + 2
        );

        let p = CumulativeNormalDistribution::standard()
            .value(dw[heston_factors])
            .clamp(0.0, 1.0 - QL_EPSILON);
        let lambda_dt = self.lambda * dt;
        let n = if lambda_dt > 0.0 {
            InverseCumulativePoisson::new(lambda_dt)?.value(p)
        } else {
            0.0
        };

        let mut ret_val = self.heston.evolve(t0, x0, dt, dw)?;
        ret_val[0] *= (-self.lambda * self.m * dt
            + self.nu * n
            + self.delta * n.sqrt() * dw[heston_factors + 1])
            .exp();
        Ok(ret_val)
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.heston.time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

// ---------------------------------------------------------------------------
// GjrGarchProcess
// ---------------------------------------------------------------------------

/// Discretization scheme for [`GjrGarchProcess`] (`GJRGARCHProcess::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum GjrGarchDiscretization {
    /// Partial truncation Euler scheme.
    PartialTruncation,
    /// Full truncation Euler scheme (default).
    #[default]
    FullTruncation,
    /// Reflection Euler scheme.
    Reflection,
}

/// Stochastic-volatility GJR-GARCH(1,1) diffusion limit process (`QuantLib::GJRGARCHProcess`).
#[derive(Clone)]
pub struct GjrGarchProcess {
    risk_free_rate: Arc<dyn YieldTermStructure>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    s0: Arc<dyn Quote>,
    v0: Real,
    omega: Real,
    alpha: Real,
    beta: Real,
    gamma: Real,
    lambda: Real,
    days_per_year: Real,
    discretization: GjrGarchDiscretization,
}

impl std::fmt::Debug for GjrGarchProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GjrGarchProcess")
            .field("s0", &self.s0.value().ok())
            .field("v0", &self.v0)
            .field("omega", &self.omega)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("gamma", &self.gamma)
            .field("lambda", &self.lambda)
            .field("days_per_year", &self.days_per_year)
            .field("discretization", &self.discretization)
            .finish_non_exhaustive()
    }
}

impl GjrGarchProcess {
    /// Creates a `GjrGarchProcess` with `days_per_year = 252.0` and
    /// [`GjrGarchDiscretization::FullTruncation`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        omega: Real,
        alpha: Real,
        beta: Real,
        gamma: Real,
        lambda: Real,
    ) -> Self {
        Self::with_discretization(
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            omega,
            alpha,
            beta,
            gamma,
            lambda,
            252.0,
            GjrGarchDiscretization::FullTruncation,
        )
    }

    /// Creates a `GjrGarchProcess` with explicit `days_per_year` and [`GjrGarchDiscretization`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_discretization(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        omega: Real,
        alpha: Real,
        beta: Real,
        gamma: Real,
        lambda: Real,
        days_per_year: Real,
        discretization: GjrGarchDiscretization,
    ) -> Self {
        Self {
            risk_free_rate,
            dividend_yield,
            s0,
            v0,
            omega,
            alpha,
            beta,
            gamma,
            lambda,
            days_per_year,
            discretization,
        }
    }

    /// Daily initial variance $v_0$.
    #[must_use]
    pub const fn v0(&self) -> Real {
        self.v0
    }

    /// Risk-premium parameter $\lambda$.
    #[must_use]
    pub const fn lambda(&self) -> Real {
        self.lambda
    }

    /// Daily constant variance intercept $\omega$.
    #[must_use]
    pub const fn omega(&self) -> Real {
        self.omega
    }

    /// Daily ARCH coefficient $\alpha$.
    #[must_use]
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// Daily GARCH persistence $\beta$.
    #[must_use]
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// Daily leverage coefficient $\gamma$.
    #[must_use]
    pub const fn gamma(&self) -> Real {
        self.gamma
    }

    /// Annualization factor (trading days per year).
    #[must_use]
    pub const fn days_per_year(&self) -> Real {
        self.days_per_year
    }

    /// Discretization scheme.
    #[must_use]
    pub const fn discretization(&self) -> GjrGarchDiscretization {
        self.discretization
    }

    /// Initial spot quote $S_0$.
    pub fn s0(&self) -> &Arc<dyn Quote> {
        &self.s0
    }

    /// Dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.dividend_yield
    }

    /// Risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.risk_free_rate
    }

    fn moment_constants(&self) -> (Real, Real, Real, Real) {
        let big_n = CumulativeNormalDistribution::standard().value(self.lambda);
        let small_n = (-0.5 * self.lambda * self.lambda).exp() / (2.0 * M_PI).sqrt();
        let l2 = self.lambda * self.lambda;
        let q2 = 1.0 + l2;
        let q3 = self.lambda * small_n + big_n + l2 * big_n;
        let sigma2 = 2.0 + 4.0 * l2;
        let eml_e4 = l2 * self.lambda * small_n
            + 5.0 * self.lambda * small_n
            + 3.0 * big_n
            + l2 * l2 * big_n
            + 6.0 * l2 * big_n;
        let sigma3 = eml_e4 - q3 * q3;
        let sigma12 = -2.0 * self.lambda;
        let sigma13 = -2.0 * small_n - 2.0 * self.lambda * big_n;
        let sigma23 = 2.0 * big_n + sigma12 * sigma13;
        let rho1 = self.days_per_year.sqrt() * (self.alpha * sigma12 + self.gamma * sigma13);
        let rho2 = self.days_per_year.sqrt()
            * (self.alpha * self.alpha * (sigma2 - sigma12 * sigma12)
                + self.gamma * self.gamma * (sigma3 - sigma13 * sigma13)
                + 2.0 * self.alpha * self.gamma * (sigma23 - sigma12 * sigma13))
                .sqrt();
        (q2, q3, rho1, rho2)
    }
}

impl StochasticProcess for GjrGarchProcess {
    fn size(&self) -> Size {
        2
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![
            self.s0.value().unwrap_or(Real::NAN),
            self.days_per_year * self.v0,
        ])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "GJR-GARCH state vector must have length 2");
        let (q2, q3, _, _) = self.moment_constants();
        let vol = if x[1] > 0.0 {
            x[1].sqrt()
        } else if self.discretization == GjrGarchDiscretization::Reflection {
            -(-x[1]).sqrt()
        } else {
            0.0
        };
        let r = self
            .risk_free_rate
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let q = self
            .dividend_yield
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let v_term = if self.discretization == GjrGarchDiscretization::PartialTruncation {
            x[1]
        } else {
            vol * vol
        };
        Ok(Array::from_vec(vec![
            r - q - 0.5 * vol * vol,
            self.days_per_year * self.days_per_year * self.omega
                + self.days_per_year
                    * (self.beta + self.alpha * q2 + self.gamma * q3 - 1.0)
                    * v_term,
        ]))
    }

    fn diffusion(&self, _t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 2, "GJR-GARCH state vector must have length 2");
        let (_, _, rho1_base, rho2_base) = self.moment_constants();
        let vol = if x[1] > 0.0 {
            x[1].sqrt()
        } else if self.discretization == GjrGarchDiscretization::Reflection {
            -(-x[1]).sqrt()
        } else {
            1e-8
        };
        let mut tmp = Matrix::zeros(2, 2);
        tmp[(0, 0)] = vol;
        tmp[(0, 1)] = 0.0;
        tmp[(1, 0)] = rho1_base * vol * vol;
        tmp[(1, 1)] = rho2_base * vol * vol;
        Ok(tmp)
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == 2 && dx.len() == 2,
            "GJR-GARCH apply requires length-2 vectors"
        );
        Ok(Array::from_vec(vec![x0[0] * dx[0].exp(), x0[1] + dx[1]]))
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == 2 && dw.len() >= 2,
            "GJR-GARCH evolve requires length-2 state and >=2 factors"
        );
        ql_require!(dt >= 0.0, "negative dt ({dt}) in GjrGarchProcess::evolve");

        let (q2, q3, rho1, rho2) = self.moment_constants();
        let sdt = dt.sqrt();
        let r = self
            .risk_free_rate
            .forward_rate_time(
                t0,
                t0 + dt,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .dividend_yield
            .forward_rate_time(
                t0,
                t0 + dt,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();

        let (vol, v_base, v_drift_arg) = match self.discretization {
            GjrGarchDiscretization::PartialTruncation => {
                let vol = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
                (vol, x0[1], x0[1])
            }
            GjrGarchDiscretization::FullTruncation => {
                let vol = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
                (vol, x0[1], vol * vol)
            }
            GjrGarchDiscretization::Reflection => {
                let vol = x0[1].abs().sqrt();
                (vol, vol * vol, vol * vol)
            }
        };

        let mu = r - q - 0.5 * vol * vol;
        let nu = self.days_per_year * self.days_per_year * self.omega
            + self.days_per_year
                * (self.beta + self.alpha * q2 + self.gamma * q3 - 1.0)
                * v_drift_arg;

        Ok(Array::from_vec(vec![
            x0[0] * (mu * dt + vol * dw[0] * sdt).exp(),
            v_base + nu * dt + sdt * vol * vol * (rho1 * dw[0] + rho2 * dw[1]),
        ]))
    }

    fn time(&self, date: Date) -> Result<Time> {
        Ok(self
            .risk_free_rate
            .day_counter()
            .year_fraction(self.risk_free_rate.reference_date(), date))
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

// ---------------------------------------------------------------------------
// HestonSLVProcess
// ---------------------------------------------------------------------------

/// Heston stochastic local volatility (SLV) process (`QuantLib::HestonSLVProcess`).
#[derive(Clone)]
pub struct HestonSLVProcess {
    heston_process: Arc<HestonProcess>,
    leverage_fct: Arc<dyn LocalVolTermStructure>,
    mixing_factor: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
    mixed_sigma: Real,
}

impl std::fmt::Debug for HestonSLVProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonSLVProcess")
            .field("v0", &self.v0)
            .field("kappa", &self.kappa)
            .field("theta", &self.theta)
            .field("sigma", &self.sigma)
            .field("rho", &self.rho)
            .field("mixing_factor", &self.mixing_factor)
            .finish_non_exhaustive()
    }
}

impl HestonSLVProcess {
    /// Creates a `HestonSLVProcess` with `mixing_factor = 1.0`.
    pub fn new(
        heston_process: Arc<HestonProcess>,
        leverage_fct: Arc<dyn LocalVolTermStructure>,
    ) -> Self {
        Self::with_mixing_factor(heston_process, leverage_fct, 1.0)
    }

    /// Creates a `HestonSLVProcess` with an explicit `mixing_factor`.
    pub fn with_mixing_factor(
        heston_process: Arc<HestonProcess>,
        leverage_fct: Arc<dyn LocalVolTermStructure>,
        mixing_factor: Real,
    ) -> Self {
        let v0 = heston_process.v0();
        let kappa = heston_process.kappa();
        let theta = heston_process.theta();
        let sigma = heston_process.sigma();
        let rho = heston_process.rho();
        let mixed_sigma = mixing_factor * sigma;
        Self {
            heston_process,
            leverage_fct,
            mixing_factor,
            kappa,
            theta,
            sigma,
            rho,
            v0,
            mixed_sigma,
        }
    }

    /// Initial variance $v_0$.
    #[must_use]
    pub const fn v0(&self) -> Real {
        self.v0
    }

    /// Correlation $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Mean-reversion speed $\kappa$.
    #[must_use]
    pub const fn kappa(&self) -> Real {
        self.kappa
    }

    /// Long-run variance $\theta$.
    #[must_use]
    pub const fn theta(&self) -> Real {
        self.theta
    }

    /// Unmixed volatility of variance $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Mixing factor $\eta$.
    #[must_use]
    pub const fn mixing_factor(&self) -> Real {
        self.mixing_factor
    }

    /// Leverage local-volatility surface $L(t, S)$.
    pub fn leverage_fct(&self) -> &Arc<dyn LocalVolTermStructure> {
        &self.leverage_fct
    }

    /// Underlying [`HestonProcess`].
    pub fn heston_process(&self) -> &Arc<HestonProcess> {
        &self.heston_process
    }

    /// Initial spot quote $S_0$.
    pub fn s0(&self) -> &Arc<dyn Quote> {
        self.heston_process.s0()
    }

    /// Dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        self.heston_process.dividend_yield()
    }

    /// Risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        self.heston_process.risk_free_rate()
    }
}

impl StochasticProcess for HestonSLVProcess {
    fn size(&self) -> Size {
        2
    }

    fn factors(&self) -> Size {
        2
    }

    fn initial_values(&self) -> Array {
        self.heston_process.initial_values()
    }

    fn initial_values_into(&self, out: &mut [Real]) {
        self.heston_process.initial_values_into(out);
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        self.heston_process.apply(x0, dx)
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "HestonSLV state vector must have length 2");
        let l_val = self.leverage_fct.local_vol_time(t, x[0], true)?;
        let vol = 1e-8_f64.max(x[1].sqrt() * l_val);
        let r = self
            .risk_free_rate()
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let q = self
            .dividend_yield()
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(Array::from_vec(vec![
            r - q - 0.5 * vol * vol,
            self.kappa * (self.theta - x[1]),
        ]))
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 2, "HestonSLV state vector must have length 2");
        let l_val = self.leverage_fct.local_vol_time(t, x[0], true)?;
        let vol = 1e-8_f64.max(x[1].sqrt() * l_val);
        let sigma2 = self.mixed_sigma * x[1].sqrt();
        let sqrhov = (1.0 - self.rho * self.rho).sqrt();
        let mut tmp = Matrix::zeros(2, 2);
        tmp[(0, 0)] = vol;
        tmp[(0, 1)] = 0.0;
        tmp[(1, 0)] = self.rho * sigma2;
        tmp[(1, 1)] = sqrhov * sigma2;
        Ok(tmp)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let mut out = vec![0.0; 2];
        self.evolve_into(t0, x0.as_slice(), dt, dw.as_slice(), &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn evolve_into(
        &self,
        t0: Time,
        x0: &[Real],
        dt: Time,
        dw: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        ql_require!(
            x0.len() == 2 && dw.len() >= 2 && out.len() == 2,
            "HestonSLV evolve requires length-2 state and >=2 factors"
        );
        ql_require!(dt >= 0.0, "negative dt ({dt}) in HestonSLVProcess::evolve");

        let ex = (-self.kappa * dt).exp();
        let m = self.theta + (x0[1] - self.theta) * ex;
        let s2 = x0[1] * self.mixed_sigma * self.mixed_sigma * ex / self.kappa * (1.0 - ex)
            + self.theta * self.mixed_sigma * self.mixed_sigma / (2.0 * self.kappa)
                * (1.0 - ex)
                * (1.0 - ex);
        let psi = s2 / (m * m);

        if psi < 1.5 {
            let b2 = 2.0 / psi - 1.0 + (2.0 / psi * (2.0 / psi - 1.0)).sqrt();
            let b = b2.sqrt();
            let a = m / (1.0 + b2);
            out[1] = a * (b + dw[1]) * (b + dw[1]);
        } else {
            let p = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p) / m;
            let u = CumulativeNormalDistribution::standard().value(dw[1]);
            out[1] = if u <= p {
                0.0
            } else {
                ((1.0 - p) / (1.0 - u)).ln() / beta
            };
        }

        let r = self
            .risk_free_rate()
            .forward_rate_time(
                t0,
                t0 + dt,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .dividend_yield()
            .forward_rate_time(
                t0,
                t0 + dt,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let mu = r - q;
        let rho1 = (1.0 - self.rho * self.rho).sqrt();
        let l_0 = self.leverage_fct.local_vol_time(t0, x0[0], true)?;
        let mid_v = f64::midpoint(x0[1], out[1]);
        let v_0 = mid_v * l_0 * l_0;

        out[0] = x0[0]
            * (mu * dt - 0.5 * v_0 * dt
                + self.rho / self.mixed_sigma
                    * l_0
                    * (out[1] - self.kappa * self.theta * dt + mid_v * self.kappa * dt - x0[1])
                + rho1 * (v_0 * dt).sqrt() * dw[0])
                .exp();

        Ok(())
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.heston_process.time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

// ---------------------------------------------------------------------------
// HybridHestonHullWhiteDiscretization & HybridHestonHullWhiteProcess
// ---------------------------------------------------------------------------

/// Discretization scheme for [`HybridHestonHullWhiteProcess`]
/// (`HybridHestonHullWhiteProcess::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HybridHestonHullWhiteDiscretization {
    /// Standard Euler discretization for spot and short rate.
    Euler,
    /// Exact BSM-Hull-White conditional step discretization (default).
    #[default]
    BsmHullWhite,
}

/// Three-factor hybrid equity (Heston) and interest-rate (Hull-White) process
/// (`QuantLib::HybridHestonHullWhiteProcess`).
#[derive(Clone)]
pub struct HybridHestonHullWhiteProcess {
    heston_process: Arc<HestonProcess>,
    hull_white_process: Arc<HullWhiteForwardProcess>,
    corr_equity_short_rate: Real,
    discretization: HybridHestonHullWhiteDiscretization,
    max_rho: Real,
    t_forward: Time,
    end_discount: DiscountFactor,
}

impl std::fmt::Debug for HybridHestonHullWhiteProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridHestonHullWhiteProcess")
            .field("corr_equity_short_rate", &self.corr_equity_short_rate)
            .field("discretization", &self.discretization)
            .field("t_forward", &self.t_forward)
            .field("end_discount", &self.end_discount)
            .finish_non_exhaustive()
    }
}

impl HybridHestonHullWhiteProcess {
    /// Creates a `HybridHestonHullWhiteProcess` with default
    /// [`HybridHestonHullWhiteDiscretization::BsmHullWhite`].
    pub fn new(
        heston_process: Arc<HestonProcess>,
        hull_white_process: Arc<HullWhiteForwardProcess>,
        corr_equity_short_rate: Real,
    ) -> Result<Self> {
        Self::with_discretization(
            heston_process,
            hull_white_process,
            corr_equity_short_rate,
            HybridHestonHullWhiteDiscretization::BsmHullWhite,
        )
    }

    /// Creates a `HybridHestonHullWhiteProcess` with an explicit discretization scheme.
    pub fn with_discretization(
        heston_process: Arc<HestonProcess>,
        hull_white_process: Arc<HullWhiteForwardProcess>,
        corr_equity_short_rate: Real,
        discretization: HybridHestonHullWhiteDiscretization,
    ) -> Result<Self> {
        let xi = heston_process.rho();
        ql_require!(
            corr_equity_short_rate * corr_equity_short_rate + xi * xi <= 1.0,
            "correlation matrix is not positive definite"
        );
        ql_require!(
            hull_white_process.sigma() > 0.0,
            "positive vol of Hull White process is required"
        );
        let max_rho = (1.0 - xi * xi).sqrt() - QL_EPSILON.sqrt();
        let t_forward = hull_white_process.forward_measure_time();
        let end_discount = heston_process
            .risk_free_rate()
            .discount_time(t_forward, true)?;

        Ok(Self {
            heston_process,
            hull_white_process,
            corr_equity_short_rate,
            discretization,
            max_rho,
            t_forward,
            end_discount,
        })
    }

    /// Evaluates the $T$-forward numeraire $N(t) = P(t, T, r_t) / P(0, T)$.
    pub fn numeraire(&self, t: Time, x: &Array) -> Result<DiscountFactor> {
        ql_require!(
            x.len() == 3,
            "HybridHestonHullWhite state must have length 3"
        );
        let a = self.hull_white_process.a();
        let sigma = self.hull_white_process.sigma();
        let rts = self.heston_process.risk_free_rate();

        let b_fn = |t1: Time, t2: Time| -> Real {
            if a.abs() < QL_EPSILON.sqrt() {
                t2 - t1
            } else {
                (1.0 - (-a * (t2 - t1)).exp()) / a
            }
        };

        let d1 = rts.discount_time(t, true)?;
        let d2 = rts.discount_time(self.t_forward, true)?;
        let fwd = rts
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let b_t_t = b_fn(t, self.t_forward);
        let temp = sigma * b_t_t;
        let a_t_t = (b_t_t * fwd - 0.25 * temp * temp * b_fn(0.0, 2.0 * t)).exp() * d2 / d1;
        let discount_bond = a_t_t * (-b_t_t * x[2]).exp();
        Ok(discount_bond / self.end_discount)
    }

    /// Returns the underlying [`HestonProcess`].
    pub fn heston_process(&self) -> &Arc<HestonProcess> {
        &self.heston_process
    }

    /// Returns the underlying [`HullWhiteForwardProcess`].
    pub fn hull_white_process(&self) -> &Arc<HullWhiteForwardProcess> {
        &self.hull_white_process
    }

    /// Returns the equity–short-rate correlation $\eta$.
    #[must_use]
    pub const fn eta(&self) -> Real {
        self.corr_equity_short_rate
    }

    /// Returns the discretization scheme.
    #[must_use]
    pub const fn discretization(&self) -> HybridHestonHullWhiteDiscretization {
        self.discretization
    }
}

impl StochasticProcess for HybridHestonHullWhiteProcess {
    fn size(&self) -> Size {
        3
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![
            self.heston_process.s0().value().unwrap_or(Real::NAN),
            self.heston_process.v0(),
            self.hull_white_process.x0(),
        ])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(
            x.len() == 3,
            "HybridHestonHullWhite state must have length 3"
        );
        let x0 = Array::from_vec(vec![x[0], x[1]]);
        let y0 = self.heston_process.drift(t, &x0)?;
        let hw_drift = self.hull_white_process.try_drift(t, x[2])?;
        Ok(Array::from_vec(vec![y0[0], y0[1], hw_drift]))
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == 3 && dx.len() == 3,
            "HybridHestonHullWhite apply requires length-3 vectors"
        );
        let xt = Array::from_vec(vec![x0[0], x0[1]]);
        let dxt = Array::from_vec(vec![dx[0], dx[1]]);
        let yt = self.heston_process.apply(&xt, &dxt)?;
        Ok(Array::from_vec(vec![
            yt[0],
            yt[1],
            self.hull_white_process.apply(x0[2], dx[2]),
        ]))
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(
            x.len() == 3,
            "HybridHestonHullWhite state must have length 3"
        );
        let xt = Array::from_vec(vec![x[0], x[1]]);
        let m = self.heston_process.diffusion(t, &xt)?;
        let mut ret_val = Matrix::zeros(3, 3);
        ret_val[(0, 0)] = m[(0, 0)];
        ret_val[(1, 0)] = m[(1, 0)];
        ret_val[(1, 1)] = m[(1, 1)];

        let sigma = self.hull_white_process.sigma();
        ret_val[(2, 0)] = self.corr_equity_short_rate * sigma;
        ret_val[(2, 1)] = -ret_val[(2, 0)] * ret_val[(1, 0)] / ret_val[(1, 1)];
        ret_val[(2, 2)] =
            (sigma * sigma - ret_val[(2, 1)] * ret_val[(2, 1)] - ret_val[(2, 0)] * ret_val[(2, 0)])
                .max(0.0)
                .sqrt();
        Ok(ret_val)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == 3 && dw.len() >= 3,
            "HybridHestonHullWhite evolve requires length-3 state and >=3 factors"
        );
        ql_require!(
            dt >= 0.0,
            "negative dt ({dt}) in HybridHestonHullWhiteProcess::evolve"
        );

        let r = x0[2];
        let a = self.hull_white_process.a();
        let sigma = self.hull_white_process.sigma();
        let rho = self.corr_equity_short_rate;
        let xi = self.heston_process.rho();
        let eta = if x0[1] > 0.0 { x0[1].sqrt() } else { 0.0 };
        let s = t0;
        let t = t0 + dt;
        let t_fwd = self.t_forward;

        let dy = self
            .heston_process
            .dividend_yield()
            .forward_rate_time(s, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let df = (self
            .heston_process
            .risk_free_rate()
            .discount_time(t, true)?
            / self
                .heston_process
                .risk_free_rate()
                .discount_time(s, true)?)
        .ln();

        let eat_fwd = (-a * t_fwd).exp();
        let eat = (-a * t).exp();
        let eas = (-a * s).exp();
        let iat = 1.0 / eat;
        let ias = 1.0 / eas;

        let m1 = -(dy + 0.5 * eta * eta) * dt - df;
        let m2 = -rho * sigma * eta / a * (dt - 1.0 / a * eat_fwd * (iat - ias));
        let m3 = (r - self.hull_white_process.alpha(s)?) * self.hull_white_process.b(s, t);
        let m4 = sigma * sigma / (2.0 * a * a)
            * (dt + 2.0 / a * (eat - eas) - 1.0 / (2.0 * a) * (eat * eat - eas * eas));
        let m5 = -sigma * sigma / (a * a)
            * (dt
                - 1.0 / a * (1.0 - eat * ias)
                - 1.0 / (2.0 * a) * eat_fwd * (iat - 2.0 * ias + eat * ias * ias));
        let mu = m1 + m2 + m3 + m4 + m5;

        let mut ret_val = Array::new(3);
        let eta2 = self.heston_process.sigma() * eta;
        let nu = self.heston_process.kappa() * (self.heston_process.theta() - eta * eta);

        ret_val[1] =
            x0[1] + nu * dt + eta2 * dt.sqrt() * (xi * dw[0] + (1.0 - xi * xi).sqrt() * dw[1]);

        match self.discretization {
            HybridHestonHullWhiteDiscretization::BsmHullWhite => {
                let v1 = eta * eta * dt
                    + sigma * sigma / (a * a)
                        * (dt - 2.0 / a * (1.0 - eat * ias)
                            + 1.0 / (2.0 * a) * (1.0 - eat * eat * ias * ias))
                    + 2.0 * sigma * eta / a * rho * (dt - 1.0 / a * (1.0 - eat * ias));
                let v2 = self.hull_white_process.variance(t0, r, dt);
                let v12 = (1.0 - eat * ias) * (sigma * eta / a * rho + sigma * sigma / (a * a))
                    - sigma * sigma / (2.0 * a * a) * (1.0 - eat * eat * ias * ias);

                ql_require!(
                    v1 > 0.0 && v2 > 0.0,
                    "zero or negative variance given (v1={v1}, v2={v2})"
                );

                let rho_t = (v12 / (v1 * v2).sqrt()).clamp(-self.max_rho, self.max_rho);
                let cond_var = 1.0 - rho_t * rho_t / (1.0 - xi * xi);
                ql_require!(
                    (-1.0..=1.0).contains(&rho_t) && cond_var >= 0.0,
                    "invalid terminal correlation (rho_t={rho_t})"
                );

                let dw_0 = dw[0];
                let dw_2 = rho_t * dw[0] - rho_t * xi / (1.0 - xi * xi).sqrt() * dw[1]
                    + cond_var.sqrt() * dw[2];

                ret_val[2] = self.hull_white_process.evolve(t0, r, dt, dw_2);
                let vol = v1.sqrt() * dw_0;
                ret_val[0] = x0[0] * (mu + vol).exp();
            }
            HybridHestonHullWhiteDiscretization::Euler => {
                let dw_2 = rho * dw[0] - rho * xi / (1.0 - xi * xi).sqrt() * dw[1]
                    + (1.0 - rho * rho / (1.0 - xi * xi)).sqrt() * dw[2];

                ret_val[2] = self.hull_white_process.evolve(t0, r, dt, dw_2);
                let vol = eta * dt.sqrt() * dw[0];
                ret_val[0] = x0[0] * (mu + vol).exp();
            }
        }

        Ok(ret_val)
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.heston_process.time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
