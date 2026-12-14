//! Characteristic functions and analytic / Fourier / COS option pricers for Heston,
//! Piecewise Time-Dependent Heston, Bates, and GJR-GARCH models matching
//! `ql/math/integrals/fourierintegration.cpp` and
//! `ql/pricingengines/vanilla/{analytichestonengine,analyticptdhestonengine,batesengine,coshestonengine,analyticgjrgarchengine}.cpp`.

use crate::equity::bates_model::{
    BatesDetJumpModel, BatesDoubleExpDetJumpModel, BatesDoubleExpModel, BatesModel,
};
use crate::equity::gjr_garch_model::GjrGarchModel;
use crate::equity::heston_control_variate::{HestonControlVariate, HestonParameters};
use crate::equity::heston_model::{HestonModel, PiecewiseTimeDependentHestonModel};
use crate::equity::heston_model_helper::HestonOptionPricer;
use num_complex::Complex64;
use rustingale_core::constants::{M_PI, M_SQRT2, M_SQRTPI};
use rustingale_core::{
    Compounding, OptionType, QL_EPSILON, QL_MAX_REAL, QlError, Real, Result, Size, Time, ql_require,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::functions::{expm1, log1p};
use rustingale_math::integrals::{
    DefaultPolicy, DiscreteSimpsonIntegrator, DiscreteTrapezoidIntegrator, ExpSinhIntegral,
    GaussChebyshev2ndIntegration, GaussChebyshevIntegration, GaussKronrodAdaptive,
    GaussLaguerreIntegration, GaussLegendreIntegration, GaussLobattoIntegral, Integrator,
    SimpsonIntegral, TanhSinhIntegral, TrapezoidIntegral,
};
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::{Date, Frequency};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

/// Complex logarithm / control-variate formula used by [`AnalyticHestonPricer`]
/// (`QuantLib::AnalyticHestonEngine::ComplexLogFormula`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ComplexLogFormula {
    /// Gatheral's branch-cut-free characteristic function without control variate.
    Gatheral,
    /// Legacy Albrecher/Sepp branch-correction formula without control variate.
    BranchCorrection,
    /// Gatheral form with Andersen–Piterbarg control variate.
    AndersenPiterbarg,
    /// Improved Andersen–Piterbarg control variate.
    AndersenPiterbargOptCV,
    /// Asymptotic characteristic function control variate.
    AsymptoticChF,
    /// Angled contour shift with control variate.
    AngledContour,
    /// Angled contour shift without control variate.
    AngledContourNoCV,
    /// Automatic selection between `AsymptoticChF` and `AngledContour`.
    #[default]
    OptimalCV,
}

/// Fourier integral evaluator matching `QuantLib::FourierIntegration`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum FourierIntegration {
    /// Gauss–Laguerre quadrature of order `n` (default 128).
    GaussLaguerre(Size),
    /// Gauss–Legendre quadrature of order `n` on $[0, \infty)$ mapped via $-\ln(\frac{1-x}{2})/c_\infty$.
    GaussLegendre(Size),
    /// Gauss–Chebyshev quadrature of order `n`.
    GaussChebyshev(Size),
    /// Gauss–Chebyshev 2nd-kind quadrature of order `n`.
    GaussChebyshev2nd(Size),
    /// Adaptive Gauss–Lobatto quadrature with optional relative tolerance, optional absolute tolerance, and max evaluations.
    GaussLobatto {
        /// Optional relative accuracy tolerance.
        rel_tolerance: Option<Real>,
        /// Optional absolute accuracy tolerance.
        abs_tolerance: Option<Real>,
        /// Maximum integrand evaluations.
        max_evaluations: Size,
    },
    /// Adaptive Gauss–Kronrod quadrature.
    GaussKronrod {
        /// Absolute tolerance.
        abs_tolerance: Real,
        /// Maximum integrand evaluations.
        max_evaluations: Size,
    },
    /// Adaptive composite Simpson quadrature.
    Simpson {
        /// Absolute tolerance.
        abs_tolerance: Real,
        /// Maximum integrand iterations.
        max_evaluations: Size,
    },
    /// Adaptive composite trapezoid quadrature.
    Trapezoid {
        /// Absolute tolerance.
        abs_tolerance: Real,
        /// Maximum integrand iterations.
        max_evaluations: Size,
    },
    /// Uniform-grid discrete trapezoid quadrature.
    DiscreteTrapezoid(Size),
    /// Uniform-grid discrete Simpson quadrature.
    DiscreteSimpson(Size),
    /// Double-exponential exp-sinh quadrature on $[0, \infty)$.
    ExpSinh {
        /// Relative tolerance.
        rel_tolerance: Real,
    },
    /// Double-exponential tanh-sinh quadrature.
    TanhSinh {
        /// Relative tolerance.
        rel_tolerance: Real,
    },
}

impl Default for FourierIntegration {
    fn default() -> Self {
        Self::GaussLaguerre(144)
    }
}

impl FourierIntegration {
    /// Returns `true` if the integration scheme adapts to the integrand rather than
    /// using fixed quadrature nodes (`QuantLib::FourierIntegration::isAdaptiveIntegration`).
    #[must_use]
    pub const fn is_adaptive_integration(&self) -> bool {
        matches!(
            self,
            Self::GaussLobatto { .. }
                | Self::GaussKronrod { .. }
                | Self::Simpson { .. }
                | Self::Trapezoid { .. }
                | Self::ExpSinh { .. }
                | Self::TanhSinh { .. }
        )
    }

    /// Evaluates the Fourier integral of `f` on $[0, \text{max\_bound}]$ (or $[0, \infty)$ when `max_bound` is `None`).
    pub fn calculate<F>(&self, c_inf: Real, f: F, max_bound: Option<Real>) -> Result<Real>
    where
        F: Fn(Real) -> Real,
    {
        self.calculate_scaled(c_inf, f, max_bound, 1.0)
    }

    /// Evaluates the Fourier integral with optional `ExpSinh` coordinate `scaling`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches across all supported Fourier integration quadratures"
    )]
    pub fn calculate_scaled<F>(
        &self,
        c_inf: Real,
        f: F,
        max_bound: Option<Real>,
        scaling: Real,
    ) -> Result<Real>
    where
        F: Fn(Real) -> Real,
    {
        match *self {
            Self::GaussLaguerre(order) => {
                static CACHE: OnceLock<RwLock<HashMap<Size, Arc<GaussLaguerreIntegration>>>> =
                    OnceLock::new();
                with_cached_quad(&CACHE, order, GaussLaguerreIntegration::with_order, |q| {
                    q.integrate(|x| {
                        let v = f(x);
                        if v.is_finite() { v } else { 0.0 }
                    })
                })
            }
            Self::GaussLegendre(order) => {
                static CACHE: OnceLock<RwLock<HashMap<Size, Arc<GaussLegendreIntegration>>>> =
                    OnceLock::new();
                with_cached_quad(&CACHE, order, GaussLegendreIntegration::new, |q| {
                    q.integrate(|x| integrand1(c_inf, &f, x))
                })
            }
            Self::GaussChebyshev(order) => {
                static CACHE: OnceLock<RwLock<HashMap<Size, Arc<GaussChebyshevIntegration>>>> =
                    OnceLock::new();
                with_cached_quad(&CACHE, order, GaussChebyshevIntegration::new, |q| {
                    q.integrate(|x| integrand1(c_inf, &f, x))
                })
            }
            Self::GaussChebyshev2nd(order) => {
                static CACHE: OnceLock<RwLock<HashMap<Size, Arc<GaussChebyshev2ndIntegration>>>> =
                    OnceLock::new();
                with_cached_quad(&CACHE, order, GaussChebyshev2ndIntegration::new, |q| {
                    q.integrate(|x| integrand1(c_inf, &f, x))
                })
            }
            Self::GaussLobatto {
                rel_tolerance,
                abs_tolerance,
                max_evaluations,
            } => {
                let integrator = GaussLobattoIntegral::new(
                    max_evaluations,
                    abs_tolerance.unwrap_or(QL_MAX_REAL),
                    rel_tolerance,
                    true,
                )?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, x), 0.0, 1.0)
                }
            }
            Self::GaussKronrod {
                abs_tolerance,
                max_evaluations,
            } => {
                let integrator = GaussKronrodAdaptive::new(abs_tolerance, max_evaluations)?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, x), 0.0, 1.0)
                }
            }
            Self::Simpson {
                abs_tolerance,
                max_evaluations,
            } => {
                let integrator = SimpsonIntegral::new(abs_tolerance, max_evaluations)?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, x), 0.0, 1.0)
                }
            }
            Self::Trapezoid {
                abs_tolerance,
                max_evaluations,
            } => {
                let integrator =
                    TrapezoidIntegral::<DefaultPolicy>::new(abs_tolerance, max_evaluations)?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, x), 0.0, 1.0)
                }
            }
            Self::DiscreteTrapezoid(evaluations) => {
                let integrator = DiscreteTrapezoidIntegrator::new(evaluations)?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, 1.0 - x), 0.0, 1.0)
                }
            }
            Self::DiscreteSimpson(evaluations) => {
                let integrator = DiscreteSimpsonIntegrator::new(evaluations)?;
                if let Some(upper) = max_bound {
                    integrator.integrate(&f, 0.0, upper)
                } else {
                    integrator.integrate(&|x| integrand2(c_inf, &f, 1.0 - x), 0.0, 1.0)
                }
            }
            Self::ExpSinh { rel_tolerance } => {
                let integrator = ExpSinhIntegral::new(rel_tolerance, 9)?;
                Ok(scaling
                    * integrator.integrate_half_infinite(&|x| {
                        let v = f(scaling * x);
                        if v.is_finite() { v } else { 0.0 }
                    })?)
            }
            Self::TanhSinh { rel_tolerance } => {
                let integrator = TanhSinhIntegral::new(
                    rel_tolerance,
                    15,
                    rustingale_core::QL_MIN_POSITIVE_REAL * 4.0,
                )?;
                integrator.integrate(
                    &|x| {
                        let v = f(x);
                        if v.is_finite() { v } else { 0.0 }
                    },
                    0.0,
                    QL_MAX_REAL,
                )
            }
        }
    }
}

fn with_cached_quad<T: Send + Sync + 'static>(
    cache: &'static OnceLock<RwLock<HashMap<Size, Arc<T>>>>,
    order: Size,
    build: impl FnOnce(Size) -> Result<T>,
    eval: impl FnOnce(&T) -> Real,
) -> Result<Real> {
    let lock = cache.get_or_init(|| RwLock::new(HashMap::new()));
    let existing = {
        let guard = lock.read().unwrap_or_else(PoisonError::into_inner);
        guard.get(&order).cloned()
    };
    let q = if let Some(hit) = existing {
        hit
    } else {
        let built = Arc::new(build(order)?);
        let mut guard = lock.write().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(guard.entry(order).or_insert_with(|| built))
    };
    Ok(eval(&q))
}

fn integrand1<F: Fn(Real) -> Real>(c_inf: Real, f: &F, x: Real) -> Real {
    if (1.0 - x) * c_inf > QL_EPSILON {
        let v = f(-(0.5 - 0.5 * x).ln() / c_inf) / ((1.0 - x) * c_inf);
        if v.is_finite() { v } else { 0.0 }
    } else {
        0.0
    }
}

fn integrand2<F: Fn(Real) -> Real>(c_inf: Real, f: &F, x: Real) -> Real {
    if x * c_inf > QL_EPSILON {
        let v = f(-x.ln() / c_inf) / (x * c_inf);
        if v.is_finite() { v } else { 0.0 }
    } else {
        0.0
    }
}

/// Computes the Andersen–Piterbarg upper integration cutoff $u_{\max}$
/// (`QuantLib::FourierIntegration::andersenPiterbargIntegrationLimit`).
pub fn andersen_piterbarg_integration_limit(
    c_inf: Real,
    epsilon: Real,
    v0: Real,
    t: Time,
) -> Result<Real> {
    let log_eps = epsilon.ln();
    let u_max_guess = -log_eps / c_inf;
    let u_max_step = 0.1 * u_max_guess;
    let brent = Brent::new();
    let u_max = brent.solve_with_step(
        |u| c_inf * u + u.ln() + log_eps,
        QL_EPSILON * u_max_guess,
        u_max_guess,
        u_max_step,
    )?;

    let v0_t2 = 0.5 * v0 * t;
    let u_hat_guess = (-log_eps / v0_t2).sqrt();
    if u_hat_guess.is_finite() && u_hat_guess > 0.0 {
        let brent2 = Brent::new();
        if let Ok(u_hat) = brent2.solve_with_step(
            |u| v0_t2 * u * u + u.ln() + log_eps,
            QL_EPSILON * u_hat_guess,
            u_hat_guess,
            0.001 * u_hat_guess,
        ) {
            return Ok(u_max.max(u_hat));
        }
    }
    Ok(u_max)
}

/// Log-characteristic function $\ln \Phi(z, t)$ of the Heston model in log-spot $x_t - \ln F$
/// using Andersen–Lake cancellation-free formulation (`QuantLib::AnalyticHestonEngine::lnChF`).
#[must_use]
pub fn heston_ln_chf(
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
    z: Complex64,
    t: Time,
) -> Complex64 {
    let sigma2 = sigma * sigma;
    let g = Complex64::from(kappa) + Complex64::new(z.im, -z.re) * (rho * sigma);
    let d = (g * g + (z * z + Complex64::new(-z.im, z.re)) * sigma2).sqrt();

    let mut r = g - d;
    if g.re * d.re + g.im * d.im > 0.0 {
        r = -(z * Complex64::new(z.re, z.im + 1.0) * sigma2) / (g + d);
    }

    let y = if d.re != 0.0 || d.im != 0.0 {
        expm1(-d * t) / (2.0 * d)
    } else {
        Complex64::from(-0.5 * t)
    };

    let a = (r * t - 2.0 * log1p(-r * y)) * (kappa * theta / sigma2);
    let b = z * Complex64::new(z.re, z.im + 1.0) * y / (Complex64::from(1.0) - r * y);
    a + b * v0
}

/// Normalized characteristic function $\Phi(z, t)$ of the Heston model
/// (`QuantLib::AnalyticHestonEngine::chF`), including the $\sigma \to 0$ asymptotic expansion.
#[must_use]
pub fn heston_chf(
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
    z: Complex64,
    t: Time,
) -> Complex64 {
    if sigma > 1e-6 || kappa < 1e-8 {
        heston_ln_chf(kappa, theta, sigma, rho, v0, z, t).exp()
    } else {
        let sigma2 = sigma * sigma;
        let kt = kappa * t;
        let ekt = kt.exp();
        let e2kt = (2.0 * kt).exp();
        let rho2 = rho * rho;
        let zpi = z + Complex64::new(0.0, 1.0);
        let one_minus_iz = Complex64::from(1.0) - Complex64::new(-z.im, z.re);
        let base_exp = (-(((theta - v0 + ekt * ((-1.0 + kt) * theta + v0)) * z * zpi) / ekt)
            / (2.0 * kappa))
            .exp();
        let c1 = rho
            * (2.0 * theta + kt * theta - v0 - kt * v0 + ekt * ((-2.0 + kt) * theta + v0))
            * one_minus_iz
            * z
            * z
            / (2.0 * kappa * kappa);
        let term1 = (-Complex64::from(kt)
            - ((theta - v0 + ekt * ((-1.0 + kt) * theta + v0)) * z * zpi) / (2.0 * ekt * kappa))
            .exp()
            * c1
            * sigma;
        let p = 2.0 * theta + kt * theta - v0 - kt * v0 + ekt * ((-2.0 + kt) * theta + v0);
        let term2 = (-Complex64::from(2.0 * kt)
            - ((theta - v0 + ekt * ((-1.0 + kt) * theta + v0)) * z * zpi) / (2.0 * ekt * kappa))
            .exp()
            * z
            * z
            * zpi
            * (-2.0 * rho2 * p * p * z * z * zpi
                + 2.0
                    * kappa
                    * v0
                    * (-zpi + (zpi + 4.0 * rho2 * z) * e2kt
                        - 2.0 * ekt * (2.0 * rho2 * z + kt * (zpi + rho2 * (2.0 + kt) * z)))
                + kappa
                    * theta
                    * (zpi
                        + (-5.0 * zpi - 24.0 * rho2 * z + 2.0 * kt * (zpi + 4.0 * rho2 * z))
                            * e2kt
                        + 4.0 * ekt * (zpi + 6.0 * rho2 * z + kt * (zpi + rho2 * (4.0 + kt) * z))))
            / (16.0 * kappa.powi(4))
            * sigma2;
        base_exp + term1 + term2
    }
}

/// Normalized characteristic function $\Phi(z, T)$ of a [`PiecewiseTimeDependentHestonModel`]
/// (`QuantLib::AnalyticPTDHestonEngine::chF`).
pub fn ptd_heston_chf(
    model: &PiecewiseTimeDependentHestonModel,
    z: Complex64,
    t_mat: Time,
) -> Result<Complex64> {
    Ok(ptd_heston_ln_chf(model, z, t_mat)?.exp())
}

/// Logarithm of [`ptd_heston_chf`] (`QuantLib::AnalyticPTDHestonEngine::lnChF`).
pub fn ptd_heston_ln_chf(
    model: &PiecewiseTimeDependentHestonModel,
    z: Complex64,
    t_mat: Time,
) -> Result<Complex64> {
    let time_grid = model.time_grid();
    let times = time_grid.times();
    let last_model_time = *times
        .last()
        .ok_or_else(|| QlError::InvalidArgument("time grid cannot be empty".into()))?;
    ql_require!(
        t_mat <= last_model_time,
        "maturity ({t_mat}) is too large, time grid is bounded by {last_model_time}"
    );

    let v0 = model.v0();
    let mut d_acc = Complex64::from(0.0);
    let mut c_acc = Complex64::from(0.0);
    let last_i = times.partition_point(|&t| t < t_mat);

    for i in (0..last_i).rev() {
        let begin = time_grid[i];
        let end = t_mat.min(time_grid[i + 1]);
        let tau = end - begin;
        let t = f64::midpoint(end, begin);
        let kappa = model.kappa(t);
        let sigma = model.sigma(t);
        let theta = model.theta(t);
        let rho = model.rho(t);
        let sigma2 = sigma * sigma;

        let k = Complex64::from(kappa) + Complex64::new(z.im, -z.re) * (rho * sigma);
        let d = (k * k + (z * z + Complex64::new(-z.im, z.re)) * sigma2).sqrt();
        let g = (k - d) / (k + d);
        let gt = (k - d - d_acc * sigma2) / (k + d - d_acc * sigma2);
        let exp_dt = (-d * tau).exp();

        c_acc += ((k - d) * tau - 2.0 * ((Complex64::from(1.0) - gt * exp_dt) / (1.0 - gt)).ln())
            * (kappa * theta / sigma2);
        d_acc = (k + d) / sigma2 * (g - gt * exp_dt) / (Complex64::from(1.0) - gt * exp_dt);
    }

    Ok(d_acc * v0 + c_acc)
}

/// Additive term of the characteristic-function exponent (`AnalyticHestonEngine::addOnTerm`).
pub(super) trait JumpAddOn: Send + Sync {
    fn add_on_term(&self, phi: Real, t: Time, j: Size) -> Complex64;
    fn has_add_on(&self) -> bool {
        true
    }
}

struct NoJumpAddOn;
impl JumpAddOn for NoJumpAddOn {
    fn add_on_term(&self, _phi: Real, _t: Time, _j: Size) -> Complex64 {
        Complex64::from(0.0)
    }
    fn has_add_on(&self) -> bool {
        false
    }
}

struct BatesJumpAddOn {
    nu: Real,
    delta: Real,
    lambda: Real,
}
impl JumpAddOn for BatesJumpAddOn {
    fn add_on_term(&self, phi: Real, t: Time, j: Size) -> Complex64 {
        let delta2 = 0.5 * self.delta * self.delta;
        let re = if j == 1 { 1.0 } else { 0.0 };
        let g = Complex64::new(re, phi);
        ((g * self.nu + g * g * delta2).exp()
            - Complex64::from(1.0)
            - g * ((self.nu + delta2).exp() - 1.0))
            * (t * self.lambda)
    }
}

struct BatesDetJumpAddOn {
    base: BatesJumpAddOn,
    kappa_lambda: Real,
    theta_lambda: Real,
}
impl JumpAddOn for BatesDetJumpAddOn {
    fn add_on_term(&self, phi: Real, t: Time, j: Size) -> Complex64 {
        let l = self.base.add_on_term(phi, t, j);
        let lambda = self.base.lambda;
        let kl = self.kappa_lambda;
        let tl = self.theta_lambda;
        let exp_klt = (-kl * t).exp();
        l * ((kl * t - 1.0 + exp_klt) * tl / (kl * t * lambda) + (1.0 - exp_klt) / (kl * t))
    }
}

struct BatesDoubleExpAddOn {
    p: Real,
    nu_down: Real,
    nu_up: Real,
    lambda: Real,
}
impl JumpAddOn for BatesDoubleExpAddOn {
    fn add_on_term(&self, phi: Real, t: Time, j: Size) -> Complex64 {
        let q = 1.0 - self.p;
        let re = if j == 1 { 1.0 } else { 0.0 };
        let g = Complex64::new(re, phi);
        (Complex64::from(self.p) / (Complex64::from(1.0) - g * self.nu_up)
            + Complex64::from(q) / (Complex64::from(1.0) + g * self.nu_down)
            - Complex64::from(1.0)
            - g * (self.p / (1.0 - self.nu_up) + q / (1.0 + self.nu_down) - 1.0))
            * (t * self.lambda)
    }
}

struct BatesDoubleExpDetJumpAddOn {
    base: BatesDoubleExpAddOn,
    kappa_lambda: Real,
    theta_lambda: Real,
}
impl JumpAddOn for BatesDoubleExpDetJumpAddOn {
    fn add_on_term(&self, phi: Real, t: Time, j: Size) -> Complex64 {
        let l = self.base.add_on_term(phi, t, j);
        let lambda = self.base.lambda;
        let kl = self.kappa_lambda;
        let tl = self.theta_lambda;
        let exp_klt = (-kl * t).exp();
        l * ((kl * t - 1.0 + exp_klt) * tl / (kl * t * lambda) + (1.0 - exp_klt) / (kl * t))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "core Gatheral/BranchCorrection integrand matching QuantLib::AnalyticHestonEngine::Fj_Helper"
)]
fn eval_fj(
    kappa: Real,
    theta: Real,
    sigma: Real,
    v0: Real,
    rho: Real,
    dd_minus_sx: Real,
    term: Time,
    j: Size,
    cpx_log: ComplexLogFormula,
    add_on: &dyn JumpAddOn,
    branch_state: &Cell<(i32, Real)>,
    phi: Real,
) -> Real {
    let sigma2 = sigma * sigma;
    let rsigma = rho * sigma;
    let t0 = kappa - if j == 1 { rsigma } else { 0.0 };
    let rpsig = rsigma * phi;
    let t1 = Complex64::new(t0, -rpsig);
    let d =
        (t1 * t1 - Complex64::new(-phi, if j == 1 { 1.0 } else { -1.0 }) * (sigma2 * phi)).sqrt();
    let ex = (-d * term).exp();
    let add = add_on.add_on_term(phi, term, j);

    match cpx_log {
        ComplexLogFormula::Gatheral => {
            if phi != 0.0 {
                if sigma > 1e-5 {
                    let p = (t1 - d) / (t1 + d);
                    let g = ((Complex64::from(1.0) - p * ex) / (Complex64::from(1.0) - p)).ln();
                    ((t1 - d) * (Complex64::from(1.0) - ex)
                        / ((Complex64::from(1.0) - ex * p) * sigma2)
                        * v0
                        + ((t1 - d) * term - 2.0 * g) * (kappa * theta / sigma2)
                        + Complex64::new(0.0, phi * dd_minus_sx)
                        + add)
                        .exp()
                        .im
                        / phi
                } else {
                    let td =
                        Complex64::new(-phi, if j == 1 { 1.0 } else { -1.0 }) * phi / (2.0 * t1);
                    let p = td * sigma2 / (t1 + d);
                    let g = p * (Complex64::from(1.0) - ex);
                    (td * (Complex64::from(1.0) - ex) / (Complex64::from(1.0) - p * ex) * v0
                        + (td * term - 2.0 * g / sigma2) * (kappa * theta)
                        + Complex64::new(0.0, phi * dd_minus_sx)
                        + add)
                        .exp()
                        .im
                        / phi
                }
            } else if j == 1 {
                let kmr = rsigma - kappa;
                if kmr.abs() > 1e-7 {
                    dd_minus_sx
                        + ((kmr * term).exp() * kappa * theta - kappa * theta * (kmr * term + 1.0))
                            / (2.0 * kmr * kmr)
                        - v0 * (1.0 - (kmr * term).exp()) / (2.0 * kmr)
                } else {
                    dd_minus_sx + 0.25 * kappa * theta * term * term + 0.5 * v0 * term
                }
            } else {
                dd_minus_sx
                    - ((-kappa * term).exp() * kappa * theta + kappa * theta * (kappa * term - 1.0))
                        / (2.0 * kappa * kappa)
                    - v0 * (1.0 - (-kappa * term).exp()) / (2.0 * kappa)
            }
        }
        ComplexLogFormula::BranchCorrection => {
            if phi == 0.0 {
                return dd_minus_sx;
            }
            let p = (t1 + d) / (t1 - d);
            let e = p.ln() + d * term;
            let mut g = if (-e.re).exp() > QL_EPSILON {
                ((Complex64::from(1.0) - p / ex) / (Complex64::from(1.0) - p)).ln()
            } else {
                let raw = d * term + (p / (p - Complex64::from(1.0))).ln();
                let mut im = raw.im % (2.0 * M_PI);
                if im > M_PI {
                    im -= 2.0 * M_PI;
                } else if im <= -M_PI {
                    im += 2.0 * M_PI;
                }
                Complex64::new(raw.re, im)
            };
            let (mut b, g_km1) = branch_state.get();
            let tmp = g.im - g_km1;
            if tmp <= -M_PI {
                b += 1;
            } else if tmp > M_PI {
                b -= 1;
            }
            branch_state.set((b, g.im));
            g += Complex64::new(0.0, 2.0 * Real::from(b) * M_PI);
            ((t1 + d) * (ex - Complex64::from(1.0)) / ((ex - p) * sigma2) * v0
                + ((t1 + d) * term - 2.0 * g) * (kappa * theta / sigma2)
                + Complex64::new(0.0, phi * dd_minus_sx)
                + add)
                .exp()
                .im
                / phi
        }
        _ => Real::NAN,
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "core Heston/Bates pricing kernel matching QuantLib::AnalyticHestonEngine::priceVanillaPayoff"
)]
pub(super) fn price_heston_vanilla(
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
    spot: Real,
    dr: Real,
    dq: Real,
    strike: Real,
    term: Time,
    option_type: OptionType,
    cpx_log: ComplexLogFormula,
    integration: &FourierIntegration,
    andersen_piterbarg_epsilon: Real,
    alpha: Real,
    add_on: &dyn JumpAddOn,
) -> Result<Real> {
    ql_require!(spot > 0.0, "negative or null underlying ({spot}) given");
    let fwd = spot * dq / dr;
    let df = spot / fwd;
    let dd = dr / df;
    let dd_minus_sx = (spot / df).ln() - strike.ln();

    match cpx_log {
        ComplexLogFormula::Gatheral | ComplexLogFormula::BranchCorrection => {
            let c_inf = 0.2_f64.min(0.0001_f64.max((1.0 - rho * rho).sqrt() / sigma))
                * (v0 + kappa * theta * term);
            let b1 = Cell::new((0, 0.0));
            let p1 = integration.calculate(
                c_inf,
                |phi| {
                    eval_fj(
                        kappa,
                        theta,
                        sigma,
                        v0,
                        rho,
                        dd_minus_sx,
                        term,
                        1,
                        cpx_log,
                        add_on,
                        &b1,
                        phi,
                    )
                },
                None,
            )? / M_PI;
            let b2 = Cell::new((0, 0.0));
            let p2 = integration.calculate(
                c_inf,
                |phi| {
                    eval_fj(
                        kappa,
                        theta,
                        sigma,
                        v0,
                        rho,
                        dd_minus_sx,
                        term,
                        2,
                        cpx_log,
                        add_on,
                        &b2,
                        phi,
                    )
                },
                None,
            )? / M_PI;
            Ok(match option_type {
                OptionType::Call => spot * dd * (p1 + 0.5) - strike * dr * (p2 + 0.5),
                OptionType::Put => spot * dd * (p1 - 0.5) - strike * dr * (p2 - 0.5),
            })
        }
        ComplexLogFormula::AndersenPiterbarg
        | ComplexLogFormula::AndersenPiterbargOptCV
        | ComplexLogFormula::AsymptoticChF
        | ComplexLogFormula::AngledContour
        | ComplexLogFormula::AngledContourNoCV
        | ComplexLogFormula::OptimalCV => {
            ql_require!(
                !add_on.has_add_on(),
                "Andersen-Piterbarg control variate only supports pure Heston without jumps"
            );
            let c_inf = (1.0 - rho * rho).sqrt() * (v0 + kappa * theta * term) / sigma;
            let epsilon = andersen_piterbarg_epsilon * M_PI / ((strike * fwd).sqrt() * dr);
            let max_bound = if matches!(
                integration,
                FourierIntegration::GaussLobatto { .. }
                    | FourierIntegration::GaussKronrod { .. }
                    | FourierIntegration::Simpson { .. }
                    | FourierIntegration::Trapezoid { .. }
                    | FourierIntegration::DiscreteTrapezoid(_)
                    | FourierIntegration::DiscreteSimpson(_)
            ) {
                Some(andersen_piterbarg_integration_limit(
                    c_inf, epsilon, v0, term,
                )?)
            } else {
                None
            };

            let helper = HestonControlVariate::new(
                HestonParameters {
                    kappa,
                    theta,
                    sigma,
                    rho,
                    v0,
                },
                term,
                fwd,
                strike,
                cpx_log,
                alpha,
            )?;
            let scaling_factor = if cpx_log == ComplexLogFormula::OptimalCV {
                1.0
            } else {
                helper.scaling()
            };

            let cv_value = helper.value()?;
            let h_cv = fwd / M_PI
                * integration.calculate_scaled(
                    c_inf,
                    |u| helper.integrand(u),
                    max_bound,
                    scaling_factor,
                )?;

            Ok(match option_type {
                OptionType::Call => (cv_value + h_cv) * dr,
                OptionType::Put => (cv_value + h_cv - (fwd - strike)) * dr,
            })
        }
    }
}

/// Analytic / Fourier Heston vanilla option pricer (`QuantLib::AnalyticHestonEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticHestonPricer {
    model: Arc<RwLock<HestonModel>>,
    cpx_log: ComplexLogFormula,
    integration: FourierIntegration,
    andersen_piterbarg_epsilon: Real,
    alpha: Real,
}

impl AnalyticHestonPricer {
    /// Creates an `AnalyticHestonPricer` with `OptimalCV` and 144-point Gauss–Laguerre quadrature.
    pub fn new(model: Arc<RwLock<HestonModel>>) -> Self {
        Self {
            model,
            cpx_log: ComplexLogFormula::OptimalCV,
            integration: FourierIntegration::GaussLaguerre(144),
            andersen_piterbarg_epsilon: 1e-25,
            alpha: -0.5,
        }
    }

    /// Creates an `AnalyticHestonPricer` with Gauss–Laguerre quadrature of `integration_order`.
    pub fn with_laguerre(model: Arc<RwLock<HestonModel>>, integration_order: Size) -> Self {
        Self {
            model,
            cpx_log: ComplexLogFormula::OptimalCV,
            integration: FourierIntegration::GaussLaguerre(integration_order),
            andersen_piterbarg_epsilon: 1e-25,
            alpha: -0.5,
        }
    }

    /// Creates an `AnalyticHestonPricer` with adaptive Gauss–Lobatto quadrature.
    pub fn with_gauss_lobatto(
        model: Arc<RwLock<HestonModel>>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            model,
            cpx_log: ComplexLogFormula::OptimalCV,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
            andersen_piterbarg_epsilon: 1e-40,
            alpha: -0.5,
        }
    }

    /// Creates an `AnalyticHestonPricer` with explicit formula and integration algorithm.
    pub fn with_formula(
        model: Arc<RwLock<HestonModel>>,
        cpx_log: ComplexLogFormula,
        integration: FourierIntegration,
        andersen_piterbarg_epsilon: Real,
        alpha: Real,
    ) -> Result<Self> {
        ql_require!(
            cpx_log != ComplexLogFormula::BranchCorrection
                || !integration.is_adaptive_integration(),
            "BranchCorrection does not work with adaptive integration methods"
        );
        Ok(Self {
            model,
            cpx_log,
            integration,
            andersen_piterbarg_epsilon,
            alpha,
        })
    }

    /// Evaluates the normalized characteristic function $\Phi(z, t)$ of the underlying model.
    pub fn chf(&self, z: Complex64, t: Time) -> Result<Complex64> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Ok(heston_chf(
            g.kappa(),
            g.theta(),
            g.sigma(),
            g.rho(),
            g.v0(),
            z,
            t,
        ))
    }
}

impl HestonOptionPricer for AnalyticHestonPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let p = g.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        let spot = p.s0().value()?;
        price_heston_vanilla(
            g.kappa(),
            g.theta(),
            g.sigma(),
            g.rho(),
            g.v0(),
            spot,
            dr,
            dq,
            strike,
            tau,
            option_type,
            self.cpx_log,
            &self.integration,
            self.andersen_piterbarg_epsilon,
            self.alpha,
            &NoJumpAddOn,
        )
    }
}

/// Analytic Bates jump-diffusion option pricer (`QuantLib::BatesEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticBatesPricer {
    model: Arc<RwLock<BatesModel>>,
    integration: FourierIntegration,
}

impl AnalyticBatesPricer {
    /// Creates an `AnalyticBatesPricer` with Gauss–Laguerre quadrature of `integration_order` (default 144).
    pub fn new(model: Arc<RwLock<BatesModel>>, integration_order: Size) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLaguerre(integration_order),
        }
    }

    /// Creates an `AnalyticBatesPricer` with adaptive Gauss–Lobatto quadrature.
    pub fn with_gauss_lobatto(
        model: Arc<RwLock<BatesModel>>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
        }
    }
}

impl HestonOptionPricer for AnalyticBatesPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let p = g.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        let spot = p.s0().value()?;
        let add_on = BatesJumpAddOn {
            nu: g.nu(),
            delta: g.delta(),
            lambda: g.lambda(),
        };
        price_heston_vanilla(
            g.kappa(),
            g.theta(),
            g.sigma(),
            g.rho(),
            g.v0(),
            spot,
            dr,
            dq,
            strike,
            tau,
            option_type,
            ComplexLogFormula::Gatheral,
            &self.integration,
            1e-25,
            -0.5,
            &add_on,
        )
    }
}

/// Analytic Bates model pricer with deterministic jump intensity (`QuantLib::BatesDetJumpEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticBatesDetJumpPricer {
    model: Arc<RwLock<BatesDetJumpModel>>,
    integration: FourierIntegration,
}

impl AnalyticBatesDetJumpPricer {
    /// Creates an `AnalyticBatesDetJumpPricer` with Gauss–Laguerre quadrature of `integration_order`.
    pub fn new(model: Arc<RwLock<BatesDetJumpModel>>, integration_order: Size) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLaguerre(integration_order),
        }
    }

    /// Creates an `AnalyticBatesDetJumpPricer` with adaptive Gauss–Lobatto quadrature.
    pub fn with_gauss_lobatto(
        model: Arc<RwLock<BatesDetJumpModel>>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
        }
    }
}

impl HestonOptionPricer for AnalyticBatesDetJumpPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.bates().process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let b = g.bates();
        let p = b.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        let spot = p.s0().value()?;
        let add_on = BatesDetJumpAddOn {
            base: BatesJumpAddOn {
                nu: b.nu(),
                delta: b.delta(),
                lambda: b.lambda(),
            },
            kappa_lambda: g.kappa_lambda(),
            theta_lambda: g.theta_lambda(),
        };
        price_heston_vanilla(
            b.kappa(),
            b.theta(),
            b.sigma(),
            b.rho(),
            b.v0(),
            spot,
            dr,
            dq,
            strike,
            tau,
            option_type,
            ComplexLogFormula::Gatheral,
            &self.integration,
            1e-25,
            -0.5,
            &add_on,
        )
    }
}

/// Analytic Bates double-exponential jump option pricer (`QuantLib::BatesDoubleExpEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticBatesDoubleExpPricer {
    model: Arc<RwLock<BatesDoubleExpModel>>,
    integration: FourierIntegration,
}

impl AnalyticBatesDoubleExpPricer {
    /// Creates an `AnalyticBatesDoubleExpPricer` with Gauss–Laguerre quadrature of `integration_order`.
    pub fn new(model: Arc<RwLock<BatesDoubleExpModel>>, integration_order: Size) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLaguerre(integration_order),
        }
    }

    /// Creates an `AnalyticBatesDoubleExpPricer` with adaptive Gauss–Lobatto quadrature.
    pub fn with_gauss_lobatto(
        model: Arc<RwLock<BatesDoubleExpModel>>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
        }
    }
}

impl HestonOptionPricer for AnalyticBatesDoubleExpPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let p = g.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        let spot = p.s0().value()?;
        let add_on = BatesDoubleExpAddOn {
            p: g.p(),
            nu_down: g.nu_down(),
            nu_up: g.nu_up(),
            lambda: g.lambda(),
        };
        price_heston_vanilla(
            g.kappa(),
            g.theta(),
            g.sigma(),
            g.rho(),
            g.v0(),
            spot,
            dr,
            dq,
            strike,
            tau,
            option_type,
            ComplexLogFormula::Gatheral,
            &self.integration,
            1e-25,
            -0.5,
            &add_on,
        )
    }
}

/// Analytic Bates double-exponential deterministic jump-intensity pricer
/// (`QuantLib::BatesDoubleExpDetJumpEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticBatesDoubleExpDetJumpPricer {
    model: Arc<RwLock<BatesDoubleExpDetJumpModel>>,
    integration: FourierIntegration,
}

impl AnalyticBatesDoubleExpDetJumpPricer {
    /// Creates an `AnalyticBatesDoubleExpDetJumpPricer` with Gauss–Laguerre quadrature of `integration_order`.
    pub fn new(model: Arc<RwLock<BatesDoubleExpDetJumpModel>>, integration_order: Size) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLaguerre(integration_order),
        }
    }

    /// Creates an `AnalyticBatesDoubleExpDetJumpPricer` with adaptive Gauss–Lobatto quadrature.
    pub fn with_gauss_lobatto(
        model: Arc<RwLock<BatesDoubleExpDetJumpModel>>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
        }
    }
}

impl HestonOptionPricer for AnalyticBatesDoubleExpDetJumpPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.double_exp().process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let d = g.double_exp();
        let p = d.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        let spot = p.s0().value()?;
        let add_on = BatesDoubleExpDetJumpAddOn {
            base: BatesDoubleExpAddOn {
                p: d.p(),
                nu_down: d.nu_down(),
                nu_up: d.nu_up(),
                lambda: d.lambda(),
            },
            kappa_lambda: g.kappa_lambda(),
            theta_lambda: g.theta_lambda(),
        };
        price_heston_vanilla(
            d.kappa(),
            d.theta(),
            d.sigma(),
            d.rho(),
            d.v0(),
            spot,
            dr,
            dq,
            strike,
            tau,
            option_type,
            ComplexLogFormula::Gatheral,
            &self.integration,
            1e-25,
            -0.5,
            &add_on,
        )
    }
}

/// Analytic piecewise time-dependent Heston option pricer (`QuantLib::AnalyticPTDHestonEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticPtdHestonPricer {
    model: Arc<RwLock<PiecewiseTimeDependentHestonModel>>,
    cpx_log: ComplexLogFormula,
    integration: FourierIntegration,
    andersen_piterbarg_epsilon: Real,
}

impl AnalyticPtdHestonPricer {
    /// Creates an `AnalyticPtdHestonPricer` with `Gatheral` and Gauss–Laguerre quadrature.
    pub fn new(
        model: Arc<RwLock<PiecewiseTimeDependentHestonModel>>,
        integration_order: Size,
    ) -> Self {
        Self {
            model,
            cpx_log: ComplexLogFormula::Gatheral,
            integration: FourierIntegration::GaussLaguerre(integration_order),
            andersen_piterbarg_epsilon: 1e-25,
        }
    }

    /// Creates an `AnalyticPtdHestonPricer` with Andersen–Piterbarg control variate.
    pub fn with_andersen_piterbarg(
        model: Arc<RwLock<PiecewiseTimeDependentHestonModel>>,
        integration: FourierIntegration,
        andersen_piterbarg_epsilon: Real,
    ) -> Self {
        Self {
            model,
            cpx_log: ComplexLogFormula::AndersenPiterbarg,
            integration,
            andersen_piterbarg_epsilon,
        }
    }
}

impl HestonOptionPricer for AnalyticPtdHestonPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.risk_free_rate())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib::AnalyticPTDHestonEngine::calculate across pricing formulas"
    )]
    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let time_grid = g.time_grid();
        let times = time_grid.times();
        let n_seg = time_grid.len().saturating_sub(1);
        ql_require!(n_seg >= 1, "at least two model points needed");
        let last_time = *times
            .last()
            .ok_or_else(|| QlError::InvalidArgument("time grid cannot be empty".into()))?;
        ql_require!(
            tau <= last_time + QL_EPSILON,
            "maturity ({tau}) exceeds time grid ({last_time})"
        );
        let term = tau.min(last_time);
        let v0 = g.v0();
        let spot = g.s0()?;
        ql_require!(spot > 0.0, "negative or null underlying ({spot}) given");

        let dr = g.risk_free_rate().discount_time(term, false)?;
        let dq = g.dividend_yield().discount_time(term, false)?;

        let mut r_seg = Vec::with_capacity(n_seg);
        let mut q_seg = Vec::with_capacity(n_seg);
        let mut kappa_avg = 0.0;
        let mut theta_avg = 0.0;
        let mut sigma_avg = 0.0;
        let mut rho_avg = 0.0;
        for i in 0..n_seg {
            let begin = term.min(time_grid[i]);
            let end = term.min(time_grid[i + 1]);
            r_seg.push(
                g.risk_free_rate()
                    .forward_rate_time(
                        begin,
                        end,
                        Compounding::Continuous,
                        Frequency::NoFrequency,
                        false,
                    )?
                    .rate(),
            );
            q_seg.push(
                g.dividend_yield()
                    .forward_rate_time(
                        begin,
                        end,
                        Compounding::Continuous,
                        Frequency::NoFrequency,
                        false,
                    )?
                    .rate(),
            );
            let t_mid = f64::midpoint(time_grid[i], time_grid[i + 1]);
            kappa_avg += g.kappa(t_mid);
            theta_avg += g.theta(t_mid);
            sigma_avg += g.sigma(t_mid);
            rho_avg += g.rho(t_mid);
        }
        let nf = n_seg as Real;
        kappa_avg /= nf;
        theta_avg /= nf;
        sigma_avg /= nf;
        rho_avg /= nf;

        let x = spot.ln();
        let sx = strike.ln();

        match self.cpx_log {
            ComplexLogFormula::Gatheral => {
                let c_inf = 0.2_f64
                    .min(0.0001_f64.max((1.0 - rho_avg * rho_avg).sqrt() / sigma_avg))
                    * (v0 + kappa_avg * theta_avg * term);
                let eval_fj_ptd = |phi_in: Real, j: Size| -> Real {
                    let phi = phi_in.max(Real::from(f32::EPSILON));
                    let mut d_acc = Complex64::from(0.0);
                    let mut c_acc = Complex64::from(0.0);
                    for i in (1..time_grid.len()).rev() {
                        let begin = time_grid[i - 1];
                        if begin < term {
                            let end = term.min(time_grid[i]);
                            let tau_seg = end - begin;
                            let t_mid = f64::midpoint(end, begin);
                            let rho = g.rho(t_mid);
                            let sigma = g.sigma(t_mid);
                            let kappa = g.kappa(t_mid);
                            let theta = g.theta(t_mid);
                            let sigma2 = sigma * sigma;
                            let t0 = kappa - if j == 1 { rho * sigma } else { 0.0 };
                            let t1 = Complex64::new(t0, -rho * sigma * phi);
                            let d = (t1 * t1
                                - Complex64::new(-phi, if j == 1 { 1.0 } else { -1.0 })
                                    * (sigma2 * phi))
                                .sqrt();
                            let g_fac = (t1 - d) / (t1 + d);
                            let gt = (t1 - d - d_acc * sigma2) / (t1 + d - d_acc * sigma2);
                            let exp_dt = (-d * tau_seg).exp();
                            d_acc = (t1 + d) / sigma2 * (g_fac - gt * exp_dt)
                                / (Complex64::from(1.0) - gt * exp_dt);
                            let lng = ((Complex64::from(1.0) - gt * exp_dt)
                                / (Complex64::from(1.0) - gt))
                                .ln();
                            c_acc += ((t1 - d) * tau_seg - 2.0 * lng) * (kappa * theta / sigma2)
                                + Complex64::new(
                                    0.0,
                                    phi * (r_seg[i - 1] - q_seg[i - 1]) * tau_seg,
                                );
                        }
                    }
                    (d_acc * v0 + c_acc + Complex64::new(0.0, phi * (x - sx)))
                        .exp()
                        .im
                        / phi
                };

                let p1 = self
                    .integration
                    .calculate(c_inf, |phi| eval_fj_ptd(phi, 1), None)?
                    / M_PI;
                let p2 = self
                    .integration
                    .calculate(c_inf, |phi| eval_fj_ptd(phi, 2), None)?
                    / M_PI;
                Ok(match option_type {
                    OptionType::Call => spot * dq * (p1 + 0.5) - strike * dr * (p2 + 0.5),
                    OptionType::Put => spot * dq * (p1 - 0.5) - strike * dr * (p2 - 0.5),
                })
            }
            ComplexLogFormula::AndersenPiterbarg => {
                let t05 = 0.5 * time_grid[1];
                let d_u_inf = -Complex64::new((1.0 - g.rho(t05) * g.rho(t05)).sqrt(), g.rho(t05))
                    / g.sigma(t05);
                let last_i = time_grid.times().partition_point(|&t| t < term);
                let mut c_u_inf = Complex64::from(0.0);
                for i in 0..last_i {
                    let begin = time_grid[i];
                    let end = term.min(time_grid[i + 1]);
                    let tau_seg = end - begin;
                    let t_mid = f64::midpoint(end, begin);
                    let kappa = g.kappa(t_mid);
                    let theta = g.theta(t_mid);
                    let sigma = g.sigma(t_mid);
                    let rho = g.rho(t_mid);
                    c_u_inf += -Complex64::new((1.0 - rho * rho).sqrt(), rho)
                        * (kappa * theta * tau_seg / sigma);
                }
                let ratio = dr / dq;
                let fwd = spot / ratio;
                let epsilon = self.andersen_piterbarg_epsilon * M_PI / ((strike * fwd).sqrt() * dr);
                let c_inf = -(c_u_inf + d_u_inf * v0).re;
                let max_bound = if matches!(
                    self.integration,
                    FourierIntegration::GaussLobatto { .. }
                        | FourierIntegration::GaussKronrod { .. }
                        | FourierIntegration::Simpson { .. }
                        | FourierIntegration::Trapezoid { .. }
                        | FourierIntegration::DiscreteTrapezoid(_)
                        | FourierIntegration::DiscreteSimpson(_)
                ) {
                    Some(andersen_piterbarg_integration_limit(
                        c_inf, epsilon, v0, term,
                    )?)
                } else {
                    None
                };
                let v_avg = (1.0 - (-kappa_avg * term).exp()) * (v0 - theta_avg)
                    / (kappa_avg * term)
                    + theta_avg;
                let bs_price = black_formula(
                    OptionType::Call,
                    strike,
                    fwd,
                    (v_avg * term).sqrt(),
                    dr,
                    0.0,
                )?;
                let dd = x - ratio.ln();
                let h_cv = self.integration.calculate(
                    c_inf,
                    |u| {
                        let z = Complex64::new(u, -0.5);
                        let phi_bs =
                            (-0.5 * v_avg * term * (z * z + Complex64::new(-z.im, z.re))).exp();
                        let chf = ptd_heston_chf(&g, z, term).unwrap_or(Complex64::from(0.0));
                        (Complex64::new(0.0, u * (dd - sx)).exp() * (phi_bs - chf) / (u * u + 0.25))
                            .re
                    },
                    max_bound,
                )? * (strike * fwd).sqrt()
                    * dr
                    / M_PI;
                Ok(match option_type {
                    OptionType::Call => bs_price + h_cv,
                    OptionType::Put => bs_price + h_cv - dr * (fwd - strike),
                })
            }
            _ => Err(QlError::InvalidArgument(
                "unsupported ComplexLogFormula for AnalyticPtdHestonPricer".into(),
            )),
        }
    }
}

/// Fang–Oosterlee COS Fourier cosine expansion Heston pricer (`QuantLib::COSHestonEngine`).
#[derive(Clone, Debug)]
pub struct CosHestonPricer {
    model: Arc<RwLock<HestonModel>>,
    l: Real,
    n: Size,
}

impl CosHestonPricer {
    /// Creates a `CosHestonPricer` with truncation width `l` (default 16) and `n` terms (default 64).
    pub const fn new(model: Arc<RwLock<HestonModel>>, l: Real, n: Size) -> Self {
        Self { model, l, n }
    }

    /// First cumulant $c_1(t)$ of $\ln(S_t / F_t)$.
    pub fn c1(&self, t: Time) -> Real {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let kappa = g.kappa();
        let theta = g.theta();
        let v0 = g.v0();
        let ekt = (kappa * t).exp();
        (-theta + ekt * (theta - kappa * t * theta - v0) + v0) / (2.0 * ekt * kappa)
    }

    /// Second cumulant $c_2(t)$ (variance).
    pub fn c2(&self, t: Time) -> Real {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let kappa = g.kappa();
        let theta = g.theta();
        let sigma = g.sigma();
        let rho = g.rho();
        let v0 = g.v0();
        let sigma2 = sigma * sigma;
        let kappa2 = kappa * kappa;
        let kappa3 = kappa2 * kappa;
        (sigma2 * (theta - 2.0 * v0)
            + (2.0 * kappa * t).exp()
                * (8.0 * kappa3 * t * theta
                    - 8.0 * kappa2 * (theta + rho * sigma * t * theta - v0)
                    + sigma2 * (-5.0 * theta + 2.0 * v0)
                    + 2.0
                        * kappa
                        * sigma
                        * (8.0 * rho * theta + sigma * t * theta - 4.0 * rho * v0))
            + 4.0
                * (kappa * t).exp()
                * (sigma2 * theta - 2.0 * kappa2 * (-1.0 + rho * sigma * t) * (theta - v0)
                    + kappa * sigma * (sigma * t * (theta - v0) + 2.0 * rho * (-2.0 * theta + v0))))
            / (8.0 * (2.0 * kappa * t).exp() * kappa3)
    }

    /// Third cumulant $c_3(t)$.
    pub fn c3(&self, t: Time) -> Real {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let kappa = g.kappa();
        let theta = g.theta();
        let sigma = g.sigma();
        let rho = g.rho();
        let v0 = g.v0();
        let sigma2 = sigma * sigma;
        let sigma3 = sigma2 * sigma;
        let kappa2 = kappa * kappa;
        let kappa3 = kappa2 * kappa;
        let kappa4 = kappa3 * kappa;
        let rho2 = rho * rho;
        -(sigma
            * (sigma3 * (theta - 3.0 * v0)
                + (3.0 * kappa * t).exp()
                    * (2.0
                        * (-11.0 * sigma3 - 24.0 * kappa4 * rho * t
                            + 3.0 * kappa * sigma2 * (20.0 * rho + sigma * t)
                            - 6.0 * kappa2 * sigma * (5.0 + 3.0 * rho * (4.0 * rho + sigma * t))
                            + 12.0 * kappa3 * (sigma * t + 2.0 * rho * (2.0 + rho * sigma * t)))
                        * theta
                        - 6.0
                            * (2.0 * kappa * rho - sigma)
                            * (4.0 * kappa2 - 4.0 * kappa * rho * sigma + sigma2)
                            * v0)
                + 6.0
                    * (kappa * t).exp()
                    * sigma
                    * (-2.0 * kappa2 * (-1.0 + rho * sigma * t) * (theta - 2.0 * v0)
                        + sigma2 * (theta - v0)
                        + kappa
                            * sigma
                            * (-4.0 * rho * theta + sigma * t * theta + 6.0 * rho * v0
                                - 2.0 * sigma * t * v0))
                + 3.0
                    * (2.0 * kappa * t).exp()
                    * (2.0
                        * kappa
                        * sigma2
                        * (-16.0 * rho * theta + sigma * t * (3.0 * theta - v0))
                        + 8.0 * kappa4 * rho * t * (-2.0 + rho * sigma * t) * (theta - v0)
                        + sigma3 * (5.0 * theta + v0)
                        + 8.0
                            * kappa3
                            * (-(rho * (4.0 + sigma2 * t * t) * theta)
                                + 2.0 * sigma * t * (theta - v0)
                                + 2.0 * rho2 * sigma * t * (2.0 * theta - v0)
                                + rho * (2.0 + sigma2 * t * t) * v0)
                        + 2.0
                            * kappa2
                            * sigma
                            * ((8.0 + 24.0 * rho2 - 16.0 * rho * sigma * t + sigma2 * t * t)
                                * theta
                                - (8.0 * rho2 - 8.0 * rho * sigma * t + sigma2 * t * t) * v0))))
            / (16.0 * (3.0 * kappa * t).exp() * kappa * kappa4)
    }

    /// Fourth cumulant $c_4(t)$.
    #[expect(
        clippy::too_many_lines,
        reason = "closed-form symbolic cumulant matching QuantLib::COSHestonEngine::c4"
    )]
    pub fn c4(&self, t: Time) -> Real {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let kappa = g.kappa();
        let theta = g.theta();
        let sigma = g.sigma();
        let rho = g.rho();
        let v0 = g.v0();
        let sigma2 = sigma * sigma;
        let sigma3 = sigma2 * sigma;
        let sigma4 = sigma2 * sigma2;
        let kappa2 = kappa * kappa;
        let kappa3 = kappa2 * kappa;
        let kappa4 = kappa2 * kappa2;
        let kappa5 = kappa2 * kappa3;
        let kappa6 = kappa3 * kappa3;
        let kappa7 = kappa4 * kappa3;
        let rho2 = rho * rho;
        let rho3 = rho2 * rho;
        let t2 = t * t;
        let t3 = t2 * t;

        (sigma2
            * (3.0 * sigma4 * (theta - 4.0 * v0)
                + 3.0
                    * (4.0 * kappa * t).exp()
                    * ((-93.0 * sigma4
                        + 64.0 * kappa5 * (t + 4.0 * rho2 * t)
                        + 4.0 * kappa * sigma3 * (176.0 * rho + 5.0 * sigma * t)
                        - 32.0 * kappa2 * sigma2 * (11.0 + 50.0 * rho2 + 5.0 * rho * sigma * t)
                        + 32.0
                            * kappa3
                            * sigma
                            * (3.0 * sigma * t
                                + 4.0 * rho * (10.0 + 8.0 * rho2 + 3.0 * rho * sigma * t))
                        - 32.0
                            * kappa4
                            * (5.0 + 4.0 * rho * (6.0 * rho + (3.0 + 2.0 * rho2) * sigma * t)))
                        * theta
                        + 4.0
                            * (4.0 * kappa2 - 4.0 * kappa * rho * sigma + sigma2)
                            * (4.0 * kappa2 * (1.0 + 4.0 * rho2) - 20.0 * kappa * rho * sigma
                                + 5.0 * sigma2)
                            * v0)
                + 24.0
                    * (kappa * t).exp()
                    * sigma2
                    * (-2.0 * kappa2 * (-1.0 + rho * sigma * t) * (theta - 3.0 * v0)
                        + sigma2 * (theta - 2.0 * v0)
                        + kappa
                            * sigma
                            * (-4.0 * rho * theta + sigma * t * theta + 10.0 * rho * v0
                                - 3.0 * sigma * t * v0))
                + 12.0
                    * (2.0 * kappa * t).exp()
                    * (sigma4 * (7.0 * theta - 4.0 * v0)
                        + 8.0
                            * kappa4
                            * (1.0 + 2.0 * rho * sigma * t * (-2.0 + rho * sigma * t))
                            * (theta - 2.0 * v0)
                        + 2.0
                            * kappa
                            * sigma3
                            * (-24.0 * rho * theta + 5.0 * sigma * t * theta + 20.0 * rho * v0
                                - 6.0 * sigma * t * v0)
                        + 4.0
                            * kappa2
                            * sigma2
                            * ((6.0 + 20.0 * rho2 - 14.0 * rho * sigma * t + sigma2 * t2)
                                * theta
                                - 2.0
                                    * (3.0 + 12.0 * rho2 - 10.0 * rho * sigma * t + sigma2 * t2)
                                    * v0)
                        + 8.0
                            * kappa3
                            * sigma
                            * ((3.0 * sigma * t
                                + 2.0 * rho * (-4.0 + sigma * t * (4.0 * rho - sigma * t)))
                                * theta
                                + 2.0
                                    * (-3.0 * sigma * t
                                        + 2.0
                                            * rho
                                            * (3.0 + sigma * t * (-3.0 * rho + sigma * t)))
                                    * v0))
                - 8.0
                    * (3.0 * kappa * t).exp()
                    * (16.0 * kappa6 * rho2 * t2 * (-3.0 + rho * sigma * t) * (theta - v0)
                        - 3.0 * sigma4 * (7.0 * theta + 2.0 * v0)
                        + 2.0
                            * kappa3
                            * sigma
                            * ((192.0 * (rho + rho3) - 6.0 * (9.0 + 40.0 * rho2) * sigma * t
                                + 42.0 * rho * sigma2 * t2
                                - sigma3 * t3)
                                * theta
                                + (-48.0 * rho3 + 18.0 * (1.0 + 4.0 * rho2) * sigma * t
                                    - 24.0 * rho * sigma2 * t2
                                    + sigma3 * t3)
                                    * v0)
                        + 12.0
                            * kappa4
                            * ((-4.0 - 24.0 * rho2 + 8.0 * rho * (4.0 + 3.0 * rho2) * sigma * t
                                - (3.0 + 14.0 * rho2) * sigma2 * t2
                                + rho * sigma3 * t3)
                                * theta
                                + (8.0 * rho2 - 8.0 * rho * (2.0 + rho2) * sigma * t
                                    + (3.0 + 8.0 * rho2) * sigma2 * t2
                                    - rho * sigma3 * t3)
                                    * v0)
                        - 6.0
                            * kappa2
                            * sigma2
                            * ((15.0 + 80.0 * rho2 - 35.0 * rho * sigma * t + 2.0 * sigma2 * t2)
                                * theta
                                + (3.0 + sigma * t * (7.0 * rho - sigma * t)) * v0)
                        + 24.0
                            * kappa5
                            * t
                            * ((-2.0
                                + rho
                                    * (4.0 * sigma * t
                                        + rho * (-8.0 + sigma * t * (4.0 * rho - sigma * t))))
                                * theta
                                + (2.0
                                    + rho
                                        * (-4.0 * sigma * t
                                            + rho
                                                * (4.0 + sigma * t * (-2.0 * rho + sigma * t))))
                                    * v0)
                        + 3.0
                            * kappa
                            * sigma3
                            * (sigma * t * (-9.0 * theta + v0) + 10.0 * rho * (6.0 * theta + v0)))))
            / (64.0 * (4.0 * kappa * t).exp() * kappa7)
    }

    /// Mean $\mu(t) = c_1(t)$.
    pub fn mu(&self, t: Time) -> Real {
        self.c1(t)
    }

    /// Variance $\mathrm{var}(t) = c_2(t)$.
    pub fn var(&self, t: Time) -> Real {
        self.c2(t)
    }

    /// Skewness $c_3(t) / c_2(t)^{3/2}$.
    pub fn skew(&self, t: Time) -> Real {
        self.c3(t) / self.c2(t).powf(1.5)
    }

    /// Excess kurtosis $c_4(t) / c_2(t)^2$.
    pub fn kurtosis(&self, t: Time) -> Real {
        let c2 = self.c2(t);
        self.c4(t) / (c2 * c2)
    }

    /// Normalized characteristic function $\Phi(u, t)$ (`COSHestonEngine::chF`).
    pub fn chf(&self, u: Real, t: Time) -> Complex64 {
        let g_mod = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let kappa = g_mod.kappa();
        let theta = g_mod.theta();
        let sigma = g_mod.sigma();
        let rho = g_mod.rho();
        let v0 = g_mod.v0();
        let sigma2 = sigma * sigma;
        let g = Complex64::new(kappa, -rho * sigma * u);
        let d = (g * g + Complex64::new(u * u, u) * sigma2).sqrt();
        let big_g = (g - d) / (g + d);
        let exp_dt = (-d * t).exp();
        ((Complex64::from(1.0) - exp_dt) / (Complex64::from(1.0) - big_g * exp_dt)
            * (g - d)
            * (v0 / sigma2)
            + ((g - d) * t
                - 2.0
                    * ((Complex64::from(1.0) - big_g * exp_dt) / (Complex64::from(1.0) - big_g))
                        .ln())
                * (kappa * theta / sigma2))
            .exp()
    }
}

impl HestonOptionPricer for CosHestonPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let cum1 = self.c1(tau);
        let w = self.c2(tau).abs().sqrt();

        let (spot, df, qf) = {
            let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
            let p = g.process();
            let spot = p.s0().value()?;
            ql_require!(spot > 0.0, "negative or null underlying ({spot}) given");
            let df = p.risk_free_rate().discount_time(tau, false)?;
            let qf = p.dividend_yield().discount_time(tau, false)?;
            (spot, df, qf)
        };

        let fwd = spot * qf / df;
        let x = (fwd / strike).ln();
        let a = x + cum1 - self.l * w;
        let b = x + cum1 + self.l * w;

        if x >= 0.5 * b || x <= 0.5 * a {
            return Ok(match option_type {
                OptionType::Put => (-spot * qf + strike * df).max(0.0),
                OptionType::Call => (spot * qf - strike * df).max(0.0),
            });
        }

        let d = 1.0 / (b - a);
        let exp_a = a.exp();
        let mut s = self.chf(0.0, tau).re * (exp_a - 1.0 - a) * d;
        for n in 1..self.n {
            let r = (n as Real) * M_PI * d;
            let u_n = 2.0
                * d
                * (1.0 / (1.0 + r * r) * (exp_a + r * (r * a).sin() - (r * a).cos())
                    - (r * a).sin() / r);
            s += u_n * (self.chf(r, tau) * Complex64::new(0.0, r * (x - a)).exp()).re;
        }

        Ok(match option_type {
            OptionType::Put => strike * df * s,
            OptionType::Call => spot * qf - strike * df * (1.0 - s),
        })
    }
}

/// Analytic Edgeworth-expansion option pricer for [`GjrGarchModel`]
/// (`QuantLib::AnalyticGJRGARCHEngine`).
#[derive(Clone, Debug)]
pub struct AnalyticGjrGarchPricer {
    model: Arc<RwLock<GjrGarchModel>>,
}

impl AnalyticGjrGarchPricer {
    /// Creates an `AnalyticGjrGarchPricer` referencing `model`.
    pub const fn new(model: Arc<RwLock<GjrGarchModel>>) -> Self {
        Self { model }
    }
}

impl HestonOptionPricer for AnalyticGjrGarchPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Edgeworth 4-moment expansion matching QuantLib::AnalyticGJRGARCHEngine::calculate"
    )]
    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let g = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let p = g.process();
        let df_r = p.risk_free_rate().discount_time(tau, false)?;
        let df_q = p.dividend_yield().discount_time(tau, false)?;
        let s = p.s0().value()?;
        ql_require!(s > 0.0, "negative or null underlying ({s}) given");
        let days = p.days_per_year();
        let t_steps = (days * tau).round().max(1.0) as Size;
        let r = -(df_r / df_q).ln() / (days * tau);
        let h1 = p.v0();
        let b0 = p.omega();
        let b2 = p.alpha();
        let b1 = p.beta();
        let b3 = p.gamma();
        let la = p.lambda();
        drop(g);

        let big_n = CumulativeNormalDistribution::standard().value(la);
        let small_n = (-la * la / 2.0).exp() / (M_SQRTPI * M_SQRT2);

        let m1 = b1 + (b2 + b3 * big_n) * (1.0 + la * la) + b3 * la * small_n;
        let m2 = b1 * b1
            + b2 * b2 * (la.powi(4) + 6.0 * la * la + 3.0)
            + (b3 * b3 + 2.0 * b2 * b3)
                * (la.powi(4) * big_n
                    + la.powi(3) * small_n
                    + 6.0 * la * la * big_n
                    + 5.0 * la * small_n
                    + 3.0 * big_n)
            + 2.0 * b1 * b2 * (1.0 + la * la)
            + 2.0 * b3 * b1 * (la * la * big_n + la * small_n + big_n);
        let m3 = b1.powi(3)
            + (3.0 * b3 * b3 * b1 + 6.0 * b1 * b2 * b3)
                * (la.powi(3) * small_n
                    + 5.0 * la * small_n
                    + 3.0 * big_n
                    + la.powi(4) * big_n
                    + 6.0 * la * la * big_n)
            + b2.powi(3) * (15.0 + la.powi(6) + 15.0 * la.powi(4) + 45.0 * la * la)
            + (b3.powi(3) + 3.0 * b2 * b2 * b3 + 3.0 * b3 * b3 * b2)
                * (la.powi(5) * small_n
                    + 14.0 * la.powi(3) * small_n
                    + 33.0 * la * small_n
                    + 15.0 * big_n
                    + 15.0 * la.powi(4) * big_n
                    + 45.0 * la * la * big_n
                    + la.powi(6) * big_n)
            + 3.0 * b1 * b1 * b2 * (1.0 + la * la)
            + 3.0 * b1 * b1 * b3 * (la * small_n + big_n + la * la * big_n)
            + 3.0 * b1 * b2 * b2 * (3.0 + la.powi(4) + 6.0 * la * la);
        let v1 = -2.0 * b2 * la - 2.0 * b3 * (small_n + la * big_n);
        let v2 = -4.0 * b2 * b2 * (3.0 * la + la.powi(3))
            - (4.0 * b3 * b3 + 8.0 * b2 * b3)
                * (la * la * small_n + 2.0 * small_n + la.powi(3) * big_n + 3.0 * la * big_n)
            - 4.0 * b1 * b2 * la
            - 4.0 * b3 * b1 * (small_n + la * big_n);
        let z1 = b1 + b2 * (3.0 + la * la) + b3 * (la * small_n + 3.0 * big_n + la * la * big_n);
        let x1 = -6.0 * b2 * la - 2.0 * b3 * (4.0 * small_n + 3.0 * la * big_n);

        let mut m1ai = Vec::with_capacity(t_steps);
        let mut m2ai = Vec::with_capacity(t_steps);
        let mut m3ai = Vec::with_capacity(t_steps);
        m1ai.push(1.0);
        m2ai.push(1.0);
        m3ai.push(1.0);
        for i in 1..t_steps {
            m1ai.push(m1ai[i - 1] * m1);
            m2ai.push(m2ai[i - 1] * m2);
            m3ai.push(m3ai[i - 1] * m3);
        }

        let mut s_eh = 0.0;
        let mut s_eh2 = 0.0;
        let mut s_ehh = 0.0;
        let mut s_eh1_2eh = 0.0;
        let mut s_ehhh = 0.0;
        let mut s_eh2h = 0.0;
        let mut s_ehh2 = 0.0;
        let mut s_eh3 = 0.0;
        let mut s_eh1_2eh2 = 0.0;
        let mut s_eh3_2eh = 0.0;
        let mut s_eh1_2ehh = 0.0;
        let mut s_ehh1_2eh = 0.0;
        let mut s_ehe2h = 0.0;
        let mut s_eh1_2eh1_2eh = 0.0;
        let mut s_eh3_2e3h = 0.0;

        for i in 0..t_steps {
            let m1i = m1ai[i];
            let m2i = m2ai[i];
            let m3i = m3ai[i];
            let m1im2i = m1i - m2i;
            let m1im3i = m1i - m3i;
            let m2im3i = m2i - m3i;

            let eh = b0 * (1.0 - m1i) / (1.0 - m1) + m1i * h1;
            let eh2 =
                b0 * b0 * ((1.0 + m1) * (1.0 - m2i) / (1.0 - m2) - 2.0 * m1 * m1im2i / (m1 - m2))
                    / (1.0 - m1)
                    + 2.0 * b0 * m1 * m1im2i * h1 / (m1 - m2)
                    + m2i * h1 * h1;
            let eh3 = b0.powi(3)
                * ((1.0 - m3i) / (1.0 - m3)
                    + 3.0 * m2 * ((1.0 - m3i) / (1.0 - m3) - m2im3i / (m2 - m3)) / (1.0 - m2)
                    + 3.0 * m1 * ((1.0 - m3i) / (1.0 - m3) - m1im3i / (m1 - m3)) / (1.0 - m1)
                    + 6.0
                        * m1
                        * m2
                        * (((1.0 - m3i) / (1.0 - m3) - m2im3i / (m2 - m3)) / (1.0 - m2)
                            + (m2im3i / (m2 - m3) - m1im3i / (m1 - m3)) / (m1 - m2))
                        / (1.0 - m1))
                + 3.0
                    * b0
                    * b0
                    * m1
                    * h1
                    * (m1im3i / (m1 - m3)
                        + 2.0 * m2 * (m1im3i / (m1 - m3) - m2im3i / (m2 - m3)) / (m1 - m2))
                + 3.0 * b0 * m2 * h1 * h1 * m2im3i / (m2 - m3)
                + m3i * h1 * h1 * h1;
            let eh3_2 = 0.375 * eh.powf(-0.5) * eh2 + 0.625 * eh.powf(1.5);
            let eh5_2 = 1.875 * eh.powf(0.5) * eh2 - 0.875 * eh.powf(2.5);
            s_eh += eh;
            s_eh2 += eh2;
            s_eh3 += eh3;

            for j in 0..t_steps.saturating_sub(i + 1) {
                let ehh = b0 * eh * (1.0 - m1ai[j + 1]) / (1.0 - m1) + eh2 * m1ai[j + 1];
                let ehh2 = b0
                    * b0
                    * eh
                    * ((1.0 + m1) * (1.0 - m2ai[j + 1]) / (1.0 - m2)
                        - 2.0 * m1 * (m1ai[j + 1] - m2ai[j + 1]) / (m1 - m2))
                    / (1.0 - m1)
                    + 2.0 * b0 * m1 * eh2 * (m1ai[j + 1] - m2ai[j + 1]) / (m1 - m2)
                    + m2ai[j + 1] * eh3;
                let eh2h = b0 * eh2 * (1.0 - m1ai[j + 1]) / (1.0 - m1) + m1ai[j + 1] * eh3;
                let eh1_2eh = v1 * m1ai[j] * eh3_2;
                let eh1_2eh2 = 2.0 * b0 * v1 * (m1ai[j + 1] - m2ai[j + 1]) * eh3_2 / (m1 - m2)
                    + v2 * m2ai[j] * eh5_2;
                let ehij = b0 * (1.0 - m1ai[i + j + 1]) / (1.0 - m1) + m1ai[i + j + 1] * h1;
                let ehh3_2 = 0.375 * ehh2 / ehij.sqrt() + 0.75 * ehij.sqrt() * ehh
                    - 0.125 * ehij.powf(1.5) * eh;
                let eh3_2eh = v1 * m1ai[j] * eh5_2;
                let eh3_2e3h = x1 * m1ai[j] * eh5_2;
                let eh1_2eh3_2 = 0.375 * eh1_2eh2 / ehij.sqrt() + 0.75 * ehij.sqrt() * eh1_2eh;

                s_ehh += ehh;
                s_eh1_2eh += eh1_2eh;
                s_ehh2 += ehh2;
                s_eh2h += eh2h;
                s_eh1_2eh2 += eh1_2eh2;
                s_eh3_2eh += eh3_2eh;
                s_ehe2h += b0 * eh * (1.0 - m1ai[j + 1]) / (1.0 - m1) + z1 * m1ai[j] * eh2;
                s_eh3_2e3h += eh3_2e3h;

                for k in 0..t_steps.saturating_sub(i + j + 2) {
                    let ehhh = b0 * ehh * (1.0 - m1ai[k + 1]) / (1.0 - m1) + m1ai[k + 1] * ehh2;
                    let eh1_2ehh =
                        b0 * eh1_2eh * (1.0 - m1ai[k + 1]) / (1.0 - m1) + m1ai[k + 1] * eh1_2eh2;
                    s_ehhh += ehhh;
                    s_eh1_2ehh += eh1_2ehh;
                    s_ehh1_2eh += v1 * m1ai[k] * ehh3_2;
                    s_eh1_2eh1_2eh += v1 * m1ai[k] * eh1_2eh3_2;
                }
            }
        }

        let tf = t_steps as Real;
        let ex = tf * r - 0.5 * s_eh;
        let sd1 = 2.0 * s_ehh + s_eh2;
        let sd2 = s_eh;
        let sd3 = s_eh1_2eh;
        let ex2 = tf * tf * r * r - tf * r * s_eh + 0.25 * sd1 + sd2 - sd3;
        let st1 = 6.0 * s_ehhh + 3.0 * s_ehh2 + 3.0 * s_eh2h + s_eh3;
        let st2 = 3.0 * s_eh1_2eh;
        let st3 = 2.0 * s_ehh1_2eh + 2.0 * s_eh1_2ehh + 2.0 * s_eh3_2eh + s_eh1_2eh2;
        let st4 = s_ehe2h + s_ehh + s_eh2 + 2.0 * s_eh1_2eh1_2eh;
        let ex3 = (tf * r).powi(3) - 1.5 * tf * tf * r * r * s_eh
            + 3.0 * tf * r * (sd1 / 4.0 + sd2 - sd3)
            + (st2 - st1 / 8.0 + 3.0 * st3 / 4.0 - 3.0 * st4 / 2.0);
        let sq2 = 6.0 * s_ehe2h + 12.0 * s_eh1_2eh1_2eh + 3.0 * s_eh2;
        let sq4 = 2.0 * s_ehhh + 2.0 * s_ehh2;
        let sq5 =
            3.0 * s_ehh1_2eh + 3.0 * s_eh1_2ehh + 3.0 * s_eh3_2eh + 3.0 * s_eh1_2eh2 + s_eh3_2e3h;
        let ex4 = (tf * r).powi(4) - 2.0 * (tf * r).powi(3) * s_eh
            + 6.0 * tf * tf * r * r * (sd1 / 4.0 + sd2 - sd3)
            + tf * r * (4.0 * st2 - st1 / 2.0 + 3.0 * st3 - 6.0 * st4)
            + (sq2 + 3.0 * sq4 / 2.0 - 2.0 * sq5);

        let sigma = ex2 - ex * ex;
        let mut k3 = ex3 - 3.0 * sigma * ex - ex.powi(3);
        let mut k4 = ex4 + 6.0 * ex * ex * ex2 - 3.0 * ex.powi(4) - 4.0 * ex * ex3;
        k3 /= sigma.powf(1.5);
        k4 /= sigma * sigma;

        let stdev = sigma.sqrt();
        let del = (ex - r * tf + 0.5 * sigma) / stdev;
        let d = ((s / strike).ln() + (r * tf + 0.5 * sigma)) / stdev;
        let d_ = d + del;
        let cnd = CumulativeNormalDistribution::standard();
        let c_val = s * (del * stdev).exp() * cnd.value(d_)
            - strike * (-r * tf).exp() * cnd.value(d_ - stdev);
        let a3 = s
            * (del * stdev).exp()
            * stdev
            * ((2.0 * stdev - d_) * (-0.5 * d_ * d_).exp() / (2.0 * M_PI).sqrt()
                + sigma * cnd.value(d_))
            / 6.0;
        let a4 = s
            * (del * stdev).exp()
            * stdev
            * ((d_ * d_ - 1.0 - 3.0 * stdev * (d_ - stdev)) * (-0.5 * d_ * d_).exp()
                / (2.0 * M_PI).sqrt()
                - sigma * stdev * cnd.value(d_))
            / 24.0;
        let capp = c_val + k3 * a3 + (k4 - 3.0) * a4;

        Ok(match option_type {
            OptionType::Call => capp,
            OptionType::Put => capp + strike * df_r / df_q - s,
        })
    }
}
