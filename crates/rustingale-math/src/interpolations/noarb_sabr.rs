//! Doust's No-Arbitrage SABR model and 1-D interpolation matching
//! `ql/experimental/volatility/noarbsabr.{hpp,cpp}`, `noarbsabrsmilesection.{hpp,cpp}`,
//! and `noarbsabrinterpolation.hpp`.

use crate::array::Array;
use crate::functions::gamma::GammaFunction;
use crate::functions::modified_bessel::ExponentiallyWeightedBesselI;
use crate::integrals::{GaussLobattoIntegral, Integrator};
use crate::interpolations::interpolation::{
    Interpolation, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::interpolations::sabr::{SabrSpecs, unsafe_sabr_volatility};
use crate::interpolations::xabr::{
    CalibParam, VolatilityType, XabrInterpolationImpl, XabrModelInstance, XabrSpecs,
    black_formula_implied_std_dev, black_formula_std_dev_derivative,
};
use crate::optimization::{EndCriteria, EndCriteriaType, OptimizationMethod};
use crate::solvers1d::{Brent, NewtonSafe};
use rustingale_core::constants::M_PI;
use rustingale_core::{
    OptionType, QL_MIN_POSITIVE_REAL, Rate, Real, Result, Size, Time, Volatility, ql_require,
};
use statrs::function::gamma::gamma_ur;
use std::fmt;
use std::sync::{Arc, Mutex};

/// Embedded tabulated Monte-Carlo absorption probabilities (`sabrabsprob[1209600]` as LE `u32`).
static SABR_ABS_PROBS_BYTES: &[u8] = include_bytes!("noarb_sabr_absprobs.bin");

#[inline]
fn sabr_abs_prob(index: usize) -> u32 {
    let start = index * 4;
    let bytes: [u8; 4] = SABR_ABS_PROBS_BYTES[start..start + 4]
        .try_into()
        .expect("noarb_sabr_absprobs.bin has 1209600 u32 entries");
    u32::from_le_bytes(bytes)
}

/// Parameter bounds and numerical constants for [`NoArbSabrModel`]
/// (`QuantLib::detail::NoArbSabrModel`).
pub mod bounds {
    use rustingale_core::{Real, Size};

    /// Minimum admissible $\beta$ (`0.01`).
    pub const BETA_MIN: Real = 0.01;
    /// Maximum admissible $\beta$ (`0.99`).
    pub const BETA_MAX: Real = 0.99;
    /// Maximum admissible expiry time (`30.0`).
    pub const EXPIRY_TIME_MAX: Real = 30.0;
    /// Minimum admissible $\sigma_I = \alpha f^{\beta - 1}$ (`0.05`).
    pub const SIGMA_I_MIN: Real = 0.05;
    /// Maximum admissible $\sigma_I = \alpha f^{\beta - 1}$ (`1.00`).
    pub const SIGMA_I_MAX: Real = 1.00;
    /// Minimum admissible $\nu$ (`0.01`).
    pub const NU_MIN: Real = 0.01;
    /// Maximum admissible $\nu$ (`0.80`).
    pub const NU_MAX: Real = 0.80;
    /// Minimum admissible $\rho$ (`-0.99`).
    pub const RHO_MIN: Real = -0.99;
    /// Maximum admissible $\rho$ (`0.99`).
    pub const RHO_MAX: Real = 0.99;

    pub(crate) const PHI_BY_TAU_CUTOFF: Real = 124.587;
    pub(crate) const NSIM: Real = 2_500_000.0;
    pub(crate) const TINY_PROB: Real = 1.0e-5;
    pub(crate) const STRIKE_MIN: Real = 1.0e-6;
    pub(crate) const I_ACCURACY: Real = 1.0e-7;
    pub(crate) const I_MAX_ITERATIONS: Size = 10_000;
    pub(crate) const FORWARD_ACCURACY: Real = 1.0e-6;
    pub(crate) const FORWARD_SEARCH_STEP: Real = 0.0010;
    pub(crate) const DENSITY_LOWER_BOUND: Real = 1.0e-50;
    pub(crate) const DENSITY_THRESHOLD: Real = 1.0e-100;
}

/// Upper regularized incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$
/// matching Boost's `boost::math::gamma_q(a, x)` (returns `1.0` when `x <= 0.0`).
#[inline]
fn gamma_q(a: Real, x: Real) -> Real {
    if x <= 0.0 { 1.0 } else { gamma_ur(a, x) }
}

/// Solves `gamma_q(a, x) == q` for `x > 0` (`boost::math::gamma_q_inv(a, q)`).
fn gamma_q_inv(a: Real, q: Real) -> Result<Real> {
    if q <= 0.0 {
        return Ok(Real::INFINITY);
    }
    if q >= 1.0 {
        return Ok(0.0);
    }
    let ln_gamma_a = GammaFunction.log_value(a)?;
    // Find bracket [lo, hi] where gamma_q(a, lo) >= q >= gamma_q(a, hi).
    let mut hi = a.max(1.0);
    while gamma_q(a, hi) > q {
        hi *= 2.0;
    }
    let mut lo = 0.0;
    let mut guess = f64::midpoint(lo, hi).max(1.0e-12);
    if gamma_q(a, guess) < q {
        hi = guess;
    } else {
        lo = guess;
    }
    guess = f64::midpoint(lo, hi);

    let f = |x: Real| -> Real { gamma_q(a, x) - q };
    let df = |x: Real| -> Real {
        if x <= 0.0 {
            0.0
        } else {
            -((a - 1.0) * x.ln() - x - ln_gamma_a).exp()
        }
    };
    let mut solver = NewtonSafe::new();
    solver.set_max_evaluations(200);
    solver.solve_with_bracket((f, df), 1.0e-13, guess, lo, hi)
}

/// Interpolator for absorption probability $D_0$ (`QuantLib::detail::D0Interpolator`).
struct D0Interpolator {
    expiry_time: Real,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    gamma: Real,
    sigma_i: Real,
    tau_g: Vec<Real>,
    sigma_ig: Vec<Real>,
    rho_g: Vec<Real>,
    nu_g: Vec<Real>,
    beta_g: Vec<Real>,
}

impl D0Interpolator {
    fn new(forward: Real, expiry_time: Real, alpha: Real, beta: Real, nu: Real, rho: Real) -> Self {
        let sigma_i = alpha * forward.powf(beta - 1.0);
        let tau_g: Vec<Real> = (1..=120).map(|k| 0.25 * Real::from(k)).collect();
        let sigma_ig = vec![
            1.0, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.27, 0.24, 0.21, 0.18, 0.15, 0.125,
            0.1, 0.075, 0.05,
        ];
        let rho_g = vec![0.75, 0.50, 0.25, 0.00, -0.25, -0.50, -0.75];
        let nu_g = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let beta_g = vec![0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        Self {
            expiry_time,
            alpha,
            beta,
            nu,
            rho,
            gamma: 1.0 / (2.0 * (1.0 - beta)),
            sigma_i,
            tau_g,
            sigma_ig,
            rho_g,
            nu_g,
            beta_g,
        }
    }

    fn phi(&self, d0: Real) -> Result<Real> {
        if d0 < 1.0e-14 {
            return Ok(bounds::PHI_BY_TAU_CUTOFF * self.expiry_time);
        }
        Ok(gamma_q_inv(self.gamma, d0)? * self.expiry_time)
    }

    fn d0(&self, phi: Real) -> Real {
        gamma_q(self.gamma, (phi / self.expiry_time).max(0.0))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn evaluate(&self) -> Result<Real> {
        let _ = self.alpha;
        let mut tau_ind = self.tau_g.partition_point(|&v| v <= self.expiry_time);
        if tau_ind == self.tau_g.len() {
            tau_ind -= 1;
        }
        let mut expiry_time_tmp = self.expiry_time;
        if tau_ind == 0 {
            tau_ind += 1;
            expiry_time_tmp = self.tau_g[0];
        }
        let tau_l = (expiry_time_tmp - self.tau_g[tau_ind - 1])
            / (self.tau_g[tau_ind] - self.tau_g[tau_ind - 1]);

        // sigma_ig is descending
        let rev_sigma_pos = self
            .sigma_ig
            .iter()
            .rev()
            .position(|&v| v > self.sigma_i)
            .unwrap_or(self.sigma_ig.len());
        let mut sigma_i_ind = self.sigma_ig.len() - rev_sigma_pos;
        if sigma_i_ind == 0 {
            sigma_i_ind += 1;
        }
        let sigma_il = (self.sigma_i - self.sigma_ig[sigma_i_ind - 1])
            / (self.sigma_ig[sigma_i_ind] - self.sigma_ig[sigma_i_ind - 1]);

        // rho_g is descending
        let rev_rho_pos = self
            .rho_g
            .iter()
            .rev()
            .position(|&v| v > self.rho)
            .unwrap_or(self.rho_g.len());
        let mut rho_ind = self.rho_g.len() - rev_rho_pos;
        if rho_ind == 0 {
            rho_ind += 1;
        }
        if rho_ind == self.rho_g.len() {
            rho_ind -= 1;
        }
        let rho_l =
            (self.rho - self.rho_g[rho_ind - 1]) / (self.rho_g[rho_ind] - self.rho_g[rho_ind - 1]);

        let mut nu_ind = self.nu_g.partition_point(|&v| v <= self.nu);
        if nu_ind == self.nu_g.len() {
            nu_ind -= 1;
        }
        let tmp_nu_g = if nu_ind > 0 {
            self.nu_g[nu_ind - 1]
        } else {
            0.0
        };
        let nu_l = (self.nu - tmp_nu_g) / (self.nu_g[nu_ind] - tmp_nu_g);

        let beta_ind = self.beta_g.partition_point(|&v| v <= self.beta);
        let tmp_beta_g = if beta_ind == self.beta_g.len() {
            1.0
        } else {
            self.beta_g[beta_ind]
        };
        let beta_l =
            (self.beta - self.beta_g[beta_ind - 1]) / (tmp_beta_g - self.beta_g[beta_ind - 1]);

        let mut phi_res = 0.0;
        for i_tau in [-1isize, 0] {
            for i_sigma in [-1isize, 0] {
                for i_rho in [-1isize, 0] {
                    for i_nu in [-1isize, 0] {
                        for i_beta in [-1isize, 0] {
                            let phi_tmp = if i_nu == -1 && nu_ind == 0 {
                                0.5 / (self.sigma_i
                                    * self.sigma_i
                                    * (1.0 - self.beta)
                                    * (1.0 - self.beta))
                            } else if i_beta == 0 && beta_ind == self.beta_g.len() {
                                self.phi(bounds::TINY_PROB)?
                            } else {
                                let ind = (tau_ind as isize + i_tau)
                                    + ((sigma_i_ind as isize + i_sigma)
                                        + ((rho_ind as isize + i_rho)
                                            + ((nu_ind as isize + i_nu)
                                                + (beta_ind as isize + i_beta)
                                                    * (self.nu_g.len() as isize))
                                                * (self.rho_g.len() as isize))
                                            * (self.sigma_ig.len() as isize))
                                        * (self.tau_g.len() as isize);
                                ql_require!(
                                    (0..1_209_600).contains(&ind),
                                    "absorption matrix index ({ind}) invalid"
                                );
                                self.phi(Real::from(sabr_abs_prob(ind as usize)) / bounds::NSIM)?
                            };

                            phi_res += phi_tmp
                                * if i_tau == -1 { 1.0 - tau_l } else { tau_l }
                                * if i_sigma == -1 {
                                    1.0 - sigma_il
                                } else {
                                    sigma_il
                                }
                                * if i_rho == -1 { 1.0 - rho_l } else { rho_l }
                                * if i_nu == -1 { 1.0 - nu_l } else { nu_l }
                                * if i_beta == -1 { 1.0 - beta_l } else { beta_l };
                        }
                    }
                }
            }
        }
        Ok(self.d0(phi_res))
    }
}

#[derive(Debug, Clone)]
struct DensityCache {
    one_minus_beta: Real,
    inv_alpha_omb: Real,
    inv_alpha_expiry: Real,
    inv_expiry: Real,
    inv_two_expiry: Real,
    inv_one_minus_rho: Real,
    inv_nu: Real,
    nu_sq: Real,
    two_rho_nu: Real,
    rho_nu: Real,
    inv_sqrt_omr: Real,
    atan_rho: Real,
    h_coeff: Real,
    kappa1_const: Real,
    kappa1_f_scale: Real,
    bessel: ExponentiallyWeightedBesselI,
    // `forward`-dependent fields updated whenever `NoArbSabrModel::forward` changes.
    z_big_f: Real,
    inv_z_big_f: Real,
    z_big_f_div_t: Real,
    kappa1_t: Real,
    prefactor: Real,
}

impl DensityCache {
    fn new(expiry_time: Time, forward: Real, alpha: Real, beta: Real, nu: Real, rho: Real) -> Self {
        let one_minus_beta = 1.0 - beta;
        let inv_alpha_omb = 1.0 / (alpha * one_minus_beta);
        let inv_expiry = 1.0 / expiry_time;
        let inv_sqrt_omr = 1.0 / (1.0 - rho * rho).sqrt();
        let mut cache = Self {
            one_minus_beta,
            inv_alpha_omb,
            inv_alpha_expiry: 1.0 / (alpha * expiry_time),
            inv_expiry,
            inv_two_expiry: 0.5 / expiry_time,
            inv_one_minus_rho: 1.0 / (1.0 - rho),
            inv_nu: 1.0 / nu,
            nu_sq: nu * nu,
            two_rho_nu: 2.0 * rho * nu,
            rho_nu: rho * nu,
            inv_sqrt_omr,
            atan_rho: (rho * inv_sqrt_omr).atan(),
            h_coeff: 0.5 * beta * rho / one_minus_beta,
            kappa1_const: 0.125 * nu * nu * (2.0 - 3.0 * rho * rho),
            kappa1_f_scale: 0.25 * rho * nu * alpha * beta,
            bessel: ExponentiallyWeightedBesselI::new(0.5 / one_minus_beta),
            z_big_f: 0.0,
            inv_z_big_f: 0.0,
            z_big_f_div_t: 0.0,
            kappa1_t: 0.0,
            prefactor: 0.0,
        };
        cache.update_forward(forward, expiry_time);
        cache
    }

    #[inline]
    fn update_forward(&mut self, forward: Real, expiry_time: Time) {
        let big_f_omb = forward.powf(self.one_minus_beta);
        let z_big_f = big_f_omb * self.inv_alpha_omb;
        self.z_big_f = z_big_f;
        self.inv_z_big_f = 1.0 / z_big_f;
        self.z_big_f_div_t = z_big_f * self.inv_expiry;
        self.kappa1_t = (self.kappa1_const - self.kappa1_f_scale / big_f_omb) * expiry_time;
        self.prefactor = forward.sqrt() * self.inv_alpha_expiry;
    }
}

/// Doust's No-Arbitrage SABR model (`QuantLib::NoArbSabrModel`).
#[derive(Debug, Clone)]
pub struct NoArbSabrModel {
    expiry_time: Time,
    external_forward: Real,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    abs_prob: Real,
    fmin: Real,
    fmax: Real,
    forward: Real,
    numerical_integral_over_p: Real,
    numerical_forward: Real,
    integrator: GaussLobattoIntegral,
    cache: DensityCache,
}

impl NoArbSabrModel {
    /// Creates and calibrates the forward-adjusted `NoArbSabrModel`.
    pub fn new(
        expiry_time: Time,
        forward: Real,
        alpha: Real,
        beta: Real,
        nu: Real,
        rho: Real,
    ) -> Result<Self> {
        ql_require!(
            expiry_time > 0.0 && expiry_time <= bounds::EXPIRY_TIME_MAX,
            "expiryTime ({expiry_time}) out of bounds"
        );
        ql_require!(forward > 0.0, "forward ({forward}) must be positive");
        ql_require!(
            (bounds::BETA_MIN..=bounds::BETA_MAX).contains(&beta),
            "beta ({beta}) out of bounds"
        );
        let sigma_i = alpha * forward.powf(beta - 1.0);
        ql_require!(
            (bounds::SIGMA_I_MIN..=bounds::SIGMA_I_MAX).contains(&sigma_i),
            "sigmaI = alpha*forward^(beta-1.0) ({sigma_i}) out of bounds, alpha={alpha} beta={beta} forward={forward}"
        );
        ql_require!(
            (bounds::NU_MIN..=bounds::NU_MAX).contains(&nu),
            "nu ({nu}) out of bounds"
        );
        ql_require!(
            (bounds::RHO_MIN..=bounds::RHO_MAX).contains(&rho),
            "rho ({rho}) out of bounds"
        );

        let integrator =
            GaussLobattoIntegral::with_defaults(bounds::I_MAX_ITERATIONS, bounds::I_ACCURACY)?;

        let mut model = Self {
            expiry_time,
            external_forward: forward,
            alpha,
            beta,
            nu,
            rho,
            abs_prob: 0.0,
            fmin: forward,
            fmax: forward,
            forward,
            numerical_integral_over_p: 1.0,
            numerical_forward: forward,
            integrator,
            cache: DensityCache::new(expiry_time, forward, alpha, beta, nu, rho),
        };

        while model.p(model.fmax)
            > (bounds::I_ACCURACY / (model.fmax - model.fmin).max(1.0))
                .max(bounds::DENSITY_THRESHOLD)
        {
            model.fmax *= 2.0;
        }
        while model.p(model.fmin)
            > (bounds::I_ACCURACY / (model.fmax - model.fmin).max(1.0))
                .max(bounds::DENSITY_THRESHOLD)
        {
            model.fmin *= 0.5;
        }
        model.fmin = model.fmin.max(bounds::STRIKE_MIN);
        ql_require!(
            model.fmax > model.fmin,
            "could not find a reasonable integration domain"
        );

        let d0_interp = D0Interpolator::new(forward, expiry_time, alpha, beta, nu, rho);
        model.abs_prob = d0_interp.evaluate()?;

        let start = (forward - bounds::STRIKE_MIN).sqrt();
        let brent = Brent::new();
        let step = bounds::FORWARD_SEARCH_STEP.min(start / 2.0);
        let solved = brent.solve_with_step(
            |x| model.forward_error_mut(x),
            bounds::FORWARD_ACCURACY,
            start,
            step,
        );
        if let Ok(tmp) = solved {
            model.forward = tmp * tmp + bounds::STRIKE_MIN;
        } else {
            model.forward = model.external_forward;
        }

        let d = model.forward_error_mut((model.forward - bounds::STRIKE_MIN).sqrt());
        model.numerical_forward = d + model.external_forward;
        Ok(model)
    }

    /// Model density $p(f)$ (unnormalized).
    fn p(&self, f: Real) -> Real {
        if f < bounds::DENSITY_LOWER_BOUND || self.forward < bounds::DENSITY_LOWER_BOUND {
            return 0.0;
        }
        let c = &self.cache;
        let f_omb = f.powf(c.one_minus_beta);
        let sqrt_f = f.sqrt();
        let f_pow_beta = f / f_omb;
        let zf = f_omb * c.inv_alpha_omb;
        let z = c.z_big_f - zf;

        let jmzf_sq = 1.0 + c.two_rho_nu * zf + c.nu_sq * zf * zf;
        let jz = (1.0 - c.two_rho_nu * z + c.nu_sq * z * z).sqrt();

        let xz = ((jz - self.rho + self.nu * z) * c.inv_one_minus_rho).ln() * c.inv_nu;
        let h = c.h_coeff / jmzf_sq
            * (self.nu * zf * (zf * jz * c.inv_z_big_f).ln()
                + (1.0 + c.rho_nu * zf)
                    * c.inv_sqrt_omr
                    * (((self.nu * z - self.rho) * c.inv_sqrt_omr).atan() + c.atan_rho));

        let bessel = c.bessel.eval(c.z_big_f_div_t * zf).unwrap_or(0.0);
        let jz_inv_15 = 1.0 / (jz * jz.sqrt());

        (jz_inv_15 * c.prefactor * (zf / (sqrt_f * f_pow_beta)))
            * (-(xz * xz) * c.inv_two_expiry + h + c.kappa1_t).exp()
            * bessel
    }

    fn forward_error_mut(&mut self, forward_sqrt: Real) -> Real {
        self.forward = forward_sqrt * forward_sqrt + bounds::STRIKE_MIN;
        self.cache.update_forward(self.forward, self.expiry_time);
        self.numerical_integral_over_p = self
            .integrator
            .integrate(&|f| self.p(f), self.fmin, self.fmax)
            .unwrap_or(1.0);
        self.option_price(0.0) - self.external_forward
    }

    /// Undiscounted call option price at `strike`.
    pub fn option_price(&self, strike: Real) -> Real {
        if self.p(self.forward.max(strike)) < bounds::DENSITY_THRESHOLD {
            return 0.0;
        }
        let upper = self.fmax.max(2.0 * strike);
        let val = self
            .integrator
            .integrate(&|f| (f - strike).max(0.0) * self.p(f), strike, upper)
            .unwrap_or(0.0);
        (1.0 - self.abs_prob) * (val / self.numerical_integral_over_p)
    }

    /// Undiscounted digital call option price at `strike`.
    pub fn digital_option_price(&self, strike: Real) -> Real {
        if strike < QL_MIN_POSITIVE_REAL {
            return 1.0;
        }
        if self.p(self.forward.max(strike)) < bounds::DENSITY_THRESHOLD {
            return 0.0;
        }
        let upper = self.fmax.max(2.0 * strike);
        let val = self
            .integrator
            .integrate(&|f| self.p(f), strike, upper)
            .unwrap_or(0.0);
        (1.0 - self.abs_prob) * (val / self.numerical_integral_over_p)
    }

    /// Probability density at `strike`.
    pub fn density(&self, strike: Real) -> Real {
        self.p(strike) * (1.0 - self.abs_prob) / self.numerical_integral_over_p
    }

    /// External forward rate/price.
    #[expect(clippy::misnamed_getters, reason = "matches QuantLib C++ port")]
    pub const fn forward(&self) -> Real {
        self.external_forward
    }

    /// Model-implied numerical forward.
    pub const fn numerical_forward(&self) -> Real {
        self.numerical_forward
    }

    /// Option expiry time.
    pub const fn expiry_time(&self) -> Time {
        self.expiry_time
    }

    /// Parameter $\alpha$.
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// Parameter $\beta$.
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// Parameter $\nu$.
    pub const fn nu(&self) -> Real {
        self.nu
    }

    /// Parameter $\rho$.
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Absorption probability at zero.
    pub const fn absorption_probability(&self) -> Real {
        self.abs_prob
    }
}

/// Smile section backed by [`NoArbSabrModel`] (`QuantLib::NoArbSabrSmileSection`).
#[derive(Debug, Clone)]
pub struct NoArbSabrSmileSection {
    exercise_time: Time,
    forward: Real,
    params: [Real; 4],
    volatility_type: VolatilityType,
    model: NoArbSabrModel,
}

impl NoArbSabrSmileSection {
    /// Creates a new `NoArbSabrSmileSection`.
    pub fn new(
        time_to_expiry: Time,
        forward: Rate,
        sabr_parameters: &[Real],
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<Self> {
        ql_require!(
            sabr_parameters.len() >= 4,
            "sabr expects 4 parameters (alpha,beta,nu,rho) but ({}) given",
            sabr_parameters.len()
        );
        ql_require!(forward > 0.0, "forward ({forward}) must be positive");
        ql_require!(
            shift == 0.0,
            "shift ({shift}) must be zero, other shifts are not implemented yet"
        );
        let model = NoArbSabrModel::new(
            time_to_expiry,
            forward,
            sabr_parameters[0],
            sabr_parameters[1],
            sabr_parameters[2],
            sabr_parameters[3],
        )?;
        Ok(Self {
            exercise_time: time_to_expiry,
            forward,
            params: [
                sabr_parameters[0],
                sabr_parameters[1],
                sabr_parameters[2],
                sabr_parameters[3],
            ],
            volatility_type,
            model,
        })
    }

    /// Minimum supported strike (`0.0`).
    pub const fn min_strike(&self) -> Real {
        0.0
    }

    /// ATM forward level.
    pub const fn atm_level(&self) -> Real {
        self.forward
    }

    /// Option price under the No-Arb SABR model.
    pub fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Real {
        let call = self.model.option_price(strike);
        discount
            * match option_type {
                OptionType::Call => call,
                OptionType::Put => call - (self.forward - strike),
            }
    }

    /// Digital option price under the No-Arb SABR model.
    pub fn digital_option_price(
        &self,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Real {
        let call = self.model.digital_option_price(strike);
        discount
            * match option_type {
                OptionType::Call => call,
                OptionType::Put => 1.0 - call,
            }
    }

    /// Discounted probability density at `strike`.
    pub fn density(&self, strike: Rate, discount: Real) -> Real {
        discount * self.model.density(strike)
    }

    /// Black implied volatility at `strike`.
    pub fn volatility(&self, strike: Rate) -> Volatility {
        let option_type = if strike >= self.forward {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let price = self.option_price(strike, option_type, 1.0);
        if let Ok(std_dev) = black_formula_implied_std_dev(
            option_type,
            strike,
            self.forward,
            price,
            1.0,
            0.0,
            None,
            1.0e-6,
            100,
        ) && std_dev > 0.0
        {
            return std_dev / self.exercise_time.sqrt();
        }
        unsafe_sabr_volatility(
            strike,
            self.forward,
            self.exercise_time,
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
            self.volatility_type,
        )
    }

    /// Returns a reference to the underlying [`NoArbSabrModel`].
    pub const fn model(&self) -> &NoArbSabrModel {
        &self.model
    }
}

impl XabrModelInstance for NoArbSabrSmileSection {
    fn volatility(&self, strike: Real, _volatility_type: VolatilityType) -> Result<Real> {
        Ok(Self::volatility(self, strike))
    }

    fn clone_box(&self) -> Box<dyn XabrModelInstance> {
        Box::new(self.clone())
    }
}

/// No-Arbitrage SABR model specification (`QuantLib::detail::NoArbSabrSpecs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoArbSabrSpecs;

impl NoArbSabrSpecs {
    const fn eps() -> Real {
        1.0e-6
    }
}

impl XabrSpecs for NoArbSabrSpecs {
    fn dimension(&self) -> Size {
        4
    }

    fn default_values(
        &self,
        params: &mut [Option<Real>],
        resolved: &mut Vec<Real>,
        param_is_fixed: &mut [bool],
        forward: Real,
        expiry_time: Time,
        add_params: &[Real],
    ) {
        SabrSpecs.default_values(
            params,
            resolved,
            param_is_fixed,
            forward,
            expiry_time,
            add_params,
        );
        let sigma_i = resolved[0] * forward.powf(resolved[1] - 1.0);
        if sigma_i < bounds::SIGMA_I_MIN {
            if !param_is_fixed[0] {
                resolved[0] =
                    bounds::SIGMA_I_MIN * (1.0 + Self::eps()) / forward.powf(resolved[1] - 1.0);
            } else if !param_is_fixed[1] {
                resolved[1] = 1.0
                    + (bounds::SIGMA_I_MIN * (1.0 + Self::eps()) / resolved[0]).ln() / forward.ln();
            }
        }
        if sigma_i > bounds::SIGMA_I_MAX {
            if !param_is_fixed[0] {
                resolved[0] =
                    bounds::SIGMA_I_MAX * (1.0 - Self::eps()) / forward.powf(resolved[1] - 1.0);
            } else if !param_is_fixed[1] {
                resolved[1] = 1.0
                    + (bounds::SIGMA_I_MAX * (1.0 - Self::eps()) / resolved[0]).ln() / forward.ln();
            }
        }
    }

    fn guess(
        &self,
        values: &mut Array,
        param_is_fixed: &[bool],
        forward: Real,
        _expiry_time: Time,
        r: &[Real],
        _add_params: &[Real],
    ) {
        let mut j = 0;
        if !param_is_fixed[1] {
            values[1] = bounds::BETA_MIN + (bounds::BETA_MAX - bounds::BETA_MIN) * r[j];
            j += 1;
        }
        if !param_is_fixed[0] {
            let mut sigma_i =
                bounds::SIGMA_I_MIN + (bounds::SIGMA_I_MAX - bounds::SIGMA_I_MIN) * r[j];
            j += 1;
            sigma_i *= 1.0 - Self::eps();
            sigma_i += Self::eps() / 2.0;
            values[0] = sigma_i / forward.powf(values[1] - 1.0);
        }
        if !param_is_fixed[2] {
            values[2] = bounds::NU_MIN + (bounds::NU_MAX - bounds::NU_MIN) * r[j];
            j += 1;
        }
        if !param_is_fixed[3] {
            values[3] = bounds::RHO_MIN + (bounds::RHO_MAX - bounds::RHO_MIN) * r[j];
        }
    }

    fn inverse(
        &self,
        y: &Array,
        _param_is_fixed: &[bool],
        _params: &[Real],
        forward: Real,
    ) -> Array {
        let mut x = Array::new(4);
        x[1] = ((y[1] - bounds::BETA_MIN) / (bounds::BETA_MAX - bounds::BETA_MIN) * M_PI
            - M_PI / 2.0)
            .tan();
        x[0] = ((y[0] * forward.powf(y[1] - 1.0) - bounds::SIGMA_I_MIN)
            / (bounds::SIGMA_I_MAX - bounds::SIGMA_I_MIN)
            * M_PI
            - M_PI / 2.0)
            .tan();
        x[2] =
            ((y[2] - bounds::NU_MIN) / (bounds::NU_MAX - bounds::NU_MIN) * M_PI - M_PI / 2.0).tan();
        x[3] = ((y[3] - bounds::RHO_MIN) / (bounds::RHO_MAX - bounds::RHO_MIN) * M_PI - M_PI / 2.0)
            .tan();
        x
    }

    fn direct(&self, x: &Array, param_is_fixed: &[bool], params: &[Real], forward: Real) -> Array {
        let mut y = Array::new(4);
        if param_is_fixed[1] {
            y[1] = params[1];
        } else {
            y[1] = bounds::BETA_MIN
                + (bounds::BETA_MAX - bounds::BETA_MIN) * (x[1].atan() + M_PI / 2.0) / M_PI;
        }
        if param_is_fixed[0] {
            y[0] = params[0];
            let sigma_i = y[0] * forward.powf(y[1] - 1.0);
            if sigma_i < bounds::SIGMA_I_MIN {
                y[1] = 1.0 + (bounds::SIGMA_I_MIN * (1.0 + Self::eps()) / y[0]).ln() / forward.ln();
            }
            if sigma_i > bounds::SIGMA_I_MAX {
                y[1] = 1.0 + (bounds::SIGMA_I_MAX * (1.0 - Self::eps()) / y[0]).ln() / forward.ln();
            }
        } else {
            let sigma_i = bounds::SIGMA_I_MIN
                + (bounds::SIGMA_I_MAX - bounds::SIGMA_I_MIN) * (x[0].atan() + M_PI / 2.0) / M_PI;
            y[0] = sigma_i / forward.powf(y[1] - 1.0);
        }
        if param_is_fixed[2] {
            y[2] = params[2];
        } else {
            y[2] = bounds::NU_MIN
                + (bounds::NU_MAX - bounds::NU_MIN) * (x[2].atan() + M_PI / 2.0) / M_PI;
        }
        if param_is_fixed[3] {
            y[3] = params[3];
        } else {
            y[3] = bounds::RHO_MIN
                + (bounds::RHO_MAX - bounds::RHO_MIN) * (x[3].atan() + M_PI / 2.0) / M_PI;
        }
        y
    }

    fn weight(
        &self,
        strike: Real,
        forward: Real,
        std_dev: Real,
        _add_params: &[Real],
    ) -> Result<Real> {
        black_formula_std_dev_derivative(strike, forward, std_dev, 1.0, 0.0)
    }

    fn instance(
        &self,
        t: Time,
        forward: Real,
        params: &[Real],
        _add_params: &[Real],
    ) -> Result<Box<dyn XabrModelInstance>> {
        Ok(Box::new(NoArbSabrSmileSection::new(
            t,
            forward,
            params,
            0.0,
            VolatilityType::ShiftedLognormal,
        )?))
    }
}

/// No-Arbitrage SABR smile interpolation between discrete volatility points
/// (`QuantLib::NoArbSabrInterpolation`).
#[derive(Debug, Clone)]
pub struct NoArbSabrInterpolation {
    impl_: XabrInterpolationImpl<NoArbSabrSpecs>,
    extrapolate: bool,
}

impl NoArbSabrInterpolation {
    /// Creates a `NoArbSabrInterpolation` (call [`update`](Self::update) to calibrate).
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        t: Time,
        forward: Real,
        alpha: Option<Real>,
        beta: Option<Real>,
        nu: Option<Real>,
        rho: Option<Real>,
        alpha_is_fixed: bool,
        beta_is_fixed: bool,
        nu_is_fixed: bool,
        rho_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
        shift: Real,
    ) -> Result<Self> {
        ql_require!(
            shift == 0.0,
            "NoArbSabrInterpolation for non zero shift not implemented"
        );
        let impl_ = XabrInterpolationImpl::new(
            x,
            y,
            t,
            forward,
            vec![alpha, beta, nu, rho],
            vec![alpha_is_fixed, beta_is_fixed, nu_is_fixed, rho_is_fixed],
            vega_weighted,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
            Vec::new(),
            VolatilityType::ShiftedLognormal,
        )?;
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Option expiry time.
    pub const fn expiry(&self) -> Time {
        self.impl_.coeffs.t
    }

    /// Forward rate/price.
    pub const fn forward(&self) -> Real {
        self.impl_.coeffs.forward
    }

    /// Calibrated $\alpha$.
    pub fn alpha(&self) -> Real {
        self.impl_.coeffs.params[0]
    }

    /// Calibrated $\beta$.
    pub fn beta(&self) -> Real {
        self.impl_.coeffs.params[1]
    }

    /// Calibrated $\nu$.
    pub fn nu(&self) -> Real {
        self.impl_.coeffs.params[2]
    }

    /// Calibrated $\rho$.
    pub fn rho(&self) -> Real {
        self.impl_.coeffs.params[3]
    }

    /// Calibration RMS error.
    pub const fn rms_error(&self) -> Option<Real> {
        self.impl_.coeffs.error
    }

    /// Calibration max error.
    pub const fn max_error(&self) -> Option<Real> {
        self.impl_.coeffs.max_error
    }

    /// Normalized calibration weights.
    pub fn interpolation_weights(&self) -> &[Real] {
        &self.impl_.coeffs.weights
    }

    /// Termination reason from the last calibration.
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.impl_.coeffs.end_criteria
    }
}

impl_interpolation1d_boilerplate!(
    NoArbSabrInterpolation,
    XabrInterpolationImpl<NoArbSabrSpecs>
);

/// No-Arbitrage SABR interpolation factory and traits (`QuantLib::NoArbSabr`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub struct NoArbSabr {
    t: Time,
    forward: Real,
    alpha: Option<Real>,
    beta: Option<Real>,
    nu: Option<Real>,
    rho: Option<Real>,
    alpha_is_fixed: bool,
    beta_is_fixed: bool,
    nu_is_fixed: bool,
    rho_is_fixed: bool,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
}

impl fmt::Debug for NoArbSabr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NoArbSabr")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .finish_non_exhaustive()
    }
}

impl NoArbSabr {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`1`).
    pub const REQUIRED_POINTS: Size = 1;

    /// Creates a fluent [`NoArbSabrBuilder`] for configuring and calibrating parameters.
    pub fn builder(t: Time, forward: Real) -> NoArbSabrBuilder {
        NoArbSabrBuilder::new(t, forward)
    }

    /// Creates a `NoArbSabr` factory.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn new(
        t: Time,
        forward: Real,
        alpha: Option<Real>,
        beta: Option<Real>,
        nu: Option<Real>,
        rho: Option<Real>,
        alpha_is_fixed: bool,
        beta_is_fixed: bool,
        nu_is_fixed: bool,
        rho_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
    ) -> Self {
        Self {
            t,
            forward,
            alpha,
            beta,
            nu,
            rho,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
        }
    }
}

/// Fluent builder for configuring [`NoArbSabr`] and [`NoArbSabrInterpolation`] using [`CalibParam`].
#[derive(Clone)]
pub struct NoArbSabrBuilder {
    t: Time,
    forward: Real,
    alpha: CalibParam,
    beta: CalibParam,
    nu: CalibParam,
    rho: CalibParam,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
}

impl fmt::Debug for NoArbSabrBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NoArbSabrBuilder")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("nu", &self.nu)
            .field("rho", &self.rho)
            .finish_non_exhaustive()
    }
}

impl NoArbSabrBuilder {
    /// Starts a builder with option expiry `t` and forward `forward`.
    #[must_use]
    pub fn new(t: Time, forward: Real) -> Self {
        Self {
            t,
            forward,
            alpha: CalibParam::Free(None),
            beta: CalibParam::Free(None),
            nu: CalibParam::Free(None),
            rho: CalibParam::Free(None),
            vega_weighted: false,
            end_criteria: None,
            opt_method: None,
            error_accept: 0.0020,
            use_max_error: false,
            max_guesses: 50,
        }
    }

    /// Sets $\alpha$ calibration specification.
    #[must_use]
    pub const fn alpha(mut self, alpha: CalibParam) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets $\beta$ calibration specification.
    #[must_use]
    pub const fn beta(mut self, beta: CalibParam) -> Self {
        self.beta = beta;
        self
    }

    /// Sets $\nu$ calibration specification.
    #[must_use]
    pub const fn nu(mut self, nu: CalibParam) -> Self {
        self.nu = nu;
        self
    }

    /// Sets $\rho$ calibration specification.
    #[must_use]
    pub const fn rho(mut self, rho: CalibParam) -> Self {
        self.rho = rho;
        self
    }

    /// Sets whether objective errors are vega-weighted.
    #[must_use]
    pub const fn vega_weighted(mut self, vega_weighted: bool) -> Self {
        self.vega_weighted = vega_weighted;
        self
    }

    /// Sets stopping criteria for optimization.
    #[must_use]
    pub const fn end_criteria(mut self, end_criteria: EndCriteria) -> Self {
        self.end_criteria = Some(end_criteria);
        self
    }

    /// Sets the optimization method.
    #[must_use]
    pub fn opt_method<M: OptimizationMethod + 'static>(mut self, opt_method: M) -> Self {
        self.opt_method = Some(Arc::new(Mutex::new(opt_method)));
        self
    }

    /// Sets the accepted error threshold across guesses.
    #[must_use]
    pub const fn error_accept(mut self, error_accept: Real) -> Self {
        self.error_accept = error_accept;
        self
    }

    /// Sets whether to minimize max error rather than RMS error.
    #[must_use]
    pub const fn use_max_error(mut self, use_max_error: bool) -> Self {
        self.use_max_error = use_max_error;
        self
    }

    /// Sets maximum random starting guesses.
    #[must_use]
    pub const fn max_guesses(mut self, max_guesses: Size) -> Self {
        self.max_guesses = max_guesses;
        self
    }

    /// Builds a [`NoArbSabr`] interpolator factory.
    #[must_use]
    pub fn build(self) -> NoArbSabr {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        NoArbSabr {
            t: self.t,
            forward: self.forward,
            alpha,
            beta,
            nu,
            rho,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            vega_weighted: self.vega_weighted,
            end_criteria: self.end_criteria,
            opt_method: self.opt_method,
            error_accept: self.error_accept,
            use_max_error: self.use_max_error,
            max_guesses: self.max_guesses,
        }
    }

    /// Builds a [`NoArbSabrInterpolation`] over `(x, y)` without running `update()`.
    ///
    /// # Errors
    ///
    /// Returns an error if grid validation or initial SABR parameter validation fails.
    pub fn build_interpolation(self, x: Vec<Real>, y: Vec<Real>) -> Result<NoArbSabrInterpolation> {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        NoArbSabrInterpolation::new(
            x,
            y,
            self.t,
            self.forward,
            alpha,
            beta,
            nu,
            rho,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method,
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
            0.0,
        )
    }
}

impl Interpolator for NoArbSabr {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        let mut interp = NoArbSabrInterpolation::new(
            x,
            y,
            self.t,
            self.forward,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            self.alpha_is_fixed,
            self.beta_is_fixed,
            self.nu_is_fixed,
            self.rho_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
            0.0,
        )?;
        interp.update()?;
        Ok(interp.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(NoArbSabrInterpolation::new(
            x,
            y,
            self.t,
            self.forward,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            self.alpha_is_fixed,
            self.beta_is_fixed,
            self.nu_is_fixed,
            self.rho_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
            0.0,
        )?
        .into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `testAbsorptionMatrix` of QuantLib `test-suite/noarbsabr.cpp`: points
    /// checked against the tabulated number of absorbed paths.
    #[test]
    fn test_absorption_matrix() {
        let forward: Real = 0.03; // does not matter in the end
        // sigma_I, beta, rho, nu, tau, absorptions
        let rows: [(Real, Real, Real, Real, Real, Real); 16] = [
            (1.0, 0.01, 0.75, 0.1, 0.25, 60342.0),
            (0.8, 0.01, 0.75, 0.1, 0.25, 12148.0),
            (0.05, 0.01, 0.75, 0.1, 0.25, 0.0),
            (1.0, 0.01, 0.75, 0.1, 10.0, 1890509.0),
            (0.8, 0.01, 0.75, 0.1, 10.0, 1740233.0),
            (0.05, 0.01, 0.75, 0.1, 10.0, 0.0),
            (1.0, 0.01, 0.75, 0.1, 30.0, 2174176.0),
            (0.8, 0.01, 0.75, 0.1, 30.0, 2090672.0),
            (0.05, 0.01, 0.75, 0.1, 30.0, 31.0),
            (0.35, 0.10, -0.75, 0.1, 0.25, 0.0),
            (0.35, 0.10, -0.75, 0.1, 14.75, 1087841.0),
            (0.35, 0.10, -0.75, 0.1, 30.0, 1406569.0),
            (0.24, 0.90, 0.50, 0.8, 1.25, 27.0),
            (0.24, 0.90, 0.50, 0.8, 25.75, 167541.0),
            (0.05, 0.90, -0.75, 0.8, 2.0, 17.0),
            (0.05, 0.90, -0.75, 0.8, 30.0, 42100.0),
        ];
        for (sigma_i, beta, rho, nu, tau, absorptions) in rows {
            let alpha = sigma_i / forward.powf(beta - 1.0);
            let calculated = D0Interpolator::new(forward, tau, alpha, beta, nu, rho)
                .evaluate()
                .unwrap()
                * bounds::NSIM;
            assert!(
                (calculated - absorptions).abs() <= 0.1,
                "{calculated} absorptions against {absorptions} for sigma_I {sigma_i}, \
                 beta {beta}, rho {rho}, nu {nu}, tau {tau}"
            );
        }
    }
}
