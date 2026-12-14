//! SABR volatility functions and 1-D SABR smile interpolation matching
//! `ql/math/interpolations/sabrinterpolation.hpp` and `ql/termstructures/volatility/sabr.{hpp,cpp}`.

use crate::array::Array;
use crate::interpolations::interpolation::{
    Interpolation, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::interpolations::xabr::{
    CalibParam, VolatilityType, XabrInterpolationImpl, XabrModelInstance, XabrSpecs,
    black_formula_std_dev_derivative,
};
use crate::optimization::{EndCriteria, EndCriteriaType, OptimizationMethod};
use rustingale_core::constants::M_PI;
use rustingale_core::{QL_EPSILON, Rate, Real, Result, Size, Time, Volatility, close, ql_require};
use std::fmt;
use std::sync::{Arc, Mutex};

/// Validates SABR model parameters (`QuantLib::validateSabrParameters`).
pub fn validate_sabr_parameters(alpha: Real, beta: Real, nu: Real, rho: Real) -> Result<()> {
    ql_require!(alpha > 0.0, "alpha must be positive: {alpha} not allowed");
    ql_require!(
        (0.0..=1.0).contains(&beta),
        "beta must be in (0.0, 1.0): {beta} not allowed"
    );
    ql_require!(nu >= 0.0, "nu must be non negative: {nu} not allowed");
    ql_require!(
        rho * rho < 1.0,
        "rho square must be less than one: {rho} not allowed"
    );
    Ok(())
}

/// Evaluates Hagan (2002) lognormal SABR implied volatility without parameter validation
/// (`QuantLib::unsafeSabrLogNormalVolatility`).
pub fn unsafe_sabr_lognormal_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
) -> Real {
    let one_minus_beta = 1.0 - beta;
    let a = (forward * strike).powf(one_minus_beta);
    let sqrt_a = a.sqrt();
    let log_m = if close(forward, strike) {
        let eps = (forward - strike) / strike;
        eps - 0.5 * eps * eps
    } else {
        (forward / strike).ln()
    };
    let z = (nu / alpha) * sqrt_a * log_m;
    let b = 1.0 - 2.0 * rho * z + z * z;
    let c = one_minus_beta * one_minus_beta * log_m * log_m;
    let tmp = (b.sqrt() + z - rho) / (1.0 - rho);
    let xx = tmp.ln();
    let d_big = sqrt_a * (1.0 + c / 24.0 + c * c / 1920.0);
    let d = 1.0
        + expiry_time
            * (one_minus_beta * one_minus_beta * alpha * alpha / (24.0 * a)
                + 0.25 * rho * beta * nu * alpha / sqrt_a
                + (2.0 - 3.0 * rho * rho) * (nu * nu / 24.0));

    let multiplier = if (z * z).abs() > QL_EPSILON * 10.0 {
        z / xx
    } else {
        1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
    };
    (alpha / d_big) * multiplier * d
}

/// Evaluates normal SABR implied volatility without parameter validation
/// (`QuantLib::unsafeSabrNormalVolatility`).
pub fn unsafe_sabr_normal_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
) -> Real {
    let one_minus_beta = 1.0 - beta;
    let minus_beta = -beta;
    let a = (forward * strike).powf(one_minus_beta);
    let sqrt_a = a.sqrt();
    let log_m = if close(forward, strike) {
        let eps = (forward - strike) / strike;
        eps - 0.5 * eps * eps
    } else {
        (forward / strike).ln()
    };
    let z = (nu / alpha) * sqrt_a * log_m;
    let b = 1.0 - 2.0 * rho * z + z * z;
    let c = one_minus_beta * one_minus_beta * log_m * log_m;
    let d_sq = log_m * log_m;
    let tmp = (b.sqrt() + z - rho) / (1.0 - rho);
    let xx = tmp.ln();
    let e_1 = 1.0 + d_sq / 24.0 + d_sq * d_sq / 1920.0;
    let e_2 = 1.0 + c / 24.0 + c * c / 1920.0;
    let e = e_1 / e_2;
    let d = 1.0
        + expiry_time
            * (minus_beta * (2.0 - beta) * alpha * alpha / (24.0 * a)
                + 0.25 * rho * beta * nu * alpha / sqrt_a
                + (2.0 - 3.0 * rho * rho) * (nu * nu / 24.0));

    let multiplier = if (z * z).abs() > QL_EPSILON * 10.0 {
        z / xx
    } else {
        1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
    };
    let f_term = alpha * (forward * strike).powf(beta / 2.0);
    f_term * e * multiplier * d
}

/// Evaluates SABR volatility without parameter validation (`QuantLib::unsafeSabrVolatility`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn unsafe_sabr_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    volatility_type: VolatilityType,
) -> Real {
    match volatility_type {
        VolatilityType::Normal => {
            unsafe_sabr_normal_volatility(strike, forward, expiry_time, alpha, beta, nu, rho)
        }
        VolatilityType::ShiftedLognormal => {
            unsafe_sabr_lognormal_volatility(strike, forward, expiry_time, alpha, beta, nu, rho)
        }
    }
}

/// Evaluates shifted SABR volatility without parameter validation
/// (`QuantLib::unsafeShiftedSabrVolatility`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn unsafe_shifted_sabr_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    shift: Real,
    volatility_type: VolatilityType,
) -> Real {
    unsafe_sabr_volatility(
        strike + shift,
        forward + shift,
        expiry_time,
        alpha,
        beta,
        nu,
        rho,
        volatility_type,
    )
}

/// Evaluates SABR volatility with parameter validation (`QuantLib::sabrVolatility`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn sabr_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    volatility_type: VolatilityType,
) -> Result<Real> {
    ql_require!(
        strike > 0.0,
        "strike must be positive: {strike} not allowed"
    );
    ql_require!(
        forward > 0.0,
        "at the money forward rate must be positive: {forward} not allowed"
    );
    ql_require!(
        expiry_time >= 0.0,
        "expiry time must be non-negative: {expiry_time} not allowed"
    );
    validate_sabr_parameters(alpha, beta, nu, rho)?;
    Ok(unsafe_sabr_volatility(
        strike,
        forward,
        expiry_time,
        alpha,
        beta,
        nu,
        rho,
        volatility_type,
    ))
}

/// Evaluates shifted SABR volatility with parameter validation
/// (`QuantLib::shiftedSabrVolatility`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn shifted_sabr_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    shift: Real,
    volatility_type: VolatilityType,
) -> Result<Real> {
    ql_require!(
        strike + shift > 0.0,
        "strike+shift must be positive: {strike}+{shift} not allowed"
    );
    ql_require!(
        forward + shift > 0.0,
        "at the money forward rate + shift must be positive: {forward} {shift} not allowed"
    );
    ql_require!(
        expiry_time >= 0.0,
        "expiry time must be non-negative: {expiry_time} not allowed"
    );
    validate_sabr_parameters(alpha, beta, nu, rho)?;
    Ok(unsafe_shifted_sabr_volatility(
        strike,
        forward,
        expiry_time,
        alpha,
        beta,
        nu,
        rho,
        shift,
        volatility_type,
    ))
}

/// Evaluates Le Floc'h-Kennedy (2014) smooth SABR expansion (`QuantLib::sabrFlochKennedyVolatility`).
pub fn sabr_floch_kennedy_volatility(
    strike: Rate,
    forward: Rate,
    expiry_time: Time,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
) -> Real {
    let f = forward;
    let t = expiry_time;
    let y = |k: Real| -> Real { -1.0 / (1.0 - beta) * (f.powf(1.0 - beta) - k.powf(1.0 - beta)) };
    let d_int = |k: Real| -> Real {
        let yk = y(k);
        let z = nu / alpha * yk;
        (((1.0 + 2.0 * rho * z + z * z).sqrt() - rho - z) / (1.0 - rho)).ln() / nu
    };
    let d_fn = |k: Real| -> Real {
        let yk = y(k);
        (alpha * alpha + 2.0 * alpha * rho * nu * yk + (nu * yk) * (nu * yk)).sqrt() * k.powf(beta)
    };
    let omega0 = |k: Real| -> Real { (f / k).ln() / d_int(k) };

    let m = f / strike;
    if m > 1.0025 || m < 0.9975 {
        let w0 = omega0(strike);
        let di = d_int(strike);
        w0 * (1.0 + 0.25 * rho * nu * alpha * (strike.powf(beta) - f.powf(beta)) / (strike - f) * t)
            - w0 / (di * di) * (w0.ln() + 0.5 * (f * strike / (d_fn(f) * d_fn(strike))).ln()) * t
    } else {
        let f2 = f * f;
        let alpha2 = alpha * alpha;
        let rho2 = rho * rho;
        let kmf = strike - f;
        (alpha
            * f.powf(-3.0 + beta)
            * (alpha2 * (-1.0 + beta) * (-1.0 + beta) * f.powf(2.0 * beta) * t
                + 6.0 * alpha * beta * nu * f.powf(1.0 + beta) * rho * t
                + f2 * (24.0 + nu * nu * (2.0 - 3.0 * rho2) * t)))
            / 24.0
            + (3.0 * alpha2 * alpha * (-1.0 + beta).powi(3) * f.powf(3.0 * beta) * t
                + 3.0
                    * alpha2
                    * (-1.0 + beta)
                    * (-1.0 + 5.0 * beta)
                    * nu
                    * f.powf(1.0 + 2.0 * beta)
                    * rho
                    * t
                + nu * f2 * f * rho * (24.0 + nu * nu * (-4.0 + 3.0 * rho2) * t)
                + alpha
                    * f.powf(2.0 + beta)
                    * (24.0 * (-1.0 + beta)
                        + nu * nu * (2.0 * (-1.0 + beta) + 3.0 * (1.0 + beta) * rho2) * t))
                / (48.0 * f2 * f2)
                * kmf
            + (f.powf(-5.0 - beta)
                * (alpha2
                    * alpha2
                    * (-1.0 + beta).powi(3)
                    * (-209.0 + 119.0 * beta)
                    * f.powf(4.0 * beta)
                    * t
                    + 30.0
                        * alpha2
                        * alpha
                        * (-1.0 + beta)
                        * (9.0 + beta * (-37.0 + 18.0 * beta))
                        * nu
                        * f.powf(1.0 + 3.0 * beta)
                        * rho
                        * t
                    - 30.0
                        * alpha
                        * nu
                        * f.powf(3.0 + beta)
                        * rho
                        * (24.0
                            + nu * nu
                                * (-4.0 * (1.0 + beta) + 3.0 * (1.0 + 2.0 * beta) * rho2)
                                * t)
                    + 10.0
                        * alpha2
                        * f.powf(2.0 + 2.0 * beta)
                        * (24.0 * (-4.0 + beta) * (-1.0 + beta)
                            + nu * nu
                                * (2.0 * (-1.0 + beta) * (-7.0 + 4.0 * beta)
                                    + 3.0 * (-4.0 + beta * (-7.0 + 5.0 * beta)) * rho2)
                                * t)
                    + nu * nu
                        * f2
                        * f2
                        * (480.0 - 720.0 * rho2
                            + nu * nu * (-64.0 + 75.0 * rho2 * (4.0 - 3.0 * rho2)) * t)))
                / (2880.0 * alpha)
                * kmf
                * kmf
    }
}

/// Real roots of cubic equation `a*x^3 + b*x^2 + c*x + d = 0` in non-decreasing order
/// (`NaN` for unused entries when there is only 1 real root), matching `boost::math::tools::cubic_roots`.
fn cubic_roots(a: Real, b: Real, c: Real, d: Real) -> (Real, Real, Real) {
    if a == 0.0 {
        if b == 0.0 {
            if c == 0.0 {
                return (Real::NAN, Real::NAN, Real::NAN);
            }
            return (-d / c, Real::NAN, Real::NAN);
        }
        let disc = c * c - 4.0 * b * d;
        if disc < 0.0 {
            return (Real::NAN, Real::NAN, Real::NAN);
        }
        let sq = disc.sqrt();
        let mut r1 = (-c - sq) / (2.0 * b);
        let mut r2 = (-c + sq) / (2.0 * b);
        if r1 > r2 {
            std::mem::swap(&mut r1, &mut r2);
        }
        return (r1, r2, Real::NAN);
    }

    let p = b / a;
    let q = c / a;
    let r = d / a;
    let p3 = p / 3.0;
    let big_a = q - p * p3;
    let big_b = (2.0 * p * p * p - 9.0 * p * q + 27.0 * r) / 27.0;
    let half_b = 0.5 * big_b;
    let third_a = big_a / 3.0;
    let delta = half_b * half_b + third_a * third_a * third_a;

    let polish = |mut x: Real| -> Real {
        for _ in 0..3 {
            let f = ((a * x + b) * x + c) * x + d;
            let df = (3.0 * a * x + 2.0 * b) * x + c;
            if df.abs() > 1e-30 {
                x -= f / df;
            }
        }
        x
    };

    if delta > 0.0 {
        let sq = delta.sqrt();
        let u = if half_b >= 0.0 {
            -(half_b + sq).cbrt()
        } else {
            (-half_b + sq).cbrt()
        };
        let v = if u == 0.0 { 0.0 } else { -third_a / u };
        let r1 = polish(u + v - p3);
        (r1, Real::NAN, Real::NAN)
    } else if big_a == 0.0 {
        let r1 = polish(-p3);
        (r1, r1, r1)
    } else {
        let rho = 2.0 * (-third_a).sqrt();
        let cos_arg = (3.0 * big_b / (big_a * rho)).clamp(-1.0, 1.0);
        let theta = cos_arg.acos() / 3.0;
        let tau = 2.0 * M_PI / 3.0;
        let mut roots = [
            polish(rho * theta.cos() - p3),
            polish(rho * (theta - tau).cos() - p3),
            polish(rho * (theta - 2.0 * tau).cos() - p3),
        ];
        roots.sort_by(Real::total_cmp);
        (roots[0], roots[1], roots[2])
    }
}

fn smallest_positive_root(c1: Real, c2: Real, c3: Real, c4: Real) -> Result<Real> {
    let (r1, r2, r3) = cubic_roots(c1, c2, c3, c4);
    if r3.is_nan() {
        ql_require!(r1 > 0.0, "no positive root");
        Ok(r1)
    } else {
        ql_require!(r3 > 0.0, "no positive root");
        Ok(if r1 > 0.0 {
            r1
        } else if r2 > 0.0 {
            r2
        } else {
            r3
        })
    }
}

/// Initial guess for SABR calibration using Le Floc'h and Kennedy (2014)
/// (`QuantLib::sabrGuess`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn sabr_guess(
    k_m: Real,
    vol_m: Volatility,
    k_0: Real,
    vol_0: Volatility,
    k_p: Real,
    vol_p: Volatility,
    forward: Rate,
    expiry_time: Time,
    beta: Real,
    shift: Real,
    volatility_type: VolatilityType,
) -> Result<[Real; 4]> {
    let f = forward;
    let b = shift;
    let t = expiry_time;

    let z_m = ((k_m + b) / (f + b)).ln();
    let z_0 = ((k_0 + b) / (f + b)).ln();
    let z_p = ((k_p + b) / (f + b)).ln();

    let w_m = 1.0 / ((z_m - z_0) * (z_m - z_p));
    let w_0 = 1.0 / ((z_0 - z_m) * (z_0 - z_p));
    let w_p = 1.0 / ((z_p - z_m) * (z_p - z_0));

    let sigma_0 = z_0 * z_p * w_m * vol_m + z_m * z_p * w_0 * vol_0 + z_m * z_0 * w_p * vol_p;
    let sigma_1 =
        -(z_0 + z_p) * w_m * vol_m - (z_m + z_p) * w_0 * vol_0 - (z_m + z_0) * w_p * vol_p;
    let sigma_2 = 2.0 * w_m * vol_m + 2.0 * w_0 * vol_0 + 2.0 * w_p * vol_p;

    match volatility_type {
        VolatilityType::ShiftedLognormal => {
            let mut alpha = sigma_0 * (f + b).powf(1.0 - beta);
            let nu2 = 3.0 * sigma_0 * sigma_2
                - 0.5 * (1.0 - beta) * (1.0 - beta) * sigma_0 * sigma_0
                + 1.5 * (2.0 * sigma_1 + (1.0 - beta) * sigma_0).powi(2);
            let (nu, rho) = if nu2 > 0.0 {
                let nu = nu2.sqrt();
                let rho = (1.0 / nu) * (2.0 * sigma_1 + (1.0 - beta) * sigma_0);
                (nu, rho)
            } else {
                let expr = 2.0 * sigma_1 + (1.0 - beta) * sigma_0;
                let rho = if expr > 0.0 {
                    1.0
                } else if expr < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let nu = (1.0 / rho) * expr;
                (nu, rho)
            };

            let c1 = (1.0 - beta).powi(2) * t / (24.0 * (f + b).powf(2.0 - 2.0 * beta));
            let c2 = rho * beta * nu * t / (4.0 * (f + b).powf(1.0 - beta));
            let c3 = 1.0 + ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu * t;
            let c4 = -sigma_0 * (f + b).powf(1.0 - beta);

            if let Ok(root) = smallest_positive_root(c1, c2, c3, c4) {
                alpha = root;
            }
            Ok([alpha, beta, nu, rho])
        }
        VolatilityType::Normal => {
            let mut alpha = sigma_0 * (f + b).powf(-beta);
            let nu2 = (1.0 / ((f + b) * (f + b)))
                * (3.0 * sigma_0 * sigma_2
                    - f64::midpoint(beta * beta, beta) * sigma_0 * sigma_0
                    - 3.0 * sigma_0 * (sigma_1 - 0.5 * beta * sigma_0)
                    + 1.5 * (2.0 * sigma_1 - beta * sigma_0).powi(2));
            let (nu, rho) = if nu2 > 0.0 {
                let nu = nu2.sqrt();
                let rho = (1.0 / (nu * (f + b))) * (2.0 * sigma_1 - beta * sigma_0);
                (nu, rho)
            } else {
                let expr = (1.0 / (f + b)) * (2.0 * sigma_1 - beta * sigma_0);
                let rho = if expr > 0.0 {
                    1.0
                } else if expr < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let nu = (1.0 / (rho * (f + b))) * (2.0 * sigma_1 - beta * sigma_0);
                (nu, rho)
            };

            let c1 = (beta * beta - 2.0 * beta) * t / (24.0 * (f + b).powf(2.0 - 2.0 * beta));
            let c2 = rho * beta * nu * t / (4.0 * (f + b).powf(1.0 - beta));
            let c3 = 1.0 + ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu * t;
            let c4 = -sigma_0 * (f + b).powf(-beta);

            if let Ok(root) = smallest_positive_root(c1, c2, c3, c4) {
                alpha = root;
            }
            Ok([alpha, beta, nu, rho])
        }
    }
}

#[derive(Debug, Clone)]
struct SabrWrapper {
    t: Time,
    forward: Real,
    params: [Real; 4],
    shift: Real,
}

impl SabrWrapper {
    fn new(t: Time, forward: Real, params: &[Real], add_params: &[Real]) -> Result<Self> {
        let shift = add_params.first().copied().unwrap_or(0.0);
        ql_require!(
            forward + shift > 0.0,
            "forward+shift must be positive: {forward} with shift {shift} not allowed"
        );
        validate_sabr_parameters(params[0], params[1], params[2], params[3])?;
        Ok(Self {
            t,
            forward,
            params: [params[0], params[1], params[2], params[3]],
            shift,
        })
    }
}

impl XabrModelInstance for SabrWrapper {
    fn volatility(&self, strike: Real, volatility_type: VolatilityType) -> Result<Real> {
        shifted_sabr_volatility(
            strike,
            self.forward,
            self.t,
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
            self.shift,
            volatility_type,
        )
    }

    fn clone_box(&self) -> Box<dyn XabrModelInstance> {
        Box::new(self.clone())
    }
}

/// SABR model specification for XABR interpolation (`QuantLib::detail::SABRSpecs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SabrSpecs;

impl SabrSpecs {
    const fn eps1() -> Real {
        1.0e-7
    }

    const fn eps2() -> Real {
        0.9999
    }
}

impl XabrSpecs for SabrSpecs {
    fn dimension(&self) -> Size {
        4
    }

    fn default_values(
        &self,
        params: &mut [Option<Real>],
        resolved: &mut Vec<Real>,
        _param_is_fixed: &mut [bool],
        forward: Real,
        _expiry_time: Time,
        add_params: &[Real],
    ) {
        let shift = add_params.first().copied().unwrap_or(0.0);
        let beta = params[1].unwrap_or(0.5);
        let alpha = params[0].unwrap_or_else(|| {
            0.2 * if beta < 0.9999 {
                (forward + shift).powf(1.0 - beta)
            } else {
                1.0
            }
        });
        let nu = params[2].unwrap_or_else(|| 0.4_f64.sqrt());
        let rho = params[3].unwrap_or(0.0);
        params[0] = Some(alpha);
        params[1] = Some(beta);
        params[2] = Some(nu);
        params[3] = Some(rho);
        resolved.clear();
        resolved.extend_from_slice(&[alpha, beta, nu, rho]);
    }

    fn guess(
        &self,
        values: &mut Array,
        param_is_fixed: &[bool],
        forward: Real,
        _expiry_time: Time,
        r: &[Real],
        add_params: &[Real],
    ) {
        let mut j = 0;
        if !param_is_fixed[1] {
            values[1] = (1.0 - 2.0e-6) * r[j] + 1.0e-6;
            j += 1;
        }
        if !param_is_fixed[0] {
            values[0] = (1.0 - 2.0e-6) * r[j] + 1.0e-6;
            j += 1;
            if values[1] < 0.999 {
                let shift = add_params.first().copied().unwrap_or(0.0);
                values[0] *= (forward + shift).powf(1.0 - values[1]);
            }
        }
        if !param_is_fixed[2] {
            values[2] = 1.5 * r[j] + 1.0e-6;
            j += 1;
        }
        if !param_is_fixed[3] {
            values[3] = (2.0 * r[j] - 1.0) * (1.0 - 1.0e-6);
        }
    }

    fn inverse(
        &self,
        y: &Array,
        _param_is_fixed: &[bool],
        _params: &[Real],
        _forward: Real,
    ) -> Array {
        let mut x = Array::new(4);
        let e1 = Self::eps1();
        x[0] = if y[0] < 25.0 + e1 {
            (y[0] - e1).sqrt()
        } else {
            (y[0] - e1 + 25.0) / 10.0
        };
        x[1] = (-y[1].ln()).sqrt();
        x[2] = if y[2] < 25.0 + e1 {
            (y[2] - e1).sqrt()
        } else {
            (y[2] - e1 + 25.0) / 10.0
        };
        x[3] = (y[3] / Self::eps2()).asin();
        x
    }

    fn direct(
        &self,
        x: &Array,
        _param_is_fixed: &[bool],
        _params: &[Real],
        _forward: Real,
    ) -> Array {
        let mut y = Array::new(4);
        let e1 = Self::eps1();
        let e2 = Self::eps2();
        y[0] = if x[0].abs() < 5.0 {
            x[0] * x[0] + e1
        } else {
            (10.0 * x[0].abs() - 25.0) + e1
        };
        y[1] = if x[1].abs() < (-e1.ln()).sqrt() {
            (-(x[1] * x[1])).exp()
        } else {
            e1
        };
        y[2] = if x[2].abs() < 5.0 {
            x[2] * x[2] + e1
        } else {
            (10.0 * x[2].abs() - 25.0) + e1
        };
        y[3] = if x[3].abs() < 2.5 * M_PI {
            e2 * x[3].sin()
        } else {
            e2 * if x[3] > 0.0 { 1.0 } else { -1.0 }
        };
        y
    }

    fn weight(
        &self,
        strike: Real,
        forward: Real,
        std_dev: Real,
        add_params: &[Real],
    ) -> Result<Real> {
        let shift = add_params.first().copied().unwrap_or(0.0);
        black_formula_std_dev_derivative(strike, forward, std_dev, 1.0, shift)
    }

    fn instance(
        &self,
        t: Time,
        forward: Real,
        params: &[Real],
        add_params: &[Real],
    ) -> Result<Box<dyn XabrModelInstance>> {
        Ok(Box::new(SabrWrapper::new(t, forward, params, add_params)?))
    }
}

/// SABR smile interpolation between discrete volatility points (`QuantLib::SABRInterpolation`).
#[derive(Debug, Clone)]
pub struct SabrInterpolation {
    impl_: XabrInterpolationImpl<SabrSpecs>,
    extrapolate: bool,
}

impl SabrInterpolation {
    /// Creates a `SabrInterpolation` (matching C++ `SABRInterpolation`, calibration runs when
    /// [`update`](Self::update) is called).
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
        volatility_type: VolatilityType,
    ) -> Result<Self> {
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
            vec![shift],
            volatility_type,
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

    /// Calibration RMS error (after `update()`).
    pub const fn rms_error(&self) -> Option<Real> {
        self.impl_.coeffs.error
    }

    /// Calibration max error (after `update()`).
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

impl_interpolation1d_boilerplate!(SabrInterpolation, XabrInterpolationImpl<SabrSpecs>);

/// SABR interpolation factory and traits (`QuantLib::SABR`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub struct Sabr {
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
    volatility_type: VolatilityType,
}

impl fmt::Debug for Sabr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sabr")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .field("shift", &self.shift)
            .finish_non_exhaustive()
    }
}

impl Sabr {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`1`).
    pub const REQUIRED_POINTS: Size = 1;

    /// Creates a `Sabr` factory.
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
        shift: Real,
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
            shift,
            volatility_type: VolatilityType::ShiftedLognormal,
        }
    }

    /// Creates a fluent [`SabrBuilder`] for configuring and calibrating SABR parameters.
    pub fn builder(t: Time, forward: Real) -> SabrBuilder {
        SabrBuilder::new(t, forward)
    }
}

/// Fluent builder for configuring [`Sabr`] and [`SabrInterpolation`] using [`CalibParam`].
#[derive(Clone)]
pub struct SabrBuilder {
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
    shift: Real,
    volatility_type: VolatilityType,
}

impl fmt::Debug for SabrBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SabrBuilder")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("nu", &self.nu)
            .field("rho", &self.rho)
            .field("shift", &self.shift)
            .finish_non_exhaustive()
    }
}

impl SabrBuilder {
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
            shift: 0.0,
            volatility_type: VolatilityType::ShiftedLognormal,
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

    /// Sets shifted-lognormal displacement.
    #[must_use]
    pub const fn shift(mut self, shift: Real) -> Self {
        self.shift = shift;
        self
    }

    /// Sets volatility quoting type.
    #[must_use]
    pub const fn volatility_type(mut self, volatility_type: VolatilityType) -> Self {
        self.volatility_type = volatility_type;
        self
    }

    /// Builds a [`Sabr`] interpolator factory.
    #[must_use]
    pub fn build(self) -> Sabr {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        Sabr {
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
            shift: self.shift,
            volatility_type: self.volatility_type,
        }
    }

    /// Builds a [`SabrInterpolation`] over `(x, y)` without running `update()`.
    ///
    /// # Errors
    ///
    /// Returns an error if grid validation or initial SABR parameter validation fails.
    pub fn build_interpolation(self, x: Vec<Real>, y: Vec<Real>) -> Result<SabrInterpolation> {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        SabrInterpolation::new(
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
            self.shift,
            self.volatility_type,
        )
    }
}

impl Interpolator for Sabr {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        let mut interp = SabrInterpolation::new(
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
            self.shift,
            self.volatility_type,
        )?;
        interp.update()?;
        Ok(interp.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(SabrInterpolation::new(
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
            self.shift,
            self.volatility_type,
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
