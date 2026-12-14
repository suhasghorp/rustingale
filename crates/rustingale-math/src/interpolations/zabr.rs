//! ZABR smile interpolation matching `ql/math/interpolations/zabrinterpolation.hpp`
//! and `ql/termstructures/volatility/zabr.{hpp,cpp}`.

use crate::array::Array;
use crate::distributions::CumulativeNormalDistribution;
use crate::interpolations::interpolation::{Interpolation, InterpolationImpl, Interpolator};
use crate::interpolations::sabr::validate_sabr_parameters;
use crate::interpolations::xabr::{
    CalibParam, VolatilityType, XabrInterpolationImpl, XabrModelInstance, XabrSpecs,
    black_formula_implied_std_dev, black_formula_std_dev_derivative,
};
use crate::ode::AdaptiveRungeKutta;
use crate::optimization::{EndCriteria, EndCriteriaType, OptimizationMethod};
use rustingale_core::constants::M_PI;
use rustingale_core::{OptionType, Rate, Real, Result, Size, Time, Volatility, close, ql_require};
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

/// Evaluation tag trait for ZABR smile interpolation (`QuantLib::ZabrSmileSection<Evaluation>`).
///
/// This crate has the two short-maturity expansions. The two evaluations that
/// solve a PDE, `ZabrLocalVolatility` and `ZabrFullFd`, are in
/// `rustingale-termstructures`.
pub trait ZabrEvaluation: Send + Sync + Clone + Default + 'static {
    /// Black volatility of `model` at `strike`, whatever quantity the
    /// evaluation itself is based on: it is what a calibration compares with
    /// the quoted volatilities.
    ///
    /// An evaluation that inverts a price returns zero where the price has no
    /// implied volatility, as C++ does. The optimizer then sees a bad fit
    /// instead of an error that would end the calibration.
    ///
    /// # Errors
    /// Returns an error if the model cannot be evaluated at `strike`.
    fn evaluate_volatility(model: &ZabrModel, strike: Rate) -> Result<Volatility>;
}

/// Short-maturity lognormal ZABR evaluation tag (`QuantLib::ZabrShortMaturityLognormal`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrShortMaturityLognormal;

impl ZabrEvaluation for ZabrShortMaturityLognormal {
    fn evaluate_volatility(model: &ZabrModel, strike: Rate) -> Result<Volatility> {
        model.lognormal_volatility(strike.max(1.0e-6))
    }
}

/// Short-maturity normal ZABR evaluation tag (`QuantLib::ZabrShortMaturityNormal`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrShortMaturityNormal;

impl ZabrEvaluation for ZabrShortMaturityNormal {
    fn evaluate_volatility(model: &ZabrModel, strike: Rate) -> Result<Volatility> {
        let std_dev = model.normal_volatility(strike)? * model.expiry_time.sqrt();
        let option_type = if strike >= model.forward {
            OptionType::Call
        } else {
            OptionType::Put
        };
        // Bachelier price of the out-of-the-money option.
        let moneyness = option_type.sign() * (model.forward - strike);
        let standard = CumulativeNormalDistribution::standard();
        let d = moneyness / std_dev;
        let price = moneyness * standard.value(d) + std_dev * standard.derivative(d);
        Ok(black_formula_implied_std_dev(
            option_type,
            strike,
            model.forward,
            price,
            1.0,
            0.0,
            None,
            1.0e-6,
            100,
        )
        .map_or(0.0, |s| s / model.expiry_time.sqrt()))
    }
}

/// ZABR model (Andreasen & Huge, 2011) (`QuantLib::ZabrModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct ZabrModel {
    expiry_time: Time,
    forward: Real,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    gamma: Real,
}

impl ZabrModel {
    /// Creates a new `ZabrModel` with parameters `(alpha, beta, nu, rho, gamma)`.
    pub fn new(
        expiry_time: Time,
        forward: Real,
        alpha: Real,
        beta: Real,
        nu: Real,
        rho: Real,
        gamma: Real,
    ) -> Result<Self> {
        validate_sabr_parameters(alpha, beta, nu, rho)?;
        ql_require!(
            gamma >= 0.0,
            "gamma must be non negative: {gamma} not allowed"
        );
        ql_require!(
            forward >= 0.0,
            "forward must be non negative: {forward} not allowed"
        );
        ql_require!(
            expiry_time > 0.0,
            "expiry time must be positive: {expiry_time} not allowed"
        );
        Ok(Self {
            expiry_time,
            forward,
            alpha,
            beta,
            nu: nu * alpha.powf(1.0 - gamma),
            rho,
            gamma,
        })
    }

    fn y(&self, strike: Real) -> Real {
        if close(self.beta, 1.0) {
            (self.forward / strike).ln() * self.alpha.powf(self.gamma - 2.0)
        } else {
            let num = if strike < 0.0 {
                self.forward.powf(1.0 - self.beta) + (-strike).powf(1.0 - self.beta)
            } else {
                self.forward.powf(1.0 - self.beta) - strike.powf(1.0 - self.beta)
            };
            num * self.alpha.powf(self.gamma - 2.0) / (1.0 - self.beta)
        }
    }

    fn f_ode(&self, y: Real, u: Real) -> Real {
        let a = 1.0
            + (self.gamma - 2.0).powi(2) * self.nu * self.nu * y * y
            + 2.0 * self.rho * (self.gamma - 2.0) * self.nu * y;
        let b = 2.0 * self.rho * (1.0 - self.gamma) * self.nu
            + 2.0 * (1.0 - self.gamma) * (self.gamma - 2.0) * self.nu * self.nu * y;
        let c = (1.0 - self.gamma).powi(2) * self.nu * self.nu;
        (-b * u + (b * b * u * u - 4.0 * a * (c * u * u - 1.0)).sqrt()) / (2.0 * a)
    }

    fn x_vec(&self, strikes: &[Real]) -> Result<Vec<Real>> {
        ql_require!(
            strikes[0] > 0.0 || self.beta < 1.0,
            "strikes must be positive ({}) if beta = 1",
            strikes[0]
        );
        for w in strikes.windows(2) {
            ql_require!(
                w[1] > w[0],
                "strikes must be strictly ascending ({}, {})",
                w[0],
                w[1]
            );
        }

        let rk = AdaptiveRungeKutta::new(1.0e-8, 1.0e-5, 0.0);
        let y_vals: Vec<Real> = strikes.iter().rev().map(|&k| self.y(k)).collect();
        let mut result = vec![0.0; strikes.len()];

        if close(self.gamma, 1.0) {
            for (m, &ym) in y_vals.iter().enumerate() {
                let j = (1.0 + self.nu * self.nu * ym * ym - 2.0 * self.rho * self.nu * ym).sqrt();
                result[y_vals.len() - 1 - m] =
                    ((j + self.nu * ym - self.rho) / (1.0 - self.rho)).ln() / self.nu;
            }
        } else {
            let mut ynz = y_vals.partition_point(|&v| v <= 0.0);
            if ynz > 0 && close(y_vals[ynz - 1], 0.0) {
                ynz -= 1;
            }
            if ynz == y_vals.len() {
                ynz -= 1;
            }

            let ode =
                |y_val: Real, u_val: &[Real]| -> Vec<Real> { vec![self.f_ode(y_val, u_val[0])] };

            let mut y0 = 0.0;
            let mut u0 = 0.0;
            for m in ynz..y_vals.len() {
                let u = rk.integrate(ode, &[u0], y0, y_vals[m])?[0];
                result[y_vals.len() - 1 - m] = u * self.alpha.powf(1.0 - self.gamma);
                u0 = u;
                y0 = y_vals[m];
            }

            y0 = 0.0;
            u0 = 0.0;
            for m in (0..ynz).rev() {
                let u = rk.integrate(ode, &[u0], y0, y_vals[m])?[0];
                result[y_vals.len() - 1 - m] = u * self.alpha.powf(1.0 - self.gamma);
                u0 = u;
                y0 = y_vals[m];
            }
        }
        Ok(result)
    }

    /// Short-maturity lognormal volatility at `strike`.
    pub fn lognormal_volatility(&self, strike: Real) -> Result<Real> {
        let x = self.x_vec(&[strike])?[0];
        if close(strike, self.forward) {
            Ok(self.forward.powf(self.beta - 1.0) * self.alpha)
        } else {
            Ok((self.forward / strike).ln() / x)
        }
    }

    /// Short-maturity normal volatility at `strike`.
    pub fn normal_volatility(&self, strike: Real) -> Result<Real> {
        let x = self.x_vec(&[strike])?[0];
        if close(strike, self.forward) {
            Ok(self.forward.powf(self.beta) * self.alpha)
        } else {
            Ok((self.forward - strike) / x)
        }
    }

    /// Local volatility at forward `f`.
    pub fn local_volatility(&self, f: Real) -> Result<Real> {
        let x = self.x_vec(&[f])?[0];
        Ok(self.alpha * f.abs().powf(self.beta)
            / self.f_ode(self.y(f), self.alpha.powf(self.gamma - 1.0) * x))
    }

    /// Initial volatility `alpha`.
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// Exponent `beta` of the forward.
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// Volatility of volatility, standardized to `nu alpha^(1 - gamma)` so
    /// that the given `nu` has the same meaning for every `gamma`.
    pub const fn standardized_nu(&self) -> Real {
        self.nu
    }

    /// Correlation `rho` of the forward and its volatility.
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Exponent `gamma` of the volatility.
    pub const fn gamma(&self) -> Real {
        self.gamma
    }

    /// Forward rate/price.
    pub const fn forward(&self) -> Real {
        self.forward
    }

    /// Expiry time.
    pub const fn expiry_time(&self) -> Time {
        self.expiry_time
    }
}

/// ZABR smile section wrapper (`QuantLib::ZabrSmileSection<Evaluation>`).
#[derive(Debug, Clone)]
pub struct ZabrSmileSection<E: ZabrEvaluation> {
    model: ZabrModel,
    _marker: PhantomData<E>,
}

impl<E: ZabrEvaluation> ZabrSmileSection<E> {
    /// Creates a new `ZabrSmileSection`.
    pub fn new(time_to_expiry: Time, forward: Rate, zabr_params: &[Real]) -> Result<Self> {
        ql_require!(
            zabr_params.len() >= 5,
            "zabr expects 5 parameters (alpha,beta,nu,rho,gamma) but ({}) given",
            zabr_params.len()
        );
        let model = ZabrModel::new(
            time_to_expiry,
            forward,
            zabr_params[0],
            zabr_params[1],
            zabr_params[2],
            zabr_params[3],
            zabr_params[4],
        )?;
        Ok(Self {
            model,
            _marker: PhantomData,
        })
    }
}

impl<E: ZabrEvaluation> XabrModelInstance for ZabrSmileSection<E> {
    fn volatility(&self, strike: Real, _volatility_type: VolatilityType) -> Result<Real> {
        E::evaluate_volatility(&self.model, strike)
    }

    fn clone_box(&self) -> Box<dyn XabrModelInstance> {
        Box::new(self.clone())
    }
}

/// ZABR model specification for XABR interpolation (`QuantLib::detail::ZabrSpecs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrSpecs<E: ZabrEvaluation>(PhantomData<E>);

impl<E: ZabrEvaluation> ZabrSpecs<E> {
    const fn eps1() -> Real {
        1.0e-7
    }

    const fn eps2() -> Real {
        0.9999
    }
}

impl<E: ZabrEvaluation> XabrSpecs for ZabrSpecs<E> {
    fn dimension(&self) -> Size {
        5
    }

    fn default_values(
        &self,
        params: &mut [Option<Real>],
        resolved: &mut Vec<Real>,
        _param_is_fixed: &mut [bool],
        forward: Real,
        _expiry_time: Time,
        _add_params: &[Real],
    ) {
        let beta = params[1].unwrap_or(0.5);
        let alpha = params[0].unwrap_or_else(|| {
            0.2 * if beta < 0.9999 {
                forward.powf(1.0 - beta)
            } else {
                1.0
            }
        });
        let nu = params[2].unwrap_or_else(|| 0.4_f64.sqrt());
        let rho = params[3].unwrap_or(0.0);
        let gamma = params[4].unwrap_or(1.0);
        params[0] = Some(alpha);
        params[1] = Some(beta);
        params[2] = Some(nu);
        params[3] = Some(rho);
        params[4] = Some(gamma);
        resolved.clear();
        resolved.extend_from_slice(&[alpha, beta, nu, rho, gamma]);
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
            values[1] = (1.0 - 2.0e-6) * r[j] + 1.0e-6;
            j += 1;
        }
        if !param_is_fixed[0] {
            values[0] = (1.0 - 2.0e-6) * r[j] + 1.0e-6;
            j += 1;
            if values[1] < 0.999 {
                values[0] *= forward.powf(1.0 - values[1]);
            }
        }
        if !param_is_fixed[2] {
            values[2] = 1.5 * r[j] + 1.0e-6;
            j += 1;
        }
        if !param_is_fixed[3] {
            values[3] = (2.0 * r[j] - 1.0) * (1.0 - 1.0e-6);
            j += 1;
        }
        if !param_is_fixed[4] {
            values[4] = r[j] * 2.0;
        }
    }

    fn inverse(
        &self,
        y: &Array,
        _param_is_fixed: &[bool],
        _params: &[Real],
        _forward: Real,
    ) -> Array {
        let mut x = Array::new(5);
        let e1 = Self::eps1();
        x[0] = if y[0] < 25.0 + e1 {
            (y[0] - e1).sqrt()
        } else {
            (y[0] - e1 + 25.0) / 10.0
        };
        x[1] = (-y[1].ln()).sqrt();
        x[2] = (M_PI * (y[2] / 5.0 - 0.5)).tan();
        x[3] = (y[3] / Self::eps2()).asin();
        x[4] = (M_PI * (y[4] / 1.9 - 0.5)).tan();
        x
    }

    fn direct(
        &self,
        x: &Array,
        _param_is_fixed: &[bool],
        _params: &[Real],
        _forward: Real,
    ) -> Array {
        let mut y = Array::new(5);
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
        y[2] = (x[2].atan() / M_PI + 0.5) * 5.0;
        y[3] = if x[3].abs() < 2.5 * M_PI {
            e2 * x[3].sin()
        } else {
            e2 * if x[3] > 0.0 { 1.0 } else { -1.0 }
        };
        y[4] = (x[4].atan() / M_PI + 0.5) * 1.9;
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
        Ok(Box::new(ZabrSmileSection::<E>::new(t, forward, params)?))
    }
}

/// ZABR smile interpolation between discrete volatility points (`QuantLib::ZabrInterpolation`).
#[derive(Debug, Clone)]
pub struct ZabrInterpolation<E: ZabrEvaluation> {
    impl_: XabrInterpolationImpl<ZabrSpecs<E>>,
    extrapolate: bool,
}

impl<E: ZabrEvaluation> ZabrInterpolation<E> {
    /// Creates a `ZabrInterpolation` (call [`update`](Self::update) to calibrate).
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
        gamma: Option<Real>,
        alpha_is_fixed: bool,
        beta_is_fixed: bool,
        nu_is_fixed: bool,
        rho_is_fixed: bool,
        gamma_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
    ) -> Result<Self> {
        let impl_ = XabrInterpolationImpl::new(
            x,
            y,
            t,
            forward,
            vec![alpha, beta, nu, rho, gamma],
            vec![
                alpha_is_fixed,
                beta_is_fixed,
                nu_is_fixed,
                rho_is_fixed,
                gamma_is_fixed,
            ],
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

    /// Calibrated $\gamma$.
    pub fn gamma(&self) -> Real {
        self.impl_.coeffs.params[4]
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

impl<E: ZabrEvaluation> ZabrInterpolation<E> {
    /// Converts this interpolation into a polymorphic [`Interpolation`] handle.
    pub fn into_interpolation(self) -> Interpolation {
        let mut interp = Interpolation::from_impl(Box::new(self.impl_));
        if self.extrapolate {
            crate::interpolations::extrapolation::Extrapolator::enable_extrapolation(&mut interp);
        }
        interp
    }

    /// Enables extrapolation.
    pub fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    /// Disables extrapolation.
    pub fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    /// Returns `true` if extrapolation is enabled.
    pub const fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }

    /// Evaluates the interpolated volatility at `x`.
    pub fn value(&self, x: Real) -> Result<Real> {
        self.value_with_extrapolation(x, false)
    }

    /// Evaluates the interpolated volatility at `x`, optionally allowing extrapolation.
    pub fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        crate::interpolations::interpolation::check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.impl_.x_min(),
            self.impl_.x_max(),
            self.impl_.is_in_range(x),
        )?;
        self.impl_.value(x)
    }

    /// Calibrates the ZABR parameters.
    pub fn update(&mut self) -> Result<()> {
        self.impl_.update()
    }
}

/// ZABR interpolation factory and traits (`QuantLib::Zabr`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub struct Zabr<E: ZabrEvaluation> {
    t: Time,
    forward: Real,
    alpha: Option<Real>,
    beta: Option<Real>,
    nu: Option<Real>,
    rho: Option<Real>,
    gamma: Option<Real>,
    alpha_is_fixed: bool,
    beta_is_fixed: bool,
    nu_is_fixed: bool,
    rho_is_fixed: bool,
    gamma_is_fixed: bool,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
    _marker: PhantomData<E>,
}

impl<E: ZabrEvaluation> fmt::Debug for Zabr<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zabr")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .finish_non_exhaustive()
    }
}

impl<E: ZabrEvaluation> Zabr<E> {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`1`).
    pub const REQUIRED_POINTS: Size = 1;

    /// Creates a `Zabr` factory.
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
        gamma: Option<Real>,
        alpha_is_fixed: bool,
        beta_is_fixed: bool,
        nu_is_fixed: bool,
        rho_is_fixed: bool,
        gamma_is_fixed: bool,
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
            gamma,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            gamma_is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
            _marker: PhantomData,
        }
    }

    /// Creates a fluent [`ZabrBuilder`] for configuring and calibrating parameters.
    #[must_use]
    pub fn builder(t: Time, forward: Real) -> ZabrBuilder<E> {
        ZabrBuilder::new(t, forward)
    }
}

/// Fluent builder for configuring [`Zabr`] and [`ZabrInterpolation`] using [`CalibParam`].
#[derive(Clone)]
pub struct ZabrBuilder<E: ZabrEvaluation> {
    t: Time,
    forward: Real,
    alpha: CalibParam,
    beta: CalibParam,
    nu: CalibParam,
    rho: CalibParam,
    gamma: CalibParam,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
    _marker: PhantomData<E>,
}

impl<E: ZabrEvaluation> fmt::Debug for ZabrBuilder<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZabrBuilder")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("nu", &self.nu)
            .field("rho", &self.rho)
            .field("gamma", &self.gamma)
            .finish_non_exhaustive()
    }
}

impl<E: ZabrEvaluation> ZabrBuilder<E> {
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
            gamma: CalibParam::Fixed(1.0),
            vega_weighted: false,
            end_criteria: None,
            opt_method: None,
            error_accept: 0.0020,
            use_max_error: false,
            max_guesses: 50,
            _marker: PhantomData,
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

    /// Sets $\gamma$ calibration specification.
    #[must_use]
    pub const fn gamma(mut self, gamma: CalibParam) -> Self {
        self.gamma = gamma;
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

    /// Builds a [`Zabr`] interpolator factory.
    #[must_use]
    pub fn build(self) -> Zabr<E> {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        let (gamma, gamma_is_fixed) = self.gamma.into_parts();
        Zabr {
            t: self.t,
            forward: self.forward,
            alpha,
            beta,
            nu,
            rho,
            gamma,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            gamma_is_fixed,
            vega_weighted: self.vega_weighted,
            end_criteria: self.end_criteria,
            opt_method: self.opt_method,
            error_accept: self.error_accept,
            use_max_error: self.use_max_error,
            max_guesses: self.max_guesses,
            _marker: PhantomData,
        }
    }

    /// Builds a [`ZabrInterpolation`] over `(x, y)` without running `update()`.
    ///
    /// # Errors
    ///
    /// Returns an error if grid validation or initial parameter validation fails.
    pub fn build_interpolation(self, x: Vec<Real>, y: Vec<Real>) -> Result<ZabrInterpolation<E>> {
        let (alpha, alpha_is_fixed) = self.alpha.into_parts();
        let (beta, beta_is_fixed) = self.beta.into_parts();
        let (nu, nu_is_fixed) = self.nu.into_parts();
        let (rho, rho_is_fixed) = self.rho.into_parts();
        let (gamma, gamma_is_fixed) = self.gamma.into_parts();
        ZabrInterpolation::new(
            x,
            y,
            self.t,
            self.forward,
            alpha,
            beta,
            nu,
            rho,
            gamma,
            alpha_is_fixed,
            beta_is_fixed,
            nu_is_fixed,
            rho_is_fixed,
            gamma_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method,
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
        )
    }
}

impl<E: ZabrEvaluation> Interpolator for Zabr<E> {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        let mut interp = ZabrInterpolation::<E>::new(
            x,
            y,
            self.t,
            self.forward,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            self.gamma,
            self.alpha_is_fixed,
            self.beta_is_fixed,
            self.nu_is_fixed,
            self.rho_is_fixed,
            self.gamma_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
        )?;
        interp.update()?;
        Ok(interp.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(ZabrInterpolation::<E>::new(
            x,
            y,
            self.t,
            self.forward,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            self.gamma,
            self.alpha_is_fixed,
            self.beta_is_fixed,
            self.nu_is_fixed,
            self.rho_is_fixed,
            self.gamma_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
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
