//! 1-factor Linear Gauss-Markov (LGM1F) parametrizations.
//!
//! Mirrors `qle/models/irlgm1fparametrization.hpp`, `irlgm1fconstantparametrization.hpp`,
//! `irlgm1fpiecewiseconstantparametrization.hpp`,
//! `irlgm1fpiecewiseconstanthullwhiteadaptor.hpp`, and `irlgm1fpiecewiselinearparametrization.hpp`.

use crate::models::parametrization::{
    DEFAULT_DIFF_H, DEFAULT_DIFF_H2, Parametrization, PiecewiseConstantHelper1,
    PiecewiseConstantHelper2, PiecewiseConstantHelper3, PiecewiseConstantHelper11, diff_tl,
    diff_tl2, diff_tm2, diff_tr, diff_tr2,
};
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::integrals::{Integrator, PiecewiseIntegral};
use rustingale_math::optimization::Constraint;
use rustingale_models::calibration::Parameter;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// Common interface for 1-factor LGM parametrizations (`QuantExt::IrLgm1fParametrization`).
///
/// Defined by $\zeta(t) = \int_0^t \alpha(s)^2\,ds$ and $H(t)$.
pub trait IrLgm1fParametrization: Parametrization {
    /// Cumulative integrated variance $\zeta(t)$ (with $\zeta(0) = 0, \zeta'(t) \ge 0$).
    fn zeta(&self, t: Time) -> Real;

    /// State-to-short-rate/bond loading function $H(t)$.
    fn h(&self, t: Time) -> Real;

    /// Model volatility $\alpha(t)$ (defaults to central difference of $\zeta$).
    fn alpha(&self, t: Time) -> Real {
        let dz = (self.zeta(diff_tr(t)) - self.zeta(diff_tl(t))) / DEFAULT_DIFF_H;
        dz.max(0.0).sqrt() / self.scaling()
    }

    /// First derivative $H'(t)$ (defaults to central difference of $H$).
    fn h_prime(&self, t: Time) -> Real {
        self.scaling() * (self.h(diff_tr(t)) - self.h(diff_tl(t))) / DEFAULT_DIFF_H
    }

    /// Second derivative $H''(t)$ (defaults to second central difference of $H$).
    fn h_prime2(&self, t: Time) -> Real {
        self.scaling()
            * (self.h(diff_tr2(t)) - 2.0 * self.h(diff_tm2(t)) + self.h(diff_tl2(t)))
            / (DEFAULT_DIFF_H2 * DEFAULT_DIFF_H2)
    }

    /// Equivalent Hull-White instantaneous short-rate volatility $\sigma_{HW}(t) = H'(t)\alpha(t)$.
    fn hull_white_sigma(&self, t: Time) -> Real {
        self.h_prime(t) * self.alpha(t)
    }

    /// Equivalent Hull-White mean reversion $\kappa(t) = -H''(t)/H'(t)$.
    fn kappa(&self, t: Time) -> Real {
        -self.h_prime2(t) / self.h_prime(t)
    }

    /// Underlying yield term structure.
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure>;

    /// Model invariance shift applied to $H(t)$.
    fn shift(&self) -> Real;

    /// Sets the model invariance shift applied to $H(t)$.
    fn set_shift(&mut self, shift: Real);

    /// Model invariance scaling applied to $H$ and $\zeta$.
    fn scaling(&self) -> Real;

    /// Sets the model invariance scaling applied to $H$ and $\zeta$.
    fn set_scaling(&mut self, scaling: Real);

    /// Evaluates $\int_0^t \alpha^2(u) H^n(u)\,du$.
    fn zetan(&self, n: usize, t: Time, integrator: &Arc<dyn Integrator>) -> Result<Real>;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn IrLgm1fParametrization>;
}

#[derive(Debug)]
struct ZetaNCache {
    cache: Mutex<HashMap<(usize, u64), Real>>,
}

impl Clone for ZetaNCache {
    fn clone(&self) -> Self {
        let cloned = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        Self {
            cache: Mutex::new(cloned),
        }
    }
}

impl Default for ZetaNCache {
    fn default() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
        }
    }
}

impl ZetaNCache {
    fn clear(&self) {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    fn eval(
        &self,
        p: &dyn IrLgm1fParametrization,
        n: usize,
        t: Time,
        integrator: &Arc<dyn Integrator>,
    ) -> Result<Real> {
        let key = (n, if t == 0.0 { 0.0_f64.to_bits() } else { t.to_bits() });
        {
            let guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(&v) = guard.get(&key) {
                return Ok(v);
            }
        }
        let mut times = Vec::new();
        for i in 0..p.number_of_parameters() {
            times.extend_from_slice(p.parameter_times(i));
        }
        let pw = PiecewiseIntegral::new(Arc::clone(integrator), times, true)?;
        let n_i32 = i32::try_from(n).unwrap_or(i32::MAX);
        let v = pw.integrate_fn(|s| p.alpha(s).powi(2) * p.h(s).powi(n_i32), 0.0, t)?;
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, v);
        Ok(v)
    }
}

/// Constant-parameter LGM1F parametrization (`QuantExt::IrLgm1fConstantParametrization`).
#[derive(Clone)]
pub struct IrLgm1fConstantParametrization {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    shift: Real,
    scaling: Real,
    alpha: Parameter,
    kappa: Parameter,
    zero_kappa_cutoff: Real,
    zetan_cache: ZetaNCache,
}

impl fmt::Debug for IrLgm1fConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrLgm1fConstantParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shift", &self.shift)
            .field("scaling", &self.scaling)
            .finish_non_exhaustive()
    }
}

impl IrLgm1fConstantParametrization {
    /// Creates a constant LGM1F parametrization with volatility `alpha` and mean reversion `kappa`.
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        alpha: Real,
        kappa: Real,
        name: Option<String>,
    ) -> Result<Self> {
        let nm = match name {
            Some(n) => n,
            None => currency.code()?.to_owned(),
        };
        let mut alpha_p = Parameter::new(
            1,
            Arc::new(rustingale_models::calibration::parameter::NullParameterImpl),
            Arc::new(rustingale_math::optimization::NoConstraint),
        );
        let mut kappa_p = Parameter::new(
            1,
            Arc::new(rustingale_models::calibration::parameter::NullParameterImpl),
            Arc::new(rustingale_math::optimization::NoConstraint),
        );
        alpha_p.set_param(0, alpha.sqrt())?;
        kappa_p.set_param(0, kappa)?;
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shift: 0.0,
            scaling: 1.0,
            alpha: alpha_p,
            kappa: kappa_p,
            zero_kappa_cutoff: 1.0e-6,
            zetan_cache: ZetaNCache::default(),
        })
    }
}

impl Parametrization for IrLgm1fConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.alpha),
            1 => Some(&self.kappa),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.alpha),
            1 => Some(&mut self.kappa),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        if i == 0 { x * x } else { x }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        if i == 0 { y.sqrt() } else { y }
    }

    fn update(&mut self) {
        self.zetan_cache.clear();
    }
}

impl IrLgm1fParametrization for IrLgm1fConstantParametrization {
    fn zeta(&self, t: Time) -> Real {
        let a = self.direct(0, self.alpha.params().as_slice()[0]);
        a * a * t / (self.scaling * self.scaling)
    }

    fn h(&self, t: Time) -> Real {
        let k = self.kappa.params().as_slice()[0];
        if k.abs() < self.zero_kappa_cutoff {
            self.scaling * t + self.shift
        } else {
            self.scaling * (1.0 - (-k * t).exp()) / k + self.shift
        }
    }

    fn alpha(&self, _t: Time) -> Real {
        self.direct(0, self.alpha.params().as_slice()[0]) / self.scaling
    }

    fn kappa(&self, _t: Time) -> Real {
        self.kappa.params().as_slice()[0]
    }

    fn h_prime(&self, t: Time) -> Real {
        let k = self.kappa.params().as_slice()[0];
        self.scaling * (-k * t).exp()
    }

    fn h_prime2(&self, t: Time) -> Real {
        let k = self.kappa.params().as_slice()[0];
        -self.scaling * k * (-k * t).exp()
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn shift(&self) -> Real {
        self.shift
    }

    fn set_shift(&mut self, shift: Real) {
        self.shift = shift;
    }

    fn scaling(&self) -> Real {
        self.scaling
    }

    fn set_scaling(&mut self, scaling: Real) {
        self.scaling = scaling;
    }

    fn zetan(&self, n: usize, t: Time, integrator: &Arc<dyn Integrator>) -> Result<Real> {
        self.zetan_cache.eval(self, n, t, integrator)
    }

    fn clone_box(&self) -> Box<dyn IrLgm1fParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant Hagan LGM1F parametrization (`QuantExt::IrLgm1fPiecewiseConstantParametrization`).
#[derive(Clone)]
pub struct IrLgm1fPiecewiseConstantParametrization {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    shift: Real,
    scaling: Real,
    helper_alpha: PiecewiseConstantHelper1,
    helper_kappa: PiecewiseConstantHelper2,
    zetan_cache: ZetaNCache,
}

impl fmt::Debug for IrLgm1fPiecewiseConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrLgm1fPiecewiseConstantParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shift", &self.shift)
            .field("scaling", &self.scaling)
            .finish_non_exhaustive()
    }
}

impl IrLgm1fPiecewiseConstantParametrization {
    /// Creates a piecewise-constant parametrization from time grids `alpha_times` and `kappa_times`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt IrLgm1fPiecewiseConstantParametrization signature")]
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper_alpha = PiecewiseConstantHelper1::new(alpha_times, alpha_constraint, true, false)?;
        let helper_kappa = PiecewiseConstantHelper2::new(kappa_times, kappa_constraint)?;
        Self::from_helpers(currency, term_structure, helper_alpha, helper_kappa, alpha, kappa, name)
    }

    /// Creates a piecewise-constant parametrization from date grids `alpha_dates` and `kappa_dates`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt IrLgm1fPiecewiseConstantParametrization signature")]
    pub fn from_dates(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        alpha_dates: &[Date],
        alpha: &[Real],
        kappa_dates: &[Date],
        kappa: &[Real],
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper_alpha = PiecewiseConstantHelper1::from_dates(
            alpha_dates,
            term_structure.as_ref(),
            alpha_constraint,
            true,
            false,
        )?;
        let helper_kappa = PiecewiseConstantHelper2::from_dates(
            kappa_dates,
            term_structure.as_ref(),
            kappa_constraint,
        )?;
        Self::from_helpers(currency, term_structure, helper_alpha, helper_kappa, alpha, kappa, name)
    }

    fn from_helpers(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        mut helper_alpha: PiecewiseConstantHelper1,
        mut helper_kappa: PiecewiseConstantHelper2,
        alpha: &[Real],
        kappa: &[Real],
        name: Option<String>,
    ) -> Result<Self> {
        ql_require!(
            helper_alpha.t().len() + 1 == alpha.len(),
            "alpha size ({}) inconsistent with times size ({})",
            alpha.len(),
            helper_alpha.t().len()
        );
        ql_require!(
            helper_kappa.t().len() + 1 == kappa.len(),
            "kappa size ({}) inconsistent with times size ({})",
            kappa.len(),
            helper_kappa.t().len()
        );
        for (i, &a) in alpha.iter().enumerate() {
            let inv = helper_alpha.inverse(a);
            helper_alpha.p_mut().set_param(i, inv)?;
        }
        for (i, &k) in kappa.iter().enumerate() {
            let inv = helper_kappa.inverse(k);
            helper_kappa.p_mut().set_param(i, inv)?;
        }
        helper_alpha.update();
        helper_kappa.update();
        let nm = match name {
            Some(n) => n,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shift: 0.0,
            scaling: 1.0,
            helper_alpha,
            helper_kappa,
            zetan_cache: ZetaNCache::default(),
        })
    }
}

impl Parametrization for IrLgm1fPiecewiseConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        match i {
            0 => self.helper_alpha.t(),
            1 => self.helper_kappa.t(),
            _ => &[],
        }
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(self.helper_alpha.p()),
            1 => Some(self.helper_kappa.p()),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(self.helper_alpha.p_mut()),
            1 => Some(self.helper_kappa.p_mut()),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        if i == 0 {
            self.helper_alpha.direct(x)
        } else {
            self.helper_kappa.direct(x)
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        if i == 0 {
            self.helper_alpha.inverse(y)
        } else {
            self.helper_kappa.inverse(y)
        }
    }

    fn update(&mut self) {
        self.zetan_cache.clear();
        self.helper_alpha.update();
        self.helper_kappa.update();
    }
}

impl IrLgm1fParametrization for IrLgm1fPiecewiseConstantParametrization {
    fn zeta(&self, t: Time) -> Real {
        self.helper_alpha.int_y_sqr(t) / (self.scaling * self.scaling)
    }

    fn h(&self, t: Time) -> Real {
        self.scaling * self.helper_kappa.int_exp_m_int_y(t) + self.shift
    }

    fn alpha(&self, t: Time) -> Real {
        self.helper_alpha.y(t) / self.scaling
    }

    fn kappa(&self, t: Time) -> Real {
        self.helper_kappa.y(t)
    }

    fn h_prime(&self, t: Time) -> Real {
        self.scaling * self.helper_kappa.exp_m_int_y(t)
    }

    fn h_prime2(&self, t: Time) -> Real {
        -self.scaling * self.helper_kappa.exp_m_int_y(t) * self.kappa(t)
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn shift(&self) -> Real {
        self.shift
    }

    fn set_shift(&mut self, shift: Real) {
        self.shift = shift;
    }

    fn scaling(&self) -> Real {
        self.scaling
    }

    fn set_scaling(&mut self, scaling: Real) {
        self.scaling = scaling;
    }

    fn zetan(&self, n: usize, t: Time, integrator: &Arc<dyn Integrator>) -> Result<Real> {
        self.zetan_cache.eval(self, n, t, integrator)
    }

    fn clone_box(&self) -> Box<dyn IrLgm1fParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant Hull-White adaptor in LGM1F coordinates
/// (`QuantExt::IrLgm1fPiecewiseConstantHullWhiteAdaptor`).
#[derive(Clone)]
pub struct IrLgm1fPiecewiseConstantHullWhiteAdaptor {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    shift: Real,
    scaling: Real,
    helper3: PiecewiseConstantHelper3,
    helper2: PiecewiseConstantHelper2,
    zetan_cache: ZetaNCache,
}

impl fmt::Debug for IrLgm1fPiecewiseConstantHullWhiteAdaptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrLgm1fPiecewiseConstantHullWhiteAdaptor")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shift", &self.shift)
            .field("scaling", &self.scaling)
            .finish_non_exhaustive()
    }
}

impl IrLgm1fPiecewiseConstantHullWhiteAdaptor {
    /// Creates an adaptor from piecewise-constant Hull-White `sigma` and `kappa` grids.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt IrLgm1fPiecewiseConstantHullWhiteAdaptor signature")]
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        sigma_times: Vec<Real>,
        sigma: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        name: Option<String>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper3 =
            PiecewiseConstantHelper3::new(sigma_times, kappa_times, sigma_constraint, kappa_constraint)?;
        Self::from_helper3(currency, term_structure, helper3, sigma, kappa, name)
    }

    /// Creates an adaptor from date grids `sigma_dates` and `kappa_dates`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt IrLgm1fPiecewiseConstantHullWhiteAdaptor signature")]
    pub fn from_dates(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        sigma_dates: &[Date],
        sigma: &[Real],
        kappa_dates: &[Date],
        kappa: &[Real],
        name: Option<String>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper3 = PiecewiseConstantHelper3::from_dates(
            sigma_dates,
            kappa_dates,
            term_structure.as_ref(),
            sigma_constraint,
            kappa_constraint,
        )?;
        Self::from_helper3(currency, term_structure, helper3, sigma, kappa, name)
    }

    fn from_helper3(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        mut helper3: PiecewiseConstantHelper3,
        sigma: &[Real],
        kappa: &[Real],
        name: Option<String>,
    ) -> Result<Self> {
        ql_require!(
            helper3.t1().len() + 1 == sigma.len(),
            "sigma size ({}) inconsistent with times size ({})",
            sigma.len(),
            helper3.t1().len()
        );
        ql_require!(
            helper3.t2().len() + 1 == kappa.len(),
            "kappa size ({}) inconsistent with times size ({})",
            kappa.len(),
            helper3.t2().len()
        );
        for (i, &s) in sigma.iter().enumerate() {
            let inv = helper3.inverse1(s);
            helper3.p1_mut().set_param(i, inv)?;
        }
        for (i, &k) in kappa.iter().enumerate() {
            let inv = helper3.inverse2(k);
            helper3.p2_mut().set_param(i, inv)?;
        }
        helper3.update();
        let helper2 = PiecewiseConstantHelper2::from_existing(
            helper3.t2().to_vec(),
            helper3.p2().clone(),
        );
        let nm = match name {
            Some(n) => n,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shift: 0.0,
            scaling: 1.0,
            helper3,
            helper2,
            zetan_cache: ZetaNCache::default(),
        })
    }

    fn sync_helper2_from_helper3(&mut self) {
        let p2_arr = self.helper3.p2().params().clone();
        let _ = self.helper2.p_mut().set_params(p2_arr);
    }
}

impl Parametrization for IrLgm1fPiecewiseConstantHullWhiteAdaptor {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        match i {
            0 => self.helper3.t1(),
            1 => self.helper2.t(),
            _ => &[],
        }
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(self.helper3.p1()),
            1 => Some(self.helper2.p()),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(self.helper3.p1_mut()),
            1 => Some(self.helper3.p2_mut()),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        if i == 0 {
            self.helper3.direct1(x)
        } else {
            self.helper2.direct(x)
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        if i == 0 {
            self.helper3.inverse1(y)
        } else {
            self.helper2.inverse(y)
        }
    }

    fn update(&mut self) {
        self.zetan_cache.clear();
        self.helper3.update();
        self.sync_helper2_from_helper3();
        self.helper2.update();
    }
}

impl IrLgm1fParametrization for IrLgm1fPiecewiseConstantHullWhiteAdaptor {
    fn zeta(&self, t: Time) -> Real {
        self.helper3.int_y1_sqr_exp_2_int_y2(t) / (self.scaling * self.scaling)
    }

    fn h(&self, t: Time) -> Real {
        self.scaling * self.helper2.int_exp_m_int_y(t) + self.shift
    }

    fn alpha(&self, t: Time) -> Real {
        self.hull_white_sigma(t) / self.h_prime(t) / self.scaling
    }

    fn kappa(&self, t: Time) -> Real {
        self.helper2.y(t)
    }

    fn h_prime(&self, t: Time) -> Real {
        self.scaling * self.helper2.exp_m_int_y(t)
    }

    fn h_prime2(&self, t: Time) -> Real {
        -self.scaling * self.helper2.exp_m_int_y(t) * self.kappa(t)
    }

    fn hull_white_sigma(&self, t: Time) -> Real {
        self.helper3.y1(t)
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn shift(&self) -> Real {
        self.shift
    }

    fn set_shift(&mut self, shift: Real) {
        self.shift = shift;
    }

    fn scaling(&self) -> Real {
        self.scaling
    }

    fn set_scaling(&mut self, scaling: Real) {
        self.scaling = scaling;
    }

    fn zetan(&self, n: usize, t: Time, integrator: &Arc<dyn Integrator>) -> Result<Real> {
        self.zetan_cache.eval(self, n, t, integrator)
    }

    fn clone_box(&self) -> Box<dyn IrLgm1fParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-linear LGM1F parametrization (`QuantExt::IrLgm1fPiecewiseLinearParametrization`).
#[derive(Clone)]
pub struct IrLgm1fPiecewiseLinearParametrization {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    shift: Real,
    scaling: Real,
    helper11: PiecewiseConstantHelper11,
    zetan_cache: ZetaNCache,
}

impl fmt::Debug for IrLgm1fPiecewiseLinearParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrLgm1fPiecewiseLinearParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shift", &self.shift)
            .field("scaling", &self.scaling)
            .finish_non_exhaustive()
    }
}

impl IrLgm1fPiecewiseLinearParametrization {
    /// Creates a piecewise-linear parametrization with `alpha` and `h` grids.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt IrLgm1fPiecewiseLinearParametrization signature")]
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        h_times: Vec<Real>,
        h: &[Real],
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        h_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let mut helper11 =
            PiecewiseConstantHelper11::new(alpha_times, h_times, alpha_constraint, h_constraint)?;
        ql_require!(
            helper11.helper1().t().len() + 1 == alpha.len(),
            "alpha size ({}) inconsistent with times size ({})",
            alpha.len(),
            helper11.helper1().t().len()
        );
        ql_require!(
            helper11.helper2().t().len() + 1 == h.len(),
            "h size ({}) inconsistent with times size ({})",
            h.len(),
            helper11.helper2().t().len()
        );
        for (i, &a) in alpha.iter().enumerate() {
            let inv = helper11.helper1().inverse(a);
            helper11.helper1_mut().p_mut().set_param(i, inv)?;
        }
        for (i, &hv) in h.iter().enumerate() {
            let inv = helper11.helper2().inverse(hv);
            helper11.helper2_mut().p_mut().set_param(i, inv)?;
        }
        helper11.helper1_mut().update();
        helper11.helper2_mut().update();
        let nm = match name {
            Some(n) => n,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shift: 0.0,
            scaling: 1.0,
            helper11,
            zetan_cache: ZetaNCache::default(),
        })
    }
}

impl Parametrization for IrLgm1fPiecewiseLinearParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        match i {
            0 => self.helper11.helper1().t(),
            1 => self.helper11.helper2().t(),
            _ => &[],
        }
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(self.helper11.helper1().p()),
            1 => Some(self.helper11.helper2().p()),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(self.helper11.helper1_mut().p_mut()),
            1 => Some(self.helper11.helper2_mut().p_mut()),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        if i == 0 {
            self.helper11.helper1().direct(x)
        } else {
            self.helper11.helper2().direct(x)
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        if i == 0 {
            self.helper11.helper1().inverse(y)
        } else {
            self.helper11.helper2().inverse(y)
        }
    }

    fn update(&mut self) {
        self.zetan_cache.clear();
        self.helper11.helper1_mut().update();
        self.helper11.helper2_mut().update();
    }
}

impl IrLgm1fParametrization for IrLgm1fPiecewiseLinearParametrization {
    fn zeta(&self, t: Time) -> Real {
        self.helper11.helper1().int_y_sqr(t) / (self.scaling * self.scaling)
    }

    fn h(&self, t: Time) -> Real {
        self.scaling * self.helper11.helper2().int_y_sqr(t) + self.shift
    }

    fn alpha(&self, t: Time) -> Real {
        self.helper11.helper1().y(t) / self.scaling
    }

    fn kappa(&self, _t: Time) -> Real {
        0.0
    }

    fn h_prime(&self, t: Time) -> Real {
        self.scaling * self.helper11.helper2().y(t)
    }

    fn h_prime2(&self, _t: Time) -> Real {
        0.0
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn shift(&self) -> Real {
        self.shift
    }

    fn set_shift(&mut self, shift: Real) {
        self.shift = shift;
    }

    fn scaling(&self) -> Real {
        self.scaling
    }

    fn set_scaling(&mut self, scaling: Real) {
        self.scaling = scaling;
    }

    fn zetan(&self, n: usize, t: Time, integrator: &Arc<dyn Integrator>) -> Result<Real> {
        self.zetan_cache.eval(self, n, t, integrator)
    }

    fn clone_box(&self) -> Box<dyn IrLgm1fParametrization> {
        Box::new(self.clone())
    }
}
