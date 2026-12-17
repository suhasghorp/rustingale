//! Dodgson-Kainth (DK) inflation model parametrizations and inflation-growth utilities
//! (`QuantExt::InfDkParametrization`, `QuantExt::inflationGrowth`).
//!
//! Uses explicit term-structure base/reference dates with zero global state.

use crate::models::parametrization::{
    Parametrization, PiecewiseConstantHelper1, PiecewiseConstantHelper2, PiecewiseConstantHelper3,
    PiecewiseConstantHelper11, ZERO_CUTOFF,
};
use rustingale_core::{Real, Result, Size, Time, close_enough, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::optimization::{Constraint, NoConstraint};
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_termstructures::inflation::{ZeroInflationTermStructure, inflation_year_fraction};
use rustingale_time::{Date, DayCounter};
use std::fmt;
use std::sync::Arc;

/// Returns the largest date `d` such that `dc.year_fraction(ref_date, d) <= t`
/// (`QuantExt::lowerDate`).
pub fn lower_date(t: Real, ref_date: Date, dc: &DayCounter) -> Result<Date> {
    if close_enough(t, 0.0) {
        return Ok(ref_date);
    }
    let mut d = ref_date.checked_add_days((t * 365.25) as i32)?;
    let mut tmp = dc.year_fraction(ref_date, d);
    let mut done = false;
    let mut attempts = 0_usize;
    while (tmp < t || close_enough(tmp, t)) && attempts < 10_000 {
        attempts += 1;
        d = d.checked_add_days(1)?;
        tmp = dc.year_fraction(ref_date, d);
        done = true;
    }
    ql_require!(
        attempts < 10_000,
        "lower_date({t}, {ref_date}) could not converge"
    );
    if done {
        return d.checked_add_days(-1);
    }
    while tmp > t && !close_enough(tmp, t) && attempts < 10_000 {
        attempts += 1;
        d = d.checked_add_days(-1)?;
        tmp = dc.year_fraction(ref_date, d);
        done = true;
    }
    ql_require!(
        attempts < 10_000 && done,
        "lower_date({t}, {ref_date}) could not converge"
    );
    Ok(d)
}

/// Evaluates the deterministic inflation growth factor $P_r(0, t) / P_n(0, t)$
/// (`QuantExt::inflationGrowth`).
///
/// Accounts for the publication lag `ts.base_date() .. ts.reference_date()` in the
/// simulation day counter `grid_dc` (or `ts.day_counter()` if omitted).
pub fn inflation_growth(
    ts: &dyn ZeroInflationTermStructure,
    t: Time,
    grid_dc: Option<&DayCounter>,
) -> Result<Real> {
    let ts_dc = ts.day_counter();
    let effective_dc = grid_dc.unwrap_or(ts_dc);
    let lag = inflation_year_fraction(
        ts.frequency(),
        true,
        effective_dc,
        ts.base_date(),
        ts.reference_date(),
    )?;
    let effective_obs_time = t - lag;
    let effective_obs_date = lower_date(effective_obs_time, ts.reference_date(), effective_dc)?;
    let obs_time = ts_dc.year_fraction(ts.reference_date(), effective_obs_date);
    let zero_rate = ts.zero_rate_time(obs_time, true)?;
    let tau = ts_dc.year_fraction(ts.base_date(), effective_obs_date);
    Ok((1.0 + zero_rate).powf(tau))
}

/// Shared LGM1F mathematical kernel (constant, piecewise constant, piecewise linear,
/// or piecewise Hull-White adaptor) used by DK inflation, JY real rates, and LGM1F credit.
#[derive(Debug, Clone)]
pub(crate) enum Lgm1fKernel {
    Constant {
        alpha: Parameter,
        kappa: Parameter,
        shift: Real,
        scaling: Real,
    },
    PiecewiseConstant {
        helper_alpha: PiecewiseConstantHelper1,
        helper_kappa: PiecewiseConstantHelper2,
        shift: Real,
        scaling: Real,
    },
    PiecewiseLinear {
        helper11: PiecewiseConstantHelper11,
        shift: Real,
        scaling: Real,
    },
    HullWhiteAdaptor {
        helper3: PiecewiseConstantHelper3,
        helper2: PiecewiseConstantHelper2,
        shift: Real,
        scaling: Real,
    },
}

impl Lgm1fKernel {
    pub(crate) fn constant(alpha: Real, kappa: Real) -> Result<Self> {
        let mut alpha_p = Parameter::new(
            1,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        let mut kappa_p = Parameter::new(
            1,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        alpha_p.set_param(0, alpha.sqrt())?;
        kappa_p.set_param(0, kappa)?;
        Ok(Self::Constant {
            alpha: alpha_p,
            kappa: kappa_p,
            shift: 0.0,
            scaling: 1.0,
        })
    }

    pub(crate) fn piecewise_constant(
        alpha_times: Vec<Real>,
        alpha: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        alpha_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let mut helper_alpha = PiecewiseConstantHelper1::new(alpha_times, alpha_constraint, true, false)?;
        let mut helper_kappa = PiecewiseConstantHelper2::new(kappa_times, kappa_constraint)?;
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
        Ok(Self::PiecewiseConstant {
            helper_alpha,
            helper_kappa,
            shift: 0.0,
            scaling: 1.0,
        })
    }

    pub(crate) fn piecewise_linear(
        alpha_times: Vec<Real>,
        alpha: &[Real],
        h_times: Vec<Real>,
        h: &[Real],
        alpha_constraint: Option<Arc<dyn Constraint>>,
        h_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let mut helper11 = PiecewiseConstantHelper11::new(alpha_times, h_times, alpha_constraint, h_constraint)?;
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
        Ok(Self::PiecewiseLinear {
            helper11,
            shift: 0.0,
            scaling: 1.0,
        })
    }

    pub(crate) fn hw_adaptor(
        sigma_times: Vec<Real>,
        sigma: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        sigma_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let mut helper3 = PiecewiseConstantHelper3::new(
            sigma_times,
            kappa_times,
            sigma_constraint,
            kappa_constraint,
        )?;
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
        Ok(Self::HullWhiteAdaptor {
            helper3,
            helper2,
            shift: 0.0,
            scaling: 1.0,
        })
    }

    pub(crate) fn zeta(&self, t: Time) -> Real {
        match self {
            Self::Constant { alpha, scaling, .. } => {
                let a = self.direct(0, alpha.params().as_slice()[0]);
                a * a * t / (scaling * scaling)
            }
            Self::PiecewiseConstant { helper_alpha, scaling, .. } => {
                helper_alpha.int_y_sqr(t) / (scaling * scaling)
            }
            Self::PiecewiseLinear { helper11, scaling, .. } => {
                helper11.helper1().int_y_sqr(t) / (scaling * scaling)
            }
            Self::HullWhiteAdaptor { helper3, scaling, .. } => {
                helper3.int_y1_sqr_exp_2_int_y2(t) / (scaling * scaling)
            }
        }
    }

    pub(crate) fn h(&self, t: Time) -> Real {
        match self {
            Self::Constant { kappa, shift, scaling, .. } => {
                let k = kappa.params().as_slice()[0];
                if k.abs() < ZERO_CUTOFF {
                    scaling * t + shift
                } else {
                    scaling * (1.0 - (-k * t).exp()) / k + shift
                }
            }
            Self::PiecewiseConstant { helper_kappa, shift, scaling, .. } => {
                scaling * helper_kappa.int_exp_m_int_y(t) + shift
            }
            Self::PiecewiseLinear { helper11, shift, scaling, .. } => {
                scaling * helper11.helper2().int_y_sqr(t) + shift
            }
            Self::HullWhiteAdaptor { helper2, shift, scaling, .. } => {
                scaling * helper2.int_exp_m_int_y(t) + shift
            }
        }
    }

    pub(crate) fn alpha(&self, t: Time) -> Real {
        match self {
            Self::Constant { alpha, scaling, .. } => {
                self.direct(0, alpha.params().as_slice()[0]) / scaling
            }
            Self::PiecewiseConstant { helper_alpha, scaling, .. } => {
                helper_alpha.y(t) / scaling
            }
            Self::PiecewiseLinear { helper11, scaling, .. } => {
                helper11.helper1().y(t) / scaling
            }
            Self::HullWhiteAdaptor { helper3, helper2, scaling, .. } => {
                let hw_sigma = helper3.y1(t);
                let hp = scaling * helper2.exp_m_int_y(t);
                hw_sigma / hp / scaling
            }
        }
    }

    pub(crate) fn kappa(&self, t: Time) -> Real {
        match self {
            Self::Constant { kappa, .. } => kappa.params().as_slice()[0],
            Self::PiecewiseConstant { helper_kappa, .. } => helper_kappa.y(t),
            Self::PiecewiseLinear { .. } => 0.0,
            Self::HullWhiteAdaptor { helper2, .. } => helper2.y(t),
        }
    }

    pub(crate) fn h_prime(&self, t: Time) -> Real {
        match self {
            Self::Constant { kappa, scaling, .. } => {
                let k = kappa.params().as_slice()[0];
                scaling * (-k * t).exp()
            }
            Self::PiecewiseConstant { helper_kappa, scaling, .. } => {
                scaling * helper_kappa.exp_m_int_y(t)
            }
            Self::PiecewiseLinear { helper11, scaling, .. } => {
                scaling * helper11.helper2().y(t)
            }
            Self::HullWhiteAdaptor { helper2, scaling, .. } => {
                scaling * helper2.exp_m_int_y(t)
            }
        }
    }

    pub(crate) fn h_prime2(&self, t: Time) -> Real {
        match self {
            Self::Constant { kappa, scaling, .. } => {
                let k = kappa.params().as_slice()[0];
                -scaling * k * (-k * t).exp()
            }
            Self::PiecewiseConstant { .. } | Self::HullWhiteAdaptor { .. } => {
                -self.h_prime(t) * self.kappa(t)
            }
            Self::PiecewiseLinear { .. } => 0.0,
        }
    }

    pub(crate) fn shift(&self) -> Real {
        match self {
            Self::Constant { shift, .. }
            | Self::PiecewiseConstant { shift, .. }
            | Self::PiecewiseLinear { shift, .. }
            | Self::HullWhiteAdaptor { shift, .. } => *shift,
        }
    }

    pub(crate) fn set_shift(&mut self, val: Real) {
        match self {
            Self::Constant { shift, .. }
            | Self::PiecewiseConstant { shift, .. }
            | Self::PiecewiseLinear { shift, .. }
            | Self::HullWhiteAdaptor { shift, .. } => *shift = val,
        }
    }

    pub(crate) fn scaling(&self) -> Real {
        match self {
            Self::Constant { scaling, .. }
            | Self::PiecewiseConstant { scaling, .. }
            | Self::PiecewiseLinear { scaling, .. }
            | Self::HullWhiteAdaptor { scaling, .. } => *scaling,
        }
    }

    pub(crate) fn set_scaling(&mut self, val: Real) {
        match self {
            Self::Constant { scaling, .. }
            | Self::PiecewiseConstant { scaling, .. }
            | Self::PiecewiseLinear { scaling, .. }
            | Self::HullWhiteAdaptor { scaling, .. } => *scaling = val,
        }
    }

    pub(crate) fn parameter_times(&self, i: Size) -> &[Real] {
        match (self, i) {
            (Self::PiecewiseConstant { helper_alpha, .. }, 0) => helper_alpha.t(),
            (Self::PiecewiseConstant { helper_kappa, .. }, 1) => helper_kappa.t(),
            (Self::PiecewiseLinear { helper11, .. }, 0) => helper11.helper1().t(),
            (Self::PiecewiseLinear { helper11, .. }, 1) => helper11.helper2().t(),
            (Self::HullWhiteAdaptor { helper3, .. }, 0) => helper3.t1(),
            (Self::HullWhiteAdaptor { helper2, .. }, 1) => helper2.t(),
            _ => &[],
        }
    }

    pub(crate) fn parameter(&self, i: Size) -> Option<&Parameter> {
        match (self, i) {
            (Self::Constant { alpha, .. }, 0) => Some(alpha),
            (Self::Constant { kappa, .. }, 1) => Some(kappa),
            (Self::PiecewiseConstant { helper_alpha, .. }, 0) => Some(helper_alpha.p()),
            (Self::PiecewiseConstant { helper_kappa, .. }, 1) => Some(helper_kappa.p()),
            (Self::PiecewiseLinear { helper11, .. }, 0) => Some(helper11.helper1().p()),
            (Self::PiecewiseLinear { helper11, .. }, 1) => Some(helper11.helper2().p()),
            (Self::HullWhiteAdaptor { helper3, .. }, 0) => Some(helper3.p1()),
            (Self::HullWhiteAdaptor { helper2, .. }, 1) => Some(helper2.p()),
            _ => None,
        }
    }

    pub(crate) fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match (self, i) {
            (Self::Constant { alpha, .. }, 0) => Some(alpha),
            (Self::Constant { kappa, .. }, 1) => Some(kappa),
            (Self::PiecewiseConstant { helper_alpha, .. }, 0) => Some(helper_alpha.p_mut()),
            (Self::PiecewiseConstant { helper_kappa, .. }, 1) => Some(helper_kappa.p_mut()),
            (Self::PiecewiseLinear { helper11, .. }, 0) => Some(helper11.helper1_mut().p_mut()),
            (Self::PiecewiseLinear { helper11, .. }, 1) => Some(helper11.helper2_mut().p_mut()),
            (Self::HullWhiteAdaptor { helper3, .. }, 0) => Some(helper3.p1_mut()),
            (Self::HullWhiteAdaptor { helper2, .. }, 1) => Some(helper2.p_mut()),
            _ => None,
        }
    }

    pub(crate) fn direct(&self, i: Size, x: Real) -> Real {
        match self {
            Self::Constant { .. } => if i == 0 { x * x } else { x },
            Self::PiecewiseConstant { helper_alpha, helper_kappa, .. } => {
                if i == 0 {
                    helper_alpha.direct(x)
                } else {
                    helper_kappa.direct(x)
                }
            }
            Self::PiecewiseLinear { helper11, .. } => {
                if i == 0 {
                    helper11.helper1().direct(x)
                } else {
                    helper11.helper2().direct(x)
                }
            }
            Self::HullWhiteAdaptor { helper3, helper2, .. } => {
                if i == 0 {
                    helper3.direct1(x)
                } else {
                    helper2.direct(x)
                }
            }
        }
    }

    pub(crate) fn inverse(&self, i: Size, y: Real) -> Real {
        match self {
            Self::Constant { .. } => if i == 0 { y.sqrt() } else { y },
            Self::PiecewiseConstant { helper_alpha, helper_kappa, .. } => {
                if i == 0 {
                    helper_alpha.inverse(y)
                } else {
                    helper_kappa.inverse(y)
                }
            }
            Self::PiecewiseLinear { helper11, .. } => {
                if i == 0 {
                    helper11.helper1().inverse(y)
                } else {
                    helper11.helper2().inverse(y)
                }
            }
            Self::HullWhiteAdaptor { helper3, helper2, .. } => {
                if i == 0 {
                    helper3.inverse1(y)
                } else {
                    helper2.inverse(y)
                }
            }
        }
    }

    pub(crate) fn update(&mut self) {
        match self {
            Self::Constant { .. } => {}
            Self::PiecewiseConstant { helper_alpha, helper_kappa, .. } => {
                helper_alpha.update();
                helper_kappa.update();
            }
            Self::PiecewiseLinear { helper11, .. } => {
                helper11.helper1_mut().update();
                helper11.helper2_mut().update();
            }
            Self::HullWhiteAdaptor { helper3, helper2, .. } => {
                helper3.update();
                let p2_arr = helper3.p2().params().clone();
                let _ = helper2.p_mut().set_params(p2_arr);
                helper2.update();
            }
        }
    }
}

/// 1-factor LGM parametrization over a zero-inflation term structure
/// (`Lgm1fParametrization<ZeroInflationTermStructure>`).
#[derive(Clone)]
pub struct InfLgm1fParametrization {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn ZeroInflationTermStructure>,
    kernel: Lgm1fKernel,
}

impl fmt::Debug for InfLgm1fParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InfLgm1fParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl InfLgm1fParametrization {
    /// Creates a constant-parameter inflation LGM1F parametrization.
    pub fn constant(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha: Real,
        kappa: Real,
        name: Option<String>,
    ) -> Result<Self> {
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            kernel: Lgm1fKernel::constant(alpha, kappa)?,
        })
    }

    /// Creates a piecewise-constant inflation LGM1F parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt InfDkPiecewiseConstantParametrization")]
    pub fn piecewise_constant(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            kernel: Lgm1fKernel::piecewise_constant(
                alpha_times,
                alpha,
                kappa_times,
                kappa,
                alpha_constraint,
                kappa_constraint,
            )?,
        })
    }

    /// Creates a piecewise-linear inflation LGM1F parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt InfDkPiecewiseLinearParametrization")]
    pub fn piecewise_linear(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        h_times: Vec<Real>,
        h: &[Real],
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        h_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            kernel: Lgm1fKernel::piecewise_linear(
                alpha_times,
                alpha,
                h_times,
                h,
                alpha_constraint,
                h_constraint,
            )?,
        })
    }

    /// Creates a Hull-White adaptor inflation LGM1F parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt InfDkPiecewiseConstantHullWhiteAdaptor")]
    pub fn hw_adaptor(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        sigma_times: Vec<Real>,
        sigma: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        name: Option<String>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            kernel: Lgm1fKernel::hw_adaptor(
                sigma_times,
                sigma,
                kappa_times,
                kappa,
                sigma_constraint,
                kappa_constraint,
            )?,
        })
    }

    /// Cumulative variance $\zeta_y(t)$.
    pub fn zeta(&self, t: Time) -> Real {
        self.kernel.zeta(t)
    }

    /// Inflation loading factor $H_y(t)$.
    pub fn h(&self, t: Time) -> Real {
        self.kernel.h(t)
    }

    /// Instantaneous volatility $\alpha_y(t)$.
    pub fn alpha(&self, t: Time) -> Real {
        self.kernel.alpha(t)
    }

    /// Instantaneous mean reversion $\kappa_y(t)$.
    pub fn kappa(&self, t: Time) -> Real {
        self.kernel.kappa(t)
    }

    /// First derivative $H_y'(t)$.
    pub fn h_prime(&self, t: Time) -> Real {
        self.kernel.h_prime(t)
    }

    /// Second derivative $H_y''(t)$.
    pub fn h_prime2(&self, t: Time) -> Real {
        self.kernel.h_prime2(t)
    }

    /// Returns the underlying zero-inflation term structure.
    pub fn term_structure(&self) -> &Arc<dyn ZeroInflationTermStructure> {
        &self.term_structure
    }

    /// Returns the shift invariance parameter.
    pub fn shift(&self) -> Real {
        self.kernel.shift()
    }

    /// Sets the shift invariance parameter.
    pub fn set_shift(&mut self, shift: Real) {
        self.kernel.set_shift(shift);
    }

    /// Returns the scaling invariance parameter.
    pub fn scaling(&self) -> Real {
        self.kernel.scaling()
    }

    /// Sets the scaling invariance parameter.
    pub fn set_scaling(&mut self, scaling: Real) {
        self.kernel.set_scaling(scaling);
    }
}

impl Parametrization for InfLgm1fParametrization {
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
        self.kernel.parameter_times(i)
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        self.kernel.parameter(i)
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        self.kernel.parameter_mut(i)
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        self.kernel.direct(i, x)
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        self.kernel.inverse(i, y)
    }

    fn update(&mut self) {
        self.kernel.update();
    }
}

/// Dodgson-Kainth inflation parametrization (`QuantExt::InfDkParametrization`).
#[derive(Debug, Clone)]
pub struct InfDkParametrization {
    dk_lgm_param: InfLgm1fParametrization,
    index_name: String,
    index_is_interpolated: bool,
}

impl InfDkParametrization {
    /// Creates a DK parametrization wrapping an [`InfLgm1fParametrization`] and inflation index metadata.
    pub fn new(
        dk_lgm_param: InfLgm1fParametrization,
        index_name: impl Into<String>,
        index_is_interpolated: bool,
    ) -> Self {
        Self {
            dk_lgm_param,
            index_name: index_name.into(),
            index_is_interpolated,
        }
    }

    /// Constant DK inflation parametrization (`QuantExt::InfDkConstantParametrization`).
    pub fn constant(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha: Real,
        kappa: Real,
        index_name: impl Into<String>,
        name: Option<String>,
    ) -> Result<Self> {
        let name_str = index_name.into();
        let param = InfLgm1fParametrization::constant(
            currency,
            term_structure,
            alpha,
            kappa,
            name.or_else(|| Some(name_str.clone())),
        )?;
        Ok(Self::new(param, name_str, false))
    }

    /// Piecewise-constant DK inflation parametrization (`QuantExt::InfDkPiecewiseConstantParametrization`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt InfDkPiecewiseConstantParametrization")]
    pub fn piecewise_constant(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        kappa_times: Vec<Real>,
        kappa: &[Real],
        index_name: impl Into<String>,
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        kappa_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let name_str = index_name.into();
        let param = InfLgm1fParametrization::piecewise_constant(
            currency,
            term_structure,
            alpha_times,
            alpha,
            kappa_times,
            kappa,
            name.or_else(|| Some(name_str.clone())),
            alpha_constraint,
            kappa_constraint,
        )?;
        Ok(Self::new(param, name_str, false))
    }

    /// Piecewise-linear DK inflation parametrization (`QuantExt::InfDkPiecewiseLinearParametrization`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt InfDkPiecewiseLinearParametrization")]
    pub fn piecewise_linear(
        currency: Currency,
        term_structure: Arc<dyn ZeroInflationTermStructure>,
        alpha_times: Vec<Real>,
        alpha: &[Real],
        h_times: Vec<Real>,
        h: &[Real],
        index_name: impl Into<String>,
        name: Option<String>,
        alpha_constraint: Option<Arc<dyn Constraint>>,
        h_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let name_str = index_name.into();
        let param = InfLgm1fParametrization::piecewise_linear(
            currency,
            term_structure,
            alpha_times,
            alpha,
            h_times,
            h,
            name.or_else(|| Some(name_str.clone())),
            alpha_constraint,
            h_constraint,
        )?;
        Ok(Self::new(param, name_str, false))
    }

    /// Underlying DK LGM1F parametrization.
    pub fn dk_lgm_param(&self) -> &InfLgm1fParametrization {
        &self.dk_lgm_param
    }

    /// Mutable access to the underlying DK LGM1F parametrization.
    pub fn dk_lgm_param_mut(&mut self) -> &mut InfLgm1fParametrization {
        &mut self.dk_lgm_param
    }

    /// Inflation index name.
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Whether the inflation index is linearly interpolated across its period.
    pub fn index_is_interpolated(&self) -> bool {
        self.index_is_interpolated
    }
}

impl Parametrization for InfDkParametrization {
    fn currency(&self) -> &Currency {
        self.dk_lgm_param.currency()
    }

    fn name(&self) -> &str {
        self.dk_lgm_param.name()
    }

    fn number_of_parameters(&self) -> Size {
        self.dk_lgm_param.number_of_parameters()
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        self.dk_lgm_param.parameter_times(i)
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        self.dk_lgm_param.parameter(i)
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        self.dk_lgm_param.parameter_mut(i)
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        self.dk_lgm_param.direct(i, x)
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        self.dk_lgm_param.inverse(i, y)
    }

    fn update(&mut self) {
        self.dk_lgm_param.update();
    }
}
