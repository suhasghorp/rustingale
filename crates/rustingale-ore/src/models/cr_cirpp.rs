//! Cox-Ingersoll-Ross++ (CIR++) credit model and parametrizations
//! (`QuantExt::CrCirppParametrization`, `CirppConstantParametrization`,
//! `CirppConstantWithFellerParametrization`, `CrCirpp`, `CrCirppStateProcess`).
//!
//! Uses explicit `asof_date: Date` when synthesizing an unshifted default curve,
//! with zero global evaluation date.

use crate::models::parametrization::Parametrization;
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::Array;
use rustingale_math::optimization::NoConstraint;
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_termstructures::credit::{
    DefaultProbabilityTermStructure, InterpolatedSurvivalProbabilityCurve,
};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Period, TimeUnit};
use std::fmt;
use std::sync::Arc;

const CIRPP_EPS: Real = 1.0e-10;

/// CIR++ credit parametrization interface (`QuantExt::CrCirppParametrization`).
pub trait CrCirppParametrization: Parametrization {
    /// Mean reversion speed $\kappa(t)$.
    fn kappa(&self, t: Time) -> Real;

    /// Long-run level $\theta(t)$.
    fn theta(&self, t: Time) -> Real;

    /// Diffusion coefficient $\sigma(t)$.
    fn sigma(&self, t: Time) -> Real;

    /// Initial hazard process factor $y_0(t)$.
    fn y0(&self, t: Time) -> Real;

    /// Underlying default-probability term structure (required when `shifted()` is true).
    fn term_structure(&self) -> Option<&Arc<dyn DefaultProbabilityTermStructure>>;

    /// Whether deterministic shift $\psi(t)$ is used to fit an input default curve.
    fn shifted(&self) -> bool;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn CrCirppParametrization>;
}

/// Constant-parameter CIR++ credit parametrization (`QuantExt::CirppConstantParametrization`).
#[derive(Clone)]
pub struct CrCirppConstantParametrization {
    currency: Currency,
    name: String,
    term_structure: Option<Arc<dyn DefaultProbabilityTermStructure>>,
    shifted: bool,
    kappa: Parameter,
    theta: Parameter,
    sigma: Parameter,
    y0: Parameter,
}

impl fmt::Debug for CrCirppConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrCirppConstantParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shifted", &self.shifted)
            .finish_non_exhaustive()
    }
}

impl CrCirppConstantParametrization {
    /// Creates a constant CIR++ credit parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CirppConstantParametrization constructor")]
    pub fn new(
        currency: Currency,
        term_structure: Option<Arc<dyn DefaultProbabilityTermStructure>>,
        kappa: Real,
        theta: Real,
        sigma: Real,
        y0: Real,
        shifted: bool,
        name: Option<String>,
    ) -> Result<Self> {
        ql_require!(
            !shifted || term_structure.is_some(),
            "CrCirppConstantParametrization: shifted=true requires a default curve"
        );
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        let make_param = |val: Real| -> Result<Parameter> {
            let mut p = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
            p.set_param(0, (val - CIRPP_EPS).max(0.0).sqrt())?;
            Ok(p)
        };
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shifted,
            kappa: make_param(kappa)?,
            theta: make_param(theta)?,
            sigma: make_param(sigma)?,
            y0: make_param(y0)?,
        })
    }
}

impl Parametrization for CrCirppConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        4
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.kappa),
            1 => Some(&self.theta),
            2 => Some(&self.sigma),
            3 => Some(&self.y0),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.kappa),
            1 => Some(&mut self.theta),
            2 => Some(&mut self.sigma),
            3 => Some(&mut self.y0),
            _ => None,
        }
    }

    fn direct(&self, _i: Size, x: Real) -> Real {
        x * x + CIRPP_EPS
    }

    fn inverse(&self, _i: Size, y: Real) -> Real {
        (y - CIRPP_EPS).max(0.0).sqrt()
    }
}

impl CrCirppParametrization for CrCirppConstantParametrization {
    fn kappa(&self, _t: Time) -> Real {
        self.direct(0, self.kappa.params().as_slice()[0])
    }

    fn theta(&self, _t: Time) -> Real {
        self.direct(1, self.theta.params().as_slice()[0])
    }

    fn sigma(&self, _t: Time) -> Real {
        self.direct(2, self.sigma.params().as_slice()[0])
    }

    fn y0(&self, _t: Time) -> Real {
        self.direct(3, self.y0.params().as_slice()[0])
    }

    fn term_structure(&self) -> Option<&Arc<dyn DefaultProbabilityTermStructure>> {
        self.term_structure.as_ref()
    }

    fn shifted(&self) -> bool {
        self.shifted
    }

    fn clone_box(&self) -> Box<dyn CrCirppParametrization> {
        Box::new(self.clone())
    }
}

/// Constant CIR++ credit parametrization enforcing the Feller condition
/// (`QuantExt::CirppConstantWithFellerParametrization`).
#[derive(Clone)]
pub struct CrCirppConstantWithFellerParametrization {
    currency: Currency,
    name: String,
    term_structure: Option<Arc<dyn DefaultProbabilityTermStructure>>,
    shifted: bool,
    relaxed: bool,
    feller_factor: Real,
    kappa: Parameter,
    theta: Parameter,
    sigma: Parameter,
    y0: Parameter,
}

impl fmt::Debug for CrCirppConstantWithFellerParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrCirppConstantWithFellerParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("shifted", &self.shifted)
            .field("relaxed", &self.relaxed)
            .field("feller_factor", &self.feller_factor)
            .finish_non_exhaustive()
    }
}

impl CrCirppConstantWithFellerParametrization {
    /// Creates a Feller-constrained constant CIR++ parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CirppConstantWithFellerParametrization")]
    pub fn new(
        currency: Currency,
        term_structure: Option<Arc<dyn DefaultProbabilityTermStructure>>,
        kappa: Real,
        theta: Real,
        sigma: Real,
        y0: Real,
        shifted: bool,
        relaxed: bool,
        feller_factor: Real,
        name: Option<String>,
    ) -> Result<Self> {
        let lhs = (if relaxed { 4.0 } else { 2.0 }) * kappa * theta;
        ql_require!(
            lhs > sigma * sigma,
            "CrCirppConstantWithFellerParametrization: Feller constraint violated (kappa={kappa}, theta={theta}, sigma={sigma}, relaxed={relaxed})"
        );
        ql_require!(
            feller_factor > 1.0,
            "CrCirppConstantWithFellerParametrization: feller_factor ({feller_factor}) must exceed 1.0"
        );
        ql_require!(
            !shifted || term_structure.is_some(),
            "CrCirppConstantWithFellerParametrization: shifted=true requires a default curve"
        );
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        let mut p_kappa = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_theta = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_sigma = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_y0 = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        p_kappa.set_param(0, (kappa - CIRPP_EPS).max(0.0).sqrt())?;
        p_theta.set_param(0, (theta - CIRPP_EPS).max(0.0).sqrt())?;
        p_sigma.set_param(0, (sigma - CIRPP_EPS).max(0.0).sqrt())?;
        p_y0.set_param(0, (y0 - CIRPP_EPS).max(0.0).sqrt())?;
        Ok(Self {
            currency,
            name: nm,
            term_structure,
            shifted,
            relaxed,
            feller_factor,
            kappa: p_kappa,
            theta: p_theta,
            sigma: p_sigma,
            y0: p_y0,
        })
    }

    /// Returns whether the relaxed Feller condition $4\kappa\theta > \sigma^2$ is used.
    pub fn relaxed(&self) -> bool {
        self.relaxed
    }
}

impl Parametrization for CrCirppConstantWithFellerParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        4
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.kappa),
            1 => Some(&self.theta),
            2 => Some(&self.sigma),
            3 => Some(&self.y0),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.kappa),
            1 => Some(&mut self.theta),
            2 => Some(&mut self.sigma),
            3 => Some(&mut self.y0),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        match i {
            0 | 1 | 3 => x * x + CIRPP_EPS,
            2 => {
                let mult = if self.relaxed { 4.0 } else { 2.0 };
                let kap = self.direct(0, self.kappa.params().as_slice()[0]);
                let th = self.direct(1, self.theta.params().as_slice()[0]);
                (mult * kap * th).sqrt() / self.feller_factor.sqrt()
            }
            _ => x,
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        match i {
            0..=3 => (y - CIRPP_EPS).max(0.0).sqrt(),
            _ => y,
        }
    }
}

impl CrCirppParametrization for CrCirppConstantWithFellerParametrization {
    fn kappa(&self, _t: Time) -> Real {
        self.direct(0, self.kappa.params().as_slice()[0])
    }

    fn theta(&self, _t: Time) -> Real {
        self.direct(1, self.theta.params().as_slice()[0])
    }

    fn sigma(&self, t: Time) -> Real {
        let _ = t;
        self.direct(2, self.sigma.params().as_slice()[0])
    }

    fn y0(&self, _t: Time) -> Real {
        self.direct(3, self.y0.params().as_slice()[0])
    }

    fn term_structure(&self) -> Option<&Arc<dyn DefaultProbabilityTermStructure>> {
        self.term_structure.as_ref()
    }

    fn shifted(&self) -> bool {
        self.shifted
    }

    fn clone_box(&self) -> Box<dyn CrCirppParametrization> {
        Box::new(self.clone())
    }
}

/// CIR++ credit intensity model (`QuantExt::CrCirpp`).
pub struct CrCirpp {
    parametrization: Box<dyn CrCirppParametrization>,
}

impl fmt::Debug for CrCirpp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrCirpp")
            .field("shifted", &self.parametrization.shifted())
            .field("name", &self.parametrization.name())
            .finish_non_exhaustive()
    }
}

impl Clone for CrCirpp {
    fn clone(&self) -> Self {
        Self {
            parametrization: self.parametrization.clone_box(),
        }
    }
}

impl CrCirpp {
    /// Creates a CIR++ credit model from a [`CrCirppParametrization`].
    pub fn new(parametrization: Box<dyn CrCirppParametrization>) -> Self {
        Self { parametrization }
    }

    /// Underlying parametrization reference.
    pub fn parametrization(&self) -> &dyn CrCirppParametrization {
        self.parametrization.as_ref()
    }

    /// Mutable reference to the underlying parametrization.
    pub fn parametrization_mut(&mut self) -> &mut dyn CrCirppParametrization {
        self.parametrization.as_mut()
    }

    /// CIR affine bond factor $A(t, T)$.
    pub fn a(&self, t: Time, maturity: Time) -> Real {
        let kappa = self.parametrization.kappa(t);
        let theta = self.parametrization.theta(t);
        let sigma = self.parametrization.sigma(t);
        let sigma2 = sigma * sigma;
        let h = (kappa * kappa + 2.0 * sigma2).sqrt();
        let dt = maturity - t;
        let num = 2.0 * h * ((kappa + h) * dt / 2.0).exp();
        let den = 2.0 * h + (kappa + h) * ((dt * h).exp() - 1.0);
        let exponent = 2.0 * kappa * theta / sigma2;
        (num / den).powf(exponent)
    }

    /// CIR affine bond factor $B(t, T)$.
    pub fn b(&self, t: Time, maturity: Time) -> Real {
        let kappa = self.parametrization.kappa(t);
        let sigma = self.parametrization.sigma(t);
        let sigma2 = sigma * sigma;
        let h = (kappa * kappa + 2.0 * sigma2).sqrt();
        let dt = maturity - t;
        let num = 2.0 * ((dt * h).exp() - 1.0);
        let den = 2.0 * h + (kappa + h) * ((dt * h).exp() - 1.0);
        num / den
    }

    /// Pure CIR zero-coupon survival factor $P_{\text{CIR}}(t, T) = A(t, T)\exp(-B(t, T)y)$.
    pub fn zero_bond(&self, t: Time, maturity: Time, y: Real) -> Real {
        self.a(t, maturity) * (-self.b(t, maturity) * y).exp()
    }

    /// Model survival probability $S(t, T)$ given state `y` at time `t`.
    pub fn survival_probability(&self, t: Time, maturity: Time, y: Real) -> Result<Real> {
        let p_cir = self.zero_bond(t, maturity, y);
        if self.parametrization.shifted() {
            let ts = self
                .parametrization
                .term_structure()
                .ok_or_else(|| {
                    rustingale_core::QlError::InvalidOperation(
                        "CrCirpp: default curve not set for shifted model".into(),
                    )
                })?;
            let sp_t = ts.survival_probability_time(t, true)?;
            let sp_mat = ts.survival_probability_time(maturity, true)?;
            let y0 = self.parametrization.y0(t);
            let a_bar = (sp_mat * self.a(0.0, t) * (-self.b(0.0, t) * y0).exp())
                / (sp_t * self.a(0.0, maturity) * (-self.b(0.0, maturity) * y0).exp());
            Ok(a_bar * p_cir)
        } else {
            Ok(p_cir)
        }
    }

    /// Returns the shifted input curve or synthesizes a survival-probability curve
    /// anchored at `asof_date` (avoiding any global evaluation date).
    pub fn default_curve(
        &self,
        asof_date: Date,
        date_grid: Option<&[Date]>,
    ) -> Result<Arc<dyn DefaultProbabilityTermStructure>> {
        if self.parametrization.shifted() {
            return self
                .parametrization
                .term_structure()
                .cloned()
                .ok_or_else(|| {
                    rustingale_core::QlError::InvalidOperation(
                        "CrCirpp: default curve not set".into(),
                    )
                });
        }
        let dc = DayCounter::new(Actual365Fixed::new());
        let dates = match date_grid {
            Some(grid) if !grid.is_empty() => {
                ql_require!(
                    grid[0] == asof_date,
                    "CrCirpp::default_curve: front date ({}) must equal asof_date ({asof_date})",
                    grid[0]
                );
                grid.to_vec()
            }
            _ => {
                let mut v = Vec::with_capacity(22);
                v.push(asof_date);
                for i in 1..=12 {
                    v.push(asof_date.checked_add_period(Period::new(i, TimeUnit::Months))?);
                }
                for i in 2..=10 {
                    v.push(asof_date.checked_add_period(Period::new(i, TimeUnit::Years))?);
                }
                v
            }
        };
        let mut probs = Vec::with_capacity(dates.len());
        probs.push(1.0);
        for &d in dates.iter().skip(1) {
            let t = dc.year_fraction(asof_date, d);
            probs.push(self.survival_probability(0.0, t, self.parametrization.y0(t))?);
        }
        let curve = InterpolatedSurvivalProbabilityCurve::new(dates, probs, dc)?;
        Ok(Arc::new(curve))
    }

    /// Initial state vector `[y0(0), 1.0]` matching `CrCirppStateProcess::initialValues()`.
    pub fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.parametrization.y0(0.0), 1.0])
    }

    /// Evolves the 2-D state `[y, S(0, t)]` over `[t0, t0 + dt]` using the
    /// Brigo-Alfonsi square-root discretization.
    pub fn evolve(&self, t0: Time, x0: &[Real], dt: Time, dw: Real) -> Result<[Real; 2]> {
        ql_require!(x0.len() >= 2, "CrCirpp::evolve requires state length >= 2");
        let kappa = self.parametrization.kappa(t0);
        let theta = self.parametrization.theta(t0);
        let sigma = self.parametrization.sigma(t0);
        let y0 = self.parametrization.y0(t0);
        let sdt = dt.sqrt();

        let temp = 1.0 - 0.5 * kappa * dt;
        let temp2 = temp * x0[0].max(0.0).sqrt() + sigma * sdt * dw / (2.0 * temp);
        let y_next = temp2 * temp2 + (kappa * theta - 0.25 * sigma * sigma) * dt;

        let (sm_ti, sm_ti_pre) = if self.parametrization.shifted() {
            let ts = self
                .parametrization
                .term_structure()
                .ok_or_else(|| {
                    rustingale_core::QlError::InvalidOperation(
                        "CrCirpp::evolve: default curve not set for shifted model".into(),
                    )
                })?;
            (
                ts.survival_probability_time(t0 + dt, true)?,
                ts.survival_probability_time(t0, true)?,
            )
        } else {
            (
                self.survival_probability(0.0, t0 + dt, y0)?,
                self.survival_probability(0.0, t0, y0)?,
            )
        };
        let p_cir_ti = self.zero_bond(0.0, t0 + dt, y0);
        let p_cir_pre = self.zero_bond(0.0, t0, y0);
        let s_next = x0[1] * (sm_ti / sm_ti_pre) * (p_cir_pre / p_cir_ti) * (-x0[0] * dt).exp();
        Ok([y_next, s_next])
    }
}
