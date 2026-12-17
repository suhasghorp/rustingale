//! Credit 1-factor LGM parametrizations (`QuantExt::CrLgm1fParametrization`,
//! `CrLgm1fConstantParametrization`, `CrLgm1fPiecewiseConstantParametrization`,
//! `CrLgm1fPiecewiseLinearParametrization`, `CrLgm1fPiecewiseConstantHullWhiteAdaptor`).

use crate::models::inf_dk::Lgm1fKernel;
use crate::models::parametrization::Parametrization;
use rustingale_core::{Real, Result, Size, Time};
use rustingale_currencies::Currency;
use rustingale_math::optimization::Constraint;
use rustingale_models::calibration::Parameter;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use std::fmt;
use std::sync::Arc;

/// 1-factor LGM credit parametrization over a default-probability term structure
/// (`QuantExt::CrLgm1fParametrization`).
#[derive(Clone)]
pub struct CrLgm1fParametrization {
    currency: Currency,
    name: String,
    term_structure: Arc<dyn DefaultProbabilityTermStructure>,
    kernel: Lgm1fKernel,
}

impl fmt::Debug for CrLgm1fParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrLgm1fParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl CrLgm1fParametrization {
    /// Creates a constant credit LGM1F parametrization (`QuantExt::CrLgm1fConstantParametrization`).
    pub fn constant(
        currency: Currency,
        term_structure: Arc<dyn DefaultProbabilityTermStructure>,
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

    /// Creates a piecewise-constant credit LGM1F parametrization
    /// (`QuantExt::CrLgm1fPiecewiseConstantParametrization`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrLgm1fPiecewiseConstantParametrization")]
    pub fn piecewise_constant(
        currency: Currency,
        term_structure: Arc<dyn DefaultProbabilityTermStructure>,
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

    /// Creates a piecewise-linear credit LGM1F parametrization
    /// (`QuantExt::CrLgm1fPiecewiseLinearParametrization`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrLgm1fPiecewiseLinearParametrization")]
    pub fn piecewise_linear(
        currency: Currency,
        term_structure: Arc<dyn DefaultProbabilityTermStructure>,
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

    /// Creates a Hull-White adaptor credit LGM1F parametrization
    /// (`QuantExt::CrLgm1fPiecewiseConstantHullWhiteAdaptor`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrLgm1fPiecewiseConstantHullWhiteAdaptor")]
    pub fn hw_adaptor(
        currency: Currency,
        term_structure: Arc<dyn DefaultProbabilityTermStructure>,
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

    /// Cumulative variance $\zeta_l(t)$.
    pub fn zeta(&self, t: Time) -> Real {
        self.kernel.zeta(t)
    }

    /// Credit loading factor $H_l(t)$.
    pub fn h(&self, t: Time) -> Real {
        self.kernel.h(t)
    }

    /// Instantaneous volatility $\alpha_l(t)$.
    pub fn alpha(&self, t: Time) -> Real {
        self.kernel.alpha(t)
    }

    /// Instantaneous mean reversion $\kappa_l(t)$.
    pub fn kappa(&self, t: Time) -> Real {
        self.kernel.kappa(t)
    }

    /// First derivative $H_l'(t)$.
    pub fn h_prime(&self, t: Time) -> Real {
        self.kernel.h_prime(t)
    }

    /// Second derivative $H_l''(t)$.
    pub fn h_prime2(&self, t: Time) -> Real {
        self.kernel.h_prime2(t)
    }

    /// Underlying default-probability term structure.
    pub fn term_structure(&self) -> &Arc<dyn DefaultProbabilityTermStructure> {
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

impl Parametrization for CrLgm1fParametrization {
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

/// Alias matching `QuantExt::CrLgm1fConstantParametrization`.
pub type CrLgm1fConstantParametrization = CrLgm1fParametrization;
/// Alias matching `QuantExt::CrLgm1fPiecewiseConstantParametrization`.
pub type CrLgm1fPiecewiseConstantParametrization = CrLgm1fParametrization;
/// Alias matching `QuantExt::CrLgm1fPiecewiseLinearParametrization`.
pub type CrLgm1fPiecewiseLinearParametrization = CrLgm1fParametrization;
/// Alias matching `QuantExt::CrLgm1fPiecewiseConstantHullWhiteAdaptor`.
pub type CrLgm1fPiecewiseConstantHullWhiteAdaptor = CrLgm1fParametrization;
