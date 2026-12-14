//! Cox–Ingersoll–Ross and Extended Cox–Ingersoll–Ross short-rate models matching
//! `ql/models/shortrate/onefactormodels/{coxingersollross,extendedcoxingersollross}.{hpp,cpp}`.

use crate::calibration::model::{
    AffineModel, CalibratedModel, CalibratedModelBase, CalibrationResult, ShortRateModel,
    TermStructureConsistentModel,
};
use crate::calibration::parameter::{
    ConstantParameter, Parameter, ParameterImpl, TermStructureFittingParameter,
};
use crate::processes::short_rate::CoxIngersollRossProcess;
use crate::shortrate::one_factor::{
    OneFactorAffineModel, OneFactorModel, OneFactorShortRateDynamics, OneFactorShortRateTree,
};
use rustingale_core::{
    Compounding, DiscountFactor, OptionType, QL_EPSILON, QlError, Rate, Real, Result, Time,
    ql_require,
};
use rustingale_math::Array;
use rustingale_math::distributions::NonCentralCumulativeChiSquareDistribution;
use rustingale_math::optimization::{Constraint, PositiveConstraint};
use rustingale_methods::lattices::{Lattice, TrinomialTree};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Frequency, TimeGrid};
use std::sync::Arc;

/// Feller volatility constraint $\sigma > 0$ and $\sigma^2 < 2 k \theta$
/// (`QuantLib::CoxIngersollRoss::VolatilityConstraint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CirVolatilityConstraint {
    k: Real,
    theta: Real,
}

impl CirVolatilityConstraint {
    /// Creates a Feller constraint for speed `k` and long-run mean `theta`.
    pub const fn new(k: Real, theta: Real) -> Self {
        Self { k, theta }
    }
}

impl Constraint for CirVolatilityConstraint {
    fn test(&self, params: &Array) -> bool {
        if params.is_empty() {
            return false;
        }
        let sigma = params[0];
        sigma > 0.0 && sigma * sigma < 2.0 * self.k * self.theta
    }
}

/// Short-rate dynamics in the [`CoxIngersollRoss`] model
/// (`QuantLib::CoxIngersollRoss::Dynamics`).
#[derive(Debug, Clone)]
pub struct CirDynamics {
    process: Arc<CoxIngersollRossProcess>,
}

impl CirDynamics {
    /// Creates `CirDynamics` from CIR parameters `(theta, k, sigma, x0)`.
    pub fn new(theta: Real, k: Real, sigma: Real, x0: Real) -> Result<Self> {
        let process = Arc::new(CoxIngersollRossProcess::new(k, sigma, x0, theta)?);
        Ok(Self { process })
    }
}

impl OneFactorShortRateDynamics for CirDynamics {
    fn variable(&self, _t: Time, r: Rate) -> Real {
        r
    }

    fn short_rate(&self, _t: Time, y: Real) -> Rate {
        y
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        self.process.clone()
    }
}

/// Cox–Ingersoll–Ross short-rate model (`QuantLib::CoxIngersollRoss`):
/// $$dr(t) = k(\theta - r(t))\,dt + \sigma\sqrt{r(t)}\,dW(t).$$
#[derive(Debug, Clone)]
pub struct CoxIngersollRoss {
    base: CalibratedModelBase,
}

impl CoxIngersollRoss {
    /// Creates a `CoxIngersollRoss` model with `(r0, theta, k, sigma, with_feller_constraint)`.
    pub fn new(
        r0: Rate,
        theta: Real,
        k: Real,
        sigma: Real,
        with_feller_constraint: bool,
    ) -> Result<Self> {
        let mut base = CalibratedModelBase::new(4);
        base.set_argument(
            0,
            ConstantParameter::with_value(theta, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(k, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        let sigma_constraint: Arc<dyn Constraint> = if with_feller_constraint {
            Arc::new(CirVolatilityConstraint::new(k, theta))
        } else {
            Arc::new(PositiveConstraint)
        };
        base.set_argument(
            2,
            ConstantParameter::with_value(sigma, sigma_constraint)?.into_parameter(),
        )?;
        base.set_argument(
            3,
            ConstantParameter::with_value(r0, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        Ok(Self { base })
    }

    /// Creates a `CoxIngersollRoss` model with QuantLib defaults
    /// (`r0 = 0.05, theta = 0.1, k = 0.1, sigma = 0.1, with_feller_constraint = true`).
    pub fn with_defaults() -> Result<Self> {
        Self::new(0.05, 0.1, 0.1, 0.1, true)
    }

    /// Returns the long-run mean $\theta$.
    #[must_use]
    pub fn theta(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Returns the mean-reversion speed $k$.
    #[must_use]
    pub fn k(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Returns the initial rate $x_0 = r_0$.
    #[must_use]
    pub fn x0(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for CoxIngersollRoss {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl ShortRateModel for CoxIngersollRoss {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let dyn_ = self.dynamics()?;
        let trinomial = TrinomialTree::new(dyn_.process().as_ref(), grid.clone(), true)?;
        Ok(Arc::new(OneFactorShortRateTree::new(trinomial, dyn_)?))
    }
}

impl OneFactorModel for CoxIngersollRoss {
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        Ok(Arc::new(CirDynamics::new(
            self.theta(),
            self.k(),
            self.sigma(),
            self.x0(),
        )?))
    }
}

impl AffineModel for CoxIngersollRoss {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        let dyn_ = self.dynamics()?;
        let x0 = dyn_.process().x0();
        let r0 = dyn_.short_rate(0.0, x0);
        self.discount_bond_rate(0.0, t, r0)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(
            !factors.is_empty(),
            "CoxIngersollRoss discount_bond requires at least one state factor"
        );
        self.discount_bond_rate(now, maturity, factors[0])
    }

    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        t: Time,
        s: Time,
    ) -> Result<Real> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let discount_t = self.discount_bond_rate(0.0, t, self.x0())?;
        let discount_s = self.discount_bond_rate(0.0, s, self.x0())?;

        if t < QL_EPSILON {
            return Ok(match option_type {
                OptionType::Call => (discount_s - strike).max(0.0),
                OptionType::Put => (strike - discount_s).max(0.0),
            });
        }

        let sigma2 = self.sigma() * self.sigma();
        let h = (self.k() * self.k() + 2.0 * sigma2).sqrt();
        let b = self.b_factor(t, s)?;

        let rho = 2.0 * h / (sigma2 * ((h * t).exp() - 1.0));
        let psi = (self.k() + h) / sigma2;

        let df = 4.0 * self.k() * self.theta() / sigma2;
        let ncps = 2.0 * rho * rho * self.x0() * (h * t).exp() / (rho + psi + b);
        let ncpt = 2.0 * rho * rho * self.x0() * (h * t).exp() / (rho + psi);

        let chis = NonCentralCumulativeChiSquareDistribution::new(df, ncps)?;
        let chit = NonCentralCumulativeChiSquareDistribution::new(df, ncpt)?;

        let z = (self.a_factor(t, s)? / strike).ln() / b;
        let call = discount_s * chis.value(2.0 * z * (rho + psi + b))
            - strike * discount_t * chit.value(2.0 * z * (rho + psi));

        match option_type {
            OptionType::Call => Ok(call),
            OptionType::Put => Ok(call - discount_s + strike * discount_t),
        }
    }
}

impl OneFactorAffineModel for CoxIngersollRoss {
    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let sigma2 = self.sigma() * self.sigma();
        let k = self.k();
        let h = (k * k + 2.0 * sigma2).sqrt();
        let numerator = 2.0 * h * (f64::midpoint(k, h) * (maturity - t)).exp();
        let denominator = 2.0 * h + (k + h) * (((maturity - t) * h).exp() - 1.0);
        let value = (numerator / denominator).ln() * 2.0 * k * self.theta() / sigma2;
        Ok(value.exp())
    }

    fn b_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let k = self.k();
        let h = (k * k + 2.0 * self.sigma() * self.sigma()).sqrt();
        let temp = ((maturity - t) * h).exp() - 1.0;
        let numerator = 2.0 * temp;
        let denominator = 2.0 * h + (k + h) * temp;
        Ok(numerator / denominator)
    }
}

/// Analytical term-structure fitting implementation for [`ExtendedCoxIngersollRoss`]
/// (`QuantLib::ExtendedCoxIngersollRoss::FittingParameter::Impl`).
#[derive(Clone)]
pub struct ExtendedCirFittingImpl {
    term_structure: Arc<dyn YieldTermStructure>,
    theta: Real,
    k: Real,
    sigma: Real,
    x0: Real,
}

impl std::fmt::Debug for ExtendedCirFittingImpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtendedCirFittingImpl")
            .field("theta", &self.theta)
            .field("k", &self.k)
            .field("sigma", &self.sigma)
            .field("x0", &self.x0)
            .finish_non_exhaustive()
    }
}

impl ExtendedCirFittingImpl {
    /// Creates a new `ExtendedCirFittingImpl`.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        theta: Real,
        k: Real,
        sigma: Real,
        x0: Real,
    ) -> Self {
        Self {
            term_structure,
            theta,
            k,
            sigma,
            x0,
        }
    }

    /// Evaluates $\varphi(t)$ analytically at time `t`.
    pub fn try_value(&self, t: Time) -> Result<Real> {
        let forward_rate = self
            .term_structure
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate();
        let h = (self.k * self.k + 2.0 * self.sigma * self.sigma).sqrt();
        let expth = (t * h).exp();
        let temp = 2.0 * h + (self.k + h) * (expth - 1.0);
        Ok(forward_rate
            - 2.0 * self.k * self.theta * (expth - 1.0) / temp
            - self.x0 * 4.0 * h * h * expth / (temp * temp))
    }
}

impl ParameterImpl for ExtendedCirFittingImpl {
    fn value(&self, _params: &Array, t: Time) -> Real {
        self.try_value(t).unwrap_or(Real::NAN)
    }
}

/// Analytical term-structure fitting parameter for [`ExtendedCoxIngersollRoss`]
/// (`QuantLib::ExtendedCoxIngersollRoss::FittingParameter`).
#[derive(Debug, Clone)]
pub struct ExtendedCirFittingParameter(TermStructureFittingParameter);

impl ExtendedCirFittingParameter {
    /// Creates an `ExtendedCirFittingParameter`.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        theta: Real,
        k: Real,
        sigma: Real,
        x0: Real,
    ) -> Self {
        let impl_ = Arc::new(ExtendedCirFittingImpl::new(
            term_structure,
            theta,
            k,
            sigma,
            x0,
        ));
        Self(TermStructureFittingParameter::from_impl(impl_))
    }

    /// Consumes this wrapper into the underlying [`Parameter`].
    #[must_use]
    pub fn into_parameter(self) -> Parameter {
        self.0.into_parameter()
    }
}

/// Short-rate dynamics in [`ExtendedCoxIngersollRoss`]
/// (`QuantLib::ExtendedCoxIngersollRoss::Dynamics`).
#[derive(Debug, Clone)]
pub struct ExtendedCirDynamics {
    cir: CirDynamics,
    phi: Parameter,
}

impl ExtendedCirDynamics {
    /// Creates `ExtendedCirDynamics`.
    pub fn new(phi: Parameter, theta: Real, k: Real, sigma: Real, x0: Real) -> Result<Self> {
        Ok(Self {
            cir: CirDynamics::new(theta, k, sigma, x0)?,
            phi,
        })
    }
}

impl OneFactorShortRateDynamics for ExtendedCirDynamics {
    fn variable(&self, t: Time, r: Rate) -> Real {
        r - self.phi.value(t)
    }

    fn short_rate(&self, t: Time, y: Real) -> Rate {
        y + self.phi.value(t)
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        self.cir.process()
    }
}

/// Extended Cox–Ingersoll–Ross model (`QuantLib::ExtendedCoxIngersollRoss`):
/// $$r(t) = \varphi(t) + y(t), \quad dy(t) = k(\theta - y(t))\,dt + \sigma\sqrt{y(t)}\,dW(t).$$
#[derive(Clone)]
pub struct ExtendedCoxIngersollRoss {
    cir: CoxIngersollRoss,
    term_structure: Arc<dyn YieldTermStructure>,
    phi: Parameter,
}

impl std::fmt::Debug for ExtendedCoxIngersollRoss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtendedCoxIngersollRoss")
            .field("theta", &self.theta())
            .field("k", &self.k())
            .field("sigma", &self.sigma())
            .field("x0", &self.x0())
            .finish_non_exhaustive()
    }
}

impl ExtendedCoxIngersollRoss {
    /// Creates an `ExtendedCoxIngersollRoss` model fitted to `term_structure`.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        theta: Real,
        k: Real,
        sigma: Real,
        x0: Real,
        with_feller_constraint: bool,
    ) -> Result<Self> {
        let cir = CoxIngersollRoss::new(x0, theta, k, sigma, with_feller_constraint)?;
        let phi = ExtendedCirFittingParameter::new(term_structure.clone(), theta, k, sigma, x0)
            .into_parameter();
        let mut model = Self {
            cir,
            term_structure,
            phi,
        };
        model.generate_arguments()?;
        Ok(model)
    }

    /// Creates an `ExtendedCoxIngersollRoss` model with QuantLib defaults
    /// (`theta = 0.1, k = 0.1, sigma = 0.1, x0 = 0.05, with_feller_constraint = true`).
    pub fn with_defaults(term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        Self::new(term_structure, 0.1, 0.1, 0.1, 0.05, true)
    }

    /// Returns a copy of this model fitted to a new yield term structure.
    pub fn with_term_structure(&self, term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        let mut updated = self.clone();
        updated.term_structure = term_structure;
        updated.generate_arguments()?;
        Ok(updated)
    }

    /// Updates the yield term structure in place and regenerates $\varphi(t)$.
    pub fn set_term_structure(
        &mut self,
        term_structure: Arc<dyn YieldTermStructure>,
    ) -> Result<()> {
        self.term_structure = term_structure;
        self.generate_arguments()
    }

    /// Returns the long-run mean $\theta$.
    #[must_use]
    pub fn theta(&self) -> Real {
        self.cir.theta()
    }

    /// Returns the mean-reversion speed $k$.
    #[must_use]
    pub fn k(&self) -> Real {
        self.cir.k()
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.cir.sigma()
    }

    /// Returns the initial state $x_0$.
    #[must_use]
    pub fn x0(&self) -> Real {
        self.cir.x0()
    }

    /// Evaluates the deterministic term-structure shift $\varphi(t)$.
    #[must_use]
    pub fn phi(&self, t: Time) -> Real {
        self.phi.value(t)
    }
}

impl CalibratedModel for ExtendedCoxIngersollRoss {
    fn params(&self) -> Array {
        self.cir.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.cir.set_params(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.cir.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.cir.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        self.phi = ExtendedCirFittingParameter::new(
            self.term_structure.clone(),
            self.theta(),
            self.k(),
            self.sigma(),
            self.x0(),
        )
        .into_parameter();
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.cir.record_calibration_result(result);
    }
}

impl TermStructureConsistentModel for ExtendedCoxIngersollRoss {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ShortRateModel for ExtendedCoxIngersollRoss {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let phi = TermStructureFittingParameter::new(self.term_structure.clone());
        let numeric_dynamics: Arc<dyn OneFactorShortRateDynamics> =
            Arc::new(ExtendedCirDynamics::new(
                phi.as_parameter().clone(),
                self.theta(),
                self.k(),
                self.sigma(),
                self.x0(),
            )?);
        let trinomial =
            TrinomialTree::new(numeric_dynamics.process().as_ref(), grid.clone(), true)?;
        let impl_ = phi
            .numerical_impl()
            .ok_or_else(|| QlError::InvalidOperation("expected numerical fitting impl".into()))?;
        Ok(Arc::new(OneFactorShortRateTree::new_fitted(
            trinomial,
            numeric_dynamics,
            impl_,
        )?))
    }
}

impl OneFactorModel for ExtendedCoxIngersollRoss {
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        Ok(Arc::new(ExtendedCirDynamics::new(
            self.phi.clone(),
            self.theta(),
            self.k(),
            self.sigma(),
            self.x0(),
        )?))
    }
}

impl AffineModel for ExtendedCoxIngersollRoss {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        self.term_structure.discount_time(t, false)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(
            !factors.is_empty(),
            "ExtendedCoxIngersollRoss discount_bond requires at least one state factor"
        );
        self.discount_bond_rate(now, maturity, factors[0])
    }

    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        t: Time,
        s: Time,
    ) -> Result<Real> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let discount_t = self.term_structure.discount_time(t, false)?;
        let discount_s = self.term_structure.discount_time(s, false)?;
        if t < QL_EPSILON {
            return Ok(match option_type {
                OptionType::Call => (discount_s - strike).max(0.0),
                OptionType::Put => (strike - discount_s).max(0.0),
            });
        }

        let sigma2 = self.sigma() * self.sigma();
        let h = (self.k() * self.k() + 2.0 * sigma2).sqrt();
        let r0 = self
            .term_structure
            .forward_rate_time(
                0.0,
                0.0,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();
        let b = self.b_factor(t, s)?;

        let rho = 2.0 * h / (sigma2 * ((h * t).exp() - 1.0));
        let psi = (self.k() + h) / sigma2;

        let df = 4.0 * self.k() * self.theta() / sigma2;
        let phi0 = self.phi.value(0.0);
        let ncps = 2.0 * rho * rho * (r0 - phi0) * (h * t).exp() / (rho + psi + b);
        let ncpt = 2.0 * rho * rho * (r0 - phi0) * (h * t).exp() / (rho + psi);

        let chis = NonCentralCumulativeChiSquareDistribution::new(df, ncps)?;
        let chit = NonCentralCumulativeChiSquareDistribution::new(df, ncpt)?;

        let discount_shift =
            (discount_t * self.cir.a_factor(0.0, s)? * (-self.b_factor(0.0, s)? * self.x0()).exp())
                / (discount_s
                    * self.cir.a_factor(0.0, t)?
                    * (-self.b_factor(0.0, t)? * self.x0()).exp());

        let z = ((self.cir.a_factor(t, s)? / strike).ln() - discount_shift.ln()) / b;
        let call = discount_s * chis.value(2.0 * z * (rho + psi + b))
            - strike * discount_t * chit.value(2.0 * z * (rho + psi));
        match option_type {
            OptionType::Call => Ok(call),
            OptionType::Put => Ok(call - discount_s + strike * discount_t),
        }
    }
}

impl OneFactorAffineModel for ExtendedCoxIngersollRoss {
    fn a_factor(&self, t: Time, s: Time) -> Result<Real> {
        let pt = self.term_structure.discount_time(t, false)?;
        let ps = self.term_structure.discount_time(s, false)?;
        let b_ts = self.b_factor(t, s)?;
        let b_0t = self.b_factor(0.0, t)?;
        let b_0s = self.b_factor(0.0, s)?;
        let value = self.cir.a_factor(t, s)?
            * (b_ts * self.phi.value(t)).exp()
            * (ps * self.cir.a_factor(0.0, t)? * (-b_0t * self.x0()).exp())
            / (pt * self.cir.a_factor(0.0, s)? * (-b_0s * self.x0()).exp());
        Ok(value)
    }

    fn b_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        self.cir.b_factor(t, maturity)
    }
}
