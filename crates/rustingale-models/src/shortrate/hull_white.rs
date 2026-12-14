//! Single-factor Hull–White (extended Vasicek) short-rate model matching
//! `ql/models/shortrate/onefactormodels/hullwhite.{hpp,cpp}`.

use crate::calibration::model::{
    AffineModel, CalibratedModel, CalibratedModelBase, CalibrationResult, ShortRateModel,
    TermStructureConsistentModel,
};
use crate::calibration::parameter::{
    ConstantParameter, NullParameter, Parameter, ParameterImpl, TermStructureFittingParameter,
};
use crate::processes::short_rate::OrnsteinUhlenbeckProcess;
use crate::shortrate::one_factor::{
    OneFactorAffineModel, OneFactorModel, OneFactorShortRateDynamics, OneFactorShortRateTree,
};
use rustingale_core::{
    Compounding, DiscountFactor, OptionType, QL_EPSILON, Rate, Real, Result, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_math::optimization::{Constraint, PositiveConstraint};
use rustingale_methods::lattices::{Lattice, Tree, TrinomialTree};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::{Frequency, TimeGrid};
use std::sync::Arc;

/// Analytical term-structure fitting implementation for [`HullWhite`]
/// (`QuantLib::HullWhite::FittingParameter::Impl`).
#[derive(Clone)]
pub struct HullWhiteFittingImpl {
    term_structure: Arc<dyn YieldTermStructure>,
    a: Real,
    sigma: Real,
}

impl std::fmt::Debug for HullWhiteFittingImpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HullWhiteFittingImpl")
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .finish_non_exhaustive()
    }
}

impl HullWhiteFittingImpl {
    /// Creates a new `HullWhiteFittingImpl`.
    pub fn new(term_structure: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Self {
        Self {
            term_structure,
            a,
            sigma,
        }
    }

    /// Evaluates $\varphi(t) = f(t) + \frac{1}{2}\left(\frac{\sigma(1 - e^{-at})}{a}\right)^2$.
    pub fn try_value(&self, t: Time) -> Result<Real> {
        let forward_rate = self
            .term_structure
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate();
        let temp = if self.a < QL_EPSILON.sqrt() {
            self.sigma * t
        } else {
            self.sigma * (1.0 - (-self.a * t).exp()) / self.a
        };
        Ok(forward_rate + 0.5 * temp * temp)
    }
}

impl ParameterImpl for HullWhiteFittingImpl {
    fn value(&self, _params: &Array, t: Time) -> Real {
        self.try_value(t).unwrap_or(Real::NAN)
    }
}

/// Analytical term-structure fitting parameter $\varphi(t)$ for [`HullWhite`]
/// (`QuantLib::HullWhite::FittingParameter`).
#[derive(Debug, Clone)]
pub struct HullWhiteFittingParameter(TermStructureFittingParameter);

impl HullWhiteFittingParameter {
    /// Creates a `HullWhiteFittingParameter` from `term_structure`, `a`, and `sigma`.
    pub fn new(term_structure: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Self {
        let impl_ = Arc::new(HullWhiteFittingImpl::new(term_structure, a, sigma));
        Self(TermStructureFittingParameter::from_impl(impl_))
    }

    /// Returns the underlying [`Parameter`].
    #[must_use]
    pub const fn as_parameter(&self) -> &Parameter {
        self.0.as_parameter()
    }

    /// Consumes this wrapper into the underlying [`Parameter`].
    #[must_use]
    pub fn into_parameter(self) -> Parameter {
        self.0.into_parameter()
    }
}

/// Short-rate dynamics in the [`HullWhite`] model (`QuantLib::HullWhite::Dynamics`).
#[derive(Debug, Clone)]
pub struct HullWhiteDynamics {
    process: Arc<OrnsteinUhlenbeckProcess>,
    fitting: Parameter,
}

impl HullWhiteDynamics {
    /// Creates `HullWhiteDynamics` with fitting parameter `fitting`, speed `a`, and volatility `sigma`.
    pub fn new(fitting: Parameter, a: Real, sigma: Real) -> Result<Self> {
        let process = Arc::new(OrnsteinUhlenbeckProcess::with_defaults(a, sigma)?);
        Ok(Self { process, fitting })
    }
}

impl OneFactorShortRateDynamics for HullWhiteDynamics {
    fn variable(&self, t: Time, r: Rate) -> Real {
        r - self.fitting.value(t)
    }

    fn short_rate(&self, t: Time, x: Real) -> Rate {
        x + self.fitting.value(t)
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        self.process.clone()
    }
}

/// Single-factor Hull–White (extended Vasicek) model (`QuantLib::HullWhite`):
/// $$dr_t = (\theta(t) - a r_t)\,dt + \sigma\,dW_t.$$
#[derive(Clone)]
pub struct HullWhite {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    r0: Rate,
    phi: Parameter,
}

impl std::fmt::Debug for HullWhite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HullWhite")
            .field("a", &self.a())
            .field("sigma", &self.sigma())
            .field("r0", &self.r0)
            .finish_non_exhaustive()
    }
}

impl HullWhite {
    /// Creates a `HullWhite` model fitted to `term_structure` with reversion `a` and `sigma`.
    pub fn new(term_structure: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Result<Self> {
        let r0 = term_structure
            .forward_rate_time(
                0.0,
                0.0,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();
        let mut base = CalibratedModelBase::new(4);
        base.set_argument(
            0,
            ConstantParameter::with_value(a, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(1, NullParameter::new().into_parameter())?;
        base.set_argument(
            2,
            ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(3, NullParameter::new().into_parameter())?;

        let phi = HullWhiteFittingParameter::new(term_structure.clone(), a, sigma).into_parameter();
        let mut model = Self {
            base,
            term_structure,
            r0,
            phi,
        };
        model.generate_arguments()?;
        Ok(model)
    }

    /// Creates a `HullWhite` model with QuantLib defaults `a = 0.1` and `sigma = 0.01`.
    pub fn with_defaults(term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        Self::new(term_structure, 0.1, 0.01)
    }

    /// Re-attaches a new yield curve snapshot and recomputes `r0` and `phi`.
    pub fn with_term_structure(&self, term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        let mut updated = self.clone();
        updated.term_structure = term_structure;
        updated.generate_arguments()?;
        Ok(updated)
    }

    /// Updates the yield curve snapshot in place and recomputes `r0` and `phi`.
    pub fn set_term_structure(
        &mut self,
        term_structure: Arc<dyn YieldTermStructure>,
    ) -> Result<()> {
        self.term_structure = term_structure;
        self.generate_arguments()
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub fn a(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Returns the instantaneous short rate $r_0$ at $t = 0$.
    #[must_use]
    pub const fn r0(&self) -> Rate {
        self.r0
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }

    /// Returns the fixed-reversion parameter mask (`[true, false]`) matching
    /// `QuantLib::HullWhite::FixedReversion()`.
    #[must_use]
    pub fn fixed_reversion() -> Vec<bool> {
        vec![true, false]
    }

    /// Futures convexity bias (Kirikos & Novak, March 1997) matching
    /// `QuantLib::HullWhite::convexityBias`.
    pub fn convexity_bias(
        futures_price: Real,
        t: Time,
        maturity: Time,
        sigma: Real,
        a: Real,
    ) -> Result<Rate> {
        ql_require!(
            futures_price >= 0.0,
            "negative futures price ({futures_price}) not allowed"
        );
        ql_require!(t >= 0.0, "negative t ({t}) not allowed");
        ql_require!(
            maturity >= t,
            "T ({maturity}) must not be less than t ({t})"
        );
        ql_require!(sigma >= 0.0, "negative sigma ({sigma}) not allowed");
        ql_require!(a >= 0.0, "negative a ({a}) not allowed");

        let temp = |x: Real| -> Real {
            if a < QL_EPSILON {
                x
            } else {
                (1.0 - (-a * x).exp()) / a
            }
        };

        let delta_t = maturity - t;
        let temp_delta_t = temp(delta_t);
        let half_sigma2 = sigma * sigma / 2.0;

        let lambda = temp(2.0 * t) * temp_delta_t;
        let temp_t = temp(t);
        let phi = temp_t * temp_t;
        let z = half_sigma2 * (lambda + phi);

        let future_rate = (100.0 - futures_price) / 100.0;
        if delta_t < QL_EPSILON {
            Ok(z)
        } else {
            Ok((1.0 - (-z * temp_delta_t).exp()) * (future_rate + 1.0 / delta_t))
        }
    }
}

impl CalibratedModel for HullWhite {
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

    fn generate_arguments(&mut self) -> Result<()> {
        self.r0 = self
            .term_structure
            .zero_rate_time(0.0, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate();
        self.phi =
            HullWhiteFittingParameter::new(self.term_structure.clone(), self.a(), self.sigma())
                .into_parameter();
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl TermStructureConsistentModel for HullWhite {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ShortRateModel for HullWhite {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let phi = TermStructureFittingParameter::new(self.term_structure.clone());
        let numeric_dynamics: Arc<dyn OneFactorShortRateDynamics> = Arc::new(
            HullWhiteDynamics::new(phi.as_parameter().clone(), self.a(), self.sigma())?,
        );
        let trinomial =
            TrinomialTree::new(numeric_dynamics.process().as_ref(), grid.clone(), false)?;
        let n_steps = grid.len().saturating_sub(1);
        let dx_vals: Vec<Real> = (0..n_steps).map(|i| trinomial.dx(i)).collect();
        let x0_vals: Vec<Real> = (0..n_steps).map(|i| trinomial.underlying(i, 0)).collect();

        let numeric_tree = OneFactorShortRateTree::new(trinomial, numeric_dynamics)?;
        if let Some(impl_) = phi.numerical_impl() {
            impl_.reset();
            for i in 0..n_steps {
                let discount_bond = self.term_structure.discount_time(grid[i + 1], false)?;
                let state_prices = numeric_tree.state_prices(i)?;
                let size = numeric_tree.size(i);
                let dt = grid.dt(i);
                let dx = dx_vals[i];
                let mut x = x0_vals[i];
                let mut value = 0.0;
                for j in 0..size {
                    value += state_prices[j] * (-x * dt).exp();
                    x += dx;
                }
                value = (value / discount_bond).ln() / dt;
                impl_.set(grid[i], value);
            }
        }
        Ok(Arc::new(numeric_tree))
    }
}

impl OneFactorModel for HullWhite {
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        Ok(Arc::new(HullWhiteDynamics::new(
            self.phi.clone(),
            self.a(),
            self.sigma(),
        )?))
    }
}

impl AffineModel for HullWhite {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        self.term_structure.discount_time(t, false)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(
            !factors.is_empty(),
            "HullWhite discount_bond requires at least one state factor"
        );
        self.discount_bond_rate(now, maturity, factors[0])
    }

    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        let a = self.a();
        let v = if a < QL_EPSILON.sqrt() {
            self.sigma() * self.b_factor(maturity, bond_maturity)? * maturity.sqrt()
        } else {
            self.sigma()
                * self.b_factor(maturity, bond_maturity)?
                * (0.5 * (1.0 - (-2.0 * a * maturity).exp()) / a).sqrt()
        };
        let f = self.term_structure.discount_time(bond_maturity, false)?;
        let k = self.term_structure.discount_time(maturity, false)? * strike;
        black_formula(option_type, k, f, v, 1.0, 0.0)
    }

    fn discount_bond_option_with_start(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_start: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        let a = self.a();
        let v = if a < QL_EPSILON.sqrt() {
            self.sigma() * self.b_factor(bond_start, bond_maturity)? * maturity.sqrt()
        } else {
            let c = (-2.0 * a * (bond_start - maturity)).exp()
                - (-2.0 * a * bond_start).exp()
                - 2.0
                    * ((-a * (bond_start + bond_maturity - 2.0 * maturity)).exp()
                        - (-a * (bond_start + bond_maturity)).exp())
                + (-2.0 * a * (bond_maturity - maturity)).exp()
                - (-2.0 * a * bond_maturity).exp();
            self.sigma() / (a * (2.0 * a).sqrt()) * c.max(0.0).sqrt()
        };
        let f = self.term_structure.discount_time(bond_maturity, false)?;
        let k = self.term_structure.discount_time(bond_start, false)? * strike;
        black_formula(option_type, k, f, v, 1.0, 0.0)
    }
}

impl OneFactorAffineModel for HullWhite {
    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let discount1 = self.term_structure.discount_time(t, false)?;
        let discount2 = self.term_structure.discount_time(maturity, false)?;
        let forward = self
            .term_structure
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate();
        let b_tt = self.b_factor(t, maturity)?;
        let temp = self.sigma() * b_tt;
        let value = b_tt * forward - 0.25 * temp * temp * self.b_factor(0.0, 2.0 * t)?;
        Ok(value.exp() * discount2 / discount1)
    }

    fn b_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let a = self.a();
        if a < QL_EPSILON.sqrt() {
            Ok(maturity - t)
        } else {
            Ok((1.0 - (-a * (maturity - t)).exp()) / a)
        }
    }
}
