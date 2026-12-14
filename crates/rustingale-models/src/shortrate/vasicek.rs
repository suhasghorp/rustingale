//! Vasicek one-factor short-rate model matching
//! `ql/models/shortrate/onefactormodels/vasicek.{hpp,cpp}`.

use crate::calibration::model::{
    AffineModel, CalibratedModel, CalibratedModelBase, CalibrationResult, ShortRateModel,
};
use crate::calibration::parameter::ConstantParameter;
use crate::processes::short_rate::OrnsteinUhlenbeckProcess;
use crate::shortrate::one_factor::{
    OneFactorAffineModel, OneFactorModel, OneFactorShortRateDynamics,
};
use rustingale_core::{
    DiscountFactor, OptionType, QL_EPSILON, Rate, Real, Result, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_math::optimization::{Constraint, NoConstraint, PositiveConstraint};
use rustingale_methods::lattices::Lattice;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::black_formula;
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Short-rate dynamics in the [`Vasicek`] model (`QuantLib::Vasicek::Dynamics`).
#[derive(Debug, Clone)]
pub struct VasicekDynamics {
    process: Arc<OrnsteinUhlenbeckProcess>,
    b: Real,
}

impl VasicekDynamics {
    /// Creates `VasicekDynamics` with mean-reversion speed `a`, level `b`, volatility `sigma`,
    /// and initial rate `r0`.
    pub fn new(a: Real, b: Real, sigma: Real, r0: Rate) -> Result<Self> {
        let process = Arc::new(OrnsteinUhlenbeckProcess::new(a, sigma, r0 - b, 0.0)?);
        Ok(Self { process, b })
    }
}

impl OneFactorShortRateDynamics for VasicekDynamics {
    fn variable(&self, _t: Time, r: Rate) -> Real {
        r - self.b
    }

    fn short_rate(&self, _t: Time, x: Real) -> Rate {
        x + self.b
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        self.process.clone()
    }
}

/// Single-factor Vasicek short-rate model (`QuantLib::Vasicek`):
/// $$dr_t = a(b - r_t)\,dt + \sigma\,dW_t.$$
#[derive(Debug, Clone)]
pub struct Vasicek {
    base: CalibratedModelBase,
    r0: Rate,
}

impl Vasicek {
    /// Creates a `Vasicek` model with explicit `(r0, a, b, sigma, lambda)`.
    pub fn new(r0: Rate, a: Real, b: Real, sigma: Real, lambda: Real) -> Result<Self> {
        let mut base = CalibratedModelBase::new(4);
        base.set_argument(
            0,
            ConstantParameter::with_value(a, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(b, Arc::new(NoConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            2,
            ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            3,
            ConstantParameter::with_value(lambda, Arc::new(NoConstraint))?.into_parameter(),
        )?;
        Ok(Self { base, r0 })
    }

    /// Creates a `Vasicek` model with QuantLib's default parameters
    /// (`r0 = 0.05, a = 0.1, b = 0.05, sigma = 0.01, lambda = 0.0`).
    pub fn with_defaults() -> Result<Self> {
        Self::new(0.05, 0.1, 0.05, 0.01, 0.0)
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub fn a(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Returns the long-run mean level $b$.
    #[must_use]
    pub fn b(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Returns the market price of risk $\lambda$.
    #[must_use]
    pub fn lambda(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Returns the initial short rate $r_0$.
    #[must_use]
    pub const fn r0(&self) -> Rate {
        self.r0
    }

    /// Returns a reference to the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for Vasicek {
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

impl ShortRateModel for Vasicek {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        self.default_one_factor_tree(grid)
    }
}

impl OneFactorModel for Vasicek {
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        Ok(Arc::new(VasicekDynamics::new(
            self.a(),
            self.b(),
            self.sigma(),
            self.r0,
        )?))
    }
}

impl AffineModel for Vasicek {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        let dyn_ = self.dynamics()?;
        let x0 = dyn_.process().x0();
        let r0 = dyn_.short_rate(0.0, x0);
        self.discount_bond_rate(0.0, t, r0)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(
            !factors.is_empty(),
            "Vasicek discount_bond requires at least one state factor"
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
        let v = if maturity.abs() < QL_EPSILON {
            0.0
        } else if a < QL_EPSILON.sqrt() {
            self.sigma() * self.b_factor(maturity, bond_maturity)? * maturity.sqrt()
        } else {
            self.sigma()
                * self.b_factor(maturity, bond_maturity)?
                * (0.5 * (1.0 - (-2.0 * a * maturity).exp()) / a).sqrt()
        };
        let f = self.discount_bond_rate(0.0, bond_maturity, self.r0)?;
        let k = self.discount_bond_rate(0.0, maturity, self.r0)? * strike;
        black_formula(option_type, k, f, v, 1.0, 0.0)
    }
}

impl OneFactorAffineModel for Vasicek {
    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let a = self.a();
        let sigma2 = self.sigma() * self.sigma();
        if a < QL_EPSILON.sqrt() {
            let tau = maturity - t;
            Ok(
                (-0.5 * self.lambda() * self.sigma() * tau * tau + sigma2 * tau * tau * tau / 6.0)
                    .exp(),
            )
        } else {
            let bt = self.b_factor(t, maturity)?;
            Ok(
                ((self.b() + self.lambda() * self.sigma() / a - 0.5 * sigma2 / (a * a))
                    * (bt - (maturity - t))
                    - 0.25 * sigma2 * bt * bt / a)
                    .exp(),
            )
        }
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
