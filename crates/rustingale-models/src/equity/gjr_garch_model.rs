//! GJR-GARCH(1,1) stochastic-volatility equity model matching
//! `ql/models/equity/gjrgarchmodel.{hpp,cpp}`.

use crate::calibration::model::{CalibratedModel, CalibratedModelBase, CalibrationResult};
use crate::calibration::parameter::ConstantParameter;
use crate::processes::heston::GjrGarchProcess;
use rustingale_core::{Real, Result};
use rustingale_math::Array;
use rustingale_math::optimization::{
    BoundaryConstraint, CompositeConstraint, Constraint, NoConstraint, PositiveConstraint,
};
use std::sync::Arc;

/// Volatility positivity constraint $\beta + \gamma \ge 0$
/// (`QuantLib::GJRGARCHModel::VolatilityConstraint`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GjrGarchVolatilityConstraint;

impl Constraint for GjrGarchVolatilityConstraint {
    fn test(&self, params: &Array) -> bool {
        if params.len() < 4 {
            return false;
        }
        let beta = params[2];
        let gamma = params[3];
        beta + gamma >= 0.0
    }
}

/// Calibrated GJR-GARCH(1,1) equity option pricing model (`QuantLib::GJRGARCHModel`).
///
/// Parameters: `[omega, alpha, beta, gamma, lambda, v0]`.
#[derive(Clone)]
pub struct GjrGarchModel {
    base: CalibratedModelBase,
    process: Arc<GjrGarchProcess>,
    constraint: Arc<dyn Constraint>,
}

impl std::fmt::Debug for GjrGarchModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GjrGarchModel")
            .field("omega", &self.omega())
            .field("alpha", &self.alpha())
            .field("beta", &self.beta())
            .field("gamma", &self.gamma())
            .field("lambda", &self.lambda())
            .field("v0", &self.v0())
            .finish_non_exhaustive()
    }
}

impl GjrGarchModel {
    /// Creates a `GjrGarchModel` wrapping `process`.
    pub fn new(process: Arc<GjrGarchProcess>) -> Result<Self> {
        let mut base = CalibratedModelBase::new(6);
        base.set_argument(
            0,
            ConstantParameter::with_value(process.omega(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(
                process.alpha(),
                Arc::new(BoundaryConstraint::new(0.0, 1.0)),
            )?
            .into_parameter(),
        )?;
        base.set_argument(
            2,
            ConstantParameter::with_value(
                process.beta(),
                Arc::new(BoundaryConstraint::new(0.0, 1.0)),
            )?
            .into_parameter(),
        )?;
        base.set_argument(
            3,
            ConstantParameter::with_value(
                process.gamma(),
                Arc::new(BoundaryConstraint::new(-1.0, 1.0)),
            )?
            .into_parameter(),
        )?;
        base.set_argument(
            4,
            ConstantParameter::with_value(process.lambda(), Arc::new(NoConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            5,
            ConstantParameter::with_value(process.v0(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        let constraint: Arc<dyn Constraint> = Arc::new(CompositeConstraint::from_arcs(
            base.constraint(),
            Arc::new(GjrGarchVolatilityConstraint),
        ));
        let mut model = Self {
            base,
            process,
            constraint,
        };
        model.generate_arguments()?;
        Ok(model)
    }

    /// Constant variance intercept $\omega$.
    #[must_use]
    pub fn omega(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Symmetric ARCH coefficient $\alpha$.
    #[must_use]
    pub fn alpha(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Persistence coefficient $\beta$.
    #[must_use]
    pub fn beta(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Asymmetric leverage coefficient $\gamma$.
    #[must_use]
    pub fn gamma(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Market price of risk $\lambda$.
    #[must_use]
    pub fn lambda(&self) -> Real {
        self.base.arguments()[4].value(0.0)
    }

    /// Spot daily variance $v_0$.
    #[must_use]
    pub fn v0(&self) -> Real {
        self.base.arguments()[5].value(0.0)
    }

    /// Returns the underlying [`GjrGarchProcess`].
    #[must_use]
    pub const fn process(&self) -> &Arc<GjrGarchProcess> {
        &self.process
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for GjrGarchModel {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.constraint.test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.constraint.clone()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        self.process = Arc::new(GjrGarchProcess::with_discretization(
            self.process.risk_free_rate().clone(),
            self.process.dividend_yield().clone(),
            self.process.s0().clone(),
            self.v0(),
            self.omega(),
            self.alpha(),
            self.beta(),
            self.gamma(),
            self.lambda(),
            self.process.days_per_year(),
            self.process.discretization(),
        ));
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}
