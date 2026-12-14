//! Bates stochastic-volatility jump-diffusion models matching
//! `ql/models/equity/batesmodel.{hpp,cpp}`.

use crate::calibration::model::{CalibratedModel, CalibratedModelBase, CalibrationResult};
use crate::calibration::parameter::ConstantParameter;
use crate::processes::heston::{BatesProcess, HestonProcess};
use rustingale_core::{Real, Result};
use rustingale_math::Array;
use rustingale_math::optimization::{
    BoundaryConstraint, Constraint, NoConstraint, PositiveConstraint,
};
use std::sync::Arc;

fn make_heston_base(
    n_args: usize,
    theta: Real,
    kappa: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
) -> Result<CalibratedModelBase> {
    let mut base = CalibratedModelBase::new(n_args);
    base.set_argument(
        0,
        ConstantParameter::with_value(theta, Arc::new(PositiveConstraint))?.into_parameter(),
    )?;
    base.set_argument(
        1,
        ConstantParameter::with_value(kappa, Arc::new(PositiveConstraint))?.into_parameter(),
    )?;
    base.set_argument(
        2,
        ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter(),
    )?;
    base.set_argument(
        3,
        ConstantParameter::with_value(rho, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
            .into_parameter(),
    )?;
    base.set_argument(
        4,
        ConstantParameter::with_value(v0, Arc::new(PositiveConstraint))?.into_parameter(),
    )?;
    Ok(base)
}

/// Bates stochastic-volatility jump-diffusion model (`QuantLib::BatesModel`).
///
/// Parameters: `[theta, kappa, sigma, rho, v0, nu, delta, lambda]`.
#[derive(Clone)]
pub struct BatesModel {
    base: CalibratedModelBase,
    process: Arc<BatesProcess>,
}

impl std::fmt::Debug for BatesModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatesModel")
            .field("theta", &self.theta())
            .field("kappa", &self.kappa())
            .field("sigma", &self.sigma())
            .field("rho", &self.rho())
            .field("v0", &self.v0())
            .field("nu", &self.nu())
            .field("delta", &self.delta())
            .field("lambda", &self.lambda())
            .finish_non_exhaustive()
    }
}

impl BatesModel {
    /// Creates a `BatesModel` wrapping `process`.
    pub fn new(process: Arc<BatesProcess>) -> Result<Self> {
        let mut base = make_heston_base(
            8,
            process.theta(),
            process.kappa(),
            process.sigma(),
            process.rho(),
            process.v0(),
        )?;
        base.set_argument(
            5,
            ConstantParameter::with_value(process.nu(), Arc::new(NoConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            6,
            ConstantParameter::with_value(process.delta(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            7,
            ConstantParameter::with_value(process.lambda(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        let mut model = Self { base, process };
        model.generate_arguments()?;
        Ok(model)
    }

    /// Variance mean-reversion level $\theta$.
    #[must_use]
    pub fn theta(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Variance mean-reversion speed $\kappa$.
    #[must_use]
    pub fn kappa(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Volatility of variance $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Spot–variance correlation $\rho$.
    #[must_use]
    pub fn rho(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Initial variance $v_0$.
    #[must_use]
    pub fn v0(&self) -> Real {
        self.base.arguments()[4].value(0.0)
    }

    /// Mean log-jump size $\nu$.
    #[must_use]
    pub fn nu(&self) -> Real {
        self.base.arguments()[5].value(0.0)
    }

    /// Log-jump standard deviation $\delta$.
    #[must_use]
    pub fn delta(&self) -> Real {
        self.base.arguments()[6].value(0.0)
    }

    /// Jump arrival intensity $\lambda$.
    #[must_use]
    pub fn lambda(&self) -> Real {
        self.base.arguments()[7].value(0.0)
    }

    /// Returns the underlying [`BatesProcess`].
    #[must_use]
    pub const fn process(&self) -> &Arc<BatesProcess> {
        &self.process
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for BatesModel {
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
        self.process = Arc::new(BatesProcess::with_discretization(
            self.process.risk_free_rate().clone(),
            self.process.dividend_yield().clone(),
            self.process.s0().clone(),
            self.v0(),
            self.kappa(),
            self.theta(),
            self.sigma(),
            self.rho(),
            self.lambda(),
            self.nu(),
            self.delta(),
            self.process.heston_process().discretization(),
        ));
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

/// Bates model with deterministic mean-reverting jump intensity (`QuantLib::BatesDetJumpModel`).
///
/// Parameters: `[theta, kappa, sigma, rho, v0, nu, delta, lambda, kappa_lambda, theta_lambda]`.
#[derive(Clone, Debug)]
pub struct BatesDetJumpModel {
    inner: BatesModel,
}

impl BatesDetJumpModel {
    /// Creates a `BatesDetJumpModel` wrapping `process`.
    pub fn new(process: Arc<BatesProcess>, kappa_lambda: Real, theta_lambda: Real) -> Result<Self> {
        let mut inner = BatesModel::new(process)?;
        let mut args = inner.base.arguments().to_vec();
        args.push(
            ConstantParameter::with_value(kappa_lambda, Arc::new(PositiveConstraint))?
                .into_parameter(),
        );
        args.push(
            ConstantParameter::with_value(theta_lambda, Arc::new(PositiveConstraint))?
                .into_parameter(),
        );
        inner.base = CalibratedModelBase::from_arguments(args);
        Ok(Self { inner })
    }

    /// Returns the jump-intensity reversion speed $\kappa_\lambda$.
    #[must_use]
    pub fn kappa_lambda(&self) -> Real {
        self.inner.base.arguments()[8].value(0.0)
    }

    /// Returns the jump-intensity long-run level $\theta_\lambda$.
    #[must_use]
    pub fn theta_lambda(&self) -> Real {
        self.inner.base.arguments()[9].value(0.0)
    }

    /// Returns the underlying [`BatesModel`].
    #[must_use]
    pub const fn bates(&self) -> &BatesModel {
        &self.inner
    }
}

impl CalibratedModel for BatesDetJumpModel {
    fn params(&self) -> Array {
        self.inner.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.inner.set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.inner.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.inner.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        self.inner.generate_arguments()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.inner.record_calibration_result(result);
    }
}

/// Bates model with Kou double-exponential jumps (`QuantLib::BatesDoubleExpModel`).
///
/// Parameters: `[theta, kappa, sigma, rho, v0, p, nu_down, nu_up, lambda]`.
#[derive(Clone)]
pub struct BatesDoubleExpModel {
    base: CalibratedModelBase,
    process: Arc<HestonProcess>,
}

impl std::fmt::Debug for BatesDoubleExpModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatesDoubleExpModel")
            .field("theta", &self.theta())
            .field("kappa", &self.kappa())
            .field("sigma", &self.sigma())
            .field("rho", &self.rho())
            .field("v0", &self.v0())
            .field("p", &self.p())
            .field("nu_down", &self.nu_down())
            .field("nu_up", &self.nu_up())
            .field("lambda", &self.lambda())
            .finish_non_exhaustive()
    }
}

impl BatesDoubleExpModel {
    /// Creates a `BatesDoubleExpModel`.
    pub fn new(
        process: Arc<HestonProcess>,
        lambda: Real,
        nu_up: Real,
        nu_down: Real,
        p: Real,
    ) -> Result<Self> {
        let mut base = make_heston_base(
            9,
            process.theta(),
            process.kappa(),
            process.sigma(),
            process.rho(),
            process.v0(),
        )?;
        base.set_argument(
            5,
            ConstantParameter::with_value(p, Arc::new(BoundaryConstraint::new(0.0, 1.0)))?
                .into_parameter(),
        )?;
        base.set_argument(
            6,
            ConstantParameter::with_value(nu_down, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            7,
            ConstantParameter::with_value(nu_up, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            8,
            ConstantParameter::with_value(lambda, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        Ok(Self { base, process })
    }

    /// Variance mean-reversion level $\theta$.
    #[must_use]
    pub fn theta(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Variance mean-reversion speed $\kappa$.
    #[must_use]
    pub fn kappa(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Volatility of variance $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Spot–variance correlation $\rho$.
    #[must_use]
    pub fn rho(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Initial variance $v_0$.
    #[must_use]
    pub fn v0(&self) -> Real {
        self.base.arguments()[4].value(0.0)
    }

    /// Upward jump probability $p$.
    #[must_use]
    pub fn p(&self) -> Real {
        self.base.arguments()[5].value(0.0)
    }

    /// Downward jump scale $\nu_{\text{down}}$.
    #[must_use]
    pub fn nu_down(&self) -> Real {
        self.base.arguments()[6].value(0.0)
    }

    /// Upward jump scale $\nu_{\text{up}}$.
    #[must_use]
    pub fn nu_up(&self) -> Real {
        self.base.arguments()[7].value(0.0)
    }

    /// Jump arrival intensity $\lambda$.
    #[must_use]
    pub fn lambda(&self) -> Real {
        self.base.arguments()[8].value(0.0)
    }

    /// Returns the underlying [`HestonProcess`].
    #[must_use]
    pub const fn process(&self) -> &Arc<HestonProcess> {
        &self.process
    }
}

impl CalibratedModel for BatesDoubleExpModel {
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
        self.process = Arc::new(HestonProcess::with_discretization(
            self.process.risk_free_rate().clone(),
            self.process.dividend_yield().clone(),
            self.process.s0().clone(),
            self.v0(),
            self.kappa(),
            self.theta(),
            self.sigma(),
            self.rho(),
            self.process.discretization(),
        ));
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

/// Bates double-exponential model with deterministic mean-reverting jump intensity
/// (`QuantLib::BatesDoubleExpDetJumpModel`).
#[derive(Clone, Debug)]
pub struct BatesDoubleExpDetJumpModel {
    inner: BatesDoubleExpModel,
}

impl BatesDoubleExpDetJumpModel {
    /// Creates a `BatesDoubleExpDetJumpModel`.
    pub fn new(
        process: Arc<HestonProcess>,
        lambda: Real,
        nu_up: Real,
        nu_down: Real,
        p: Real,
        kappa_lambda: Real,
        theta_lambda: Real,
    ) -> Result<Self> {
        let mut inner = BatesDoubleExpModel::new(process, lambda, nu_up, nu_down, p)?;
        let mut args = inner.base.arguments().to_vec();
        args.push(
            ConstantParameter::with_value(kappa_lambda, Arc::new(PositiveConstraint))?
                .into_parameter(),
        );
        args.push(
            ConstantParameter::with_value(theta_lambda, Arc::new(PositiveConstraint))?
                .into_parameter(),
        );
        inner.base = CalibratedModelBase::from_arguments(args);
        Ok(Self { inner })
    }

    /// Returns the jump-intensity reversion speed $\kappa_\lambda$.
    #[must_use]
    pub fn kappa_lambda(&self) -> Real {
        self.inner.base.arguments()[9].value(0.0)
    }

    /// Returns the jump-intensity long-run level $\theta_\lambda$.
    #[must_use]
    pub fn theta_lambda(&self) -> Real {
        self.inner.base.arguments()[10].value(0.0)
    }

    /// Returns the underlying [`BatesDoubleExpModel`].
    #[must_use]
    pub const fn double_exp(&self) -> &BatesDoubleExpModel {
        &self.inner
    }
}

impl CalibratedModel for BatesDoubleExpDetJumpModel {
    fn params(&self) -> Array {
        self.inner.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.inner.set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.inner.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.inner.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        self.inner.generate_arguments()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.inner.record_calibration_result(result);
    }
}
