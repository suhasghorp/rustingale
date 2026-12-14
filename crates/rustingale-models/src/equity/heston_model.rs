//! Heston stochastic-volatility model and piecewise time-dependent Heston model matching
//! `ql/models/equity/hestonmodel.{hpp,cpp}` and
//! `ql/models/equity/piecewisetimedependenthestonmodel.{hpp,cpp}`.

use crate::calibration::model::{CalibratedModel, CalibratedModelBase, CalibrationResult};
use crate::calibration::parameter::{ConstantParameter, Parameter};
use crate::processes::heston::HestonProcess;
use rustingale_core::{Quote, Real, Result, Time};
use rustingale_math::Array;
use rustingale_math::optimization::{BoundaryConstraint, Constraint, PositiveConstraint};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Feller condition constraint $\sigma \ge 0$ and $\sigma^2 < 2\kappa\theta$
/// (`QuantLib::HestonModel::FellerConstraint`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HestonFellerConstraint;

impl Constraint for HestonFellerConstraint {
    fn test(&self, params: &Array) -> bool {
        if params.len() < 3 {
            return false;
        }
        let theta = params[0];
        let kappa = params[1];
        let sigma = params[2];
        sigma >= 0.0 && sigma * sigma < 2.0 * kappa * theta
    }
}

/// Calibrated Heston stochastic-volatility equity model (`QuantLib::HestonModel`).
#[derive(Clone)]
pub struct HestonModel {
    base: CalibratedModelBase,
    process: Arc<HestonProcess>,
}

impl std::fmt::Debug for HestonModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonModel")
            .field("theta", &self.theta())
            .field("kappa", &self.kappa())
            .field("sigma", &self.sigma())
            .field("rho", &self.rho())
            .field("v0", &self.v0())
            .finish_non_exhaustive()
    }
}

impl HestonModel {
    /// Creates a `HestonModel` wrapping `process`.
    ///
    /// Parameter order matches QuantLib: `[theta, kappa, sigma, rho, v0]`.
    pub fn new(process: Arc<HestonProcess>) -> Result<Self> {
        let mut base = CalibratedModelBase::new(5);
        base.set_argument(
            0,
            ConstantParameter::with_value(process.theta(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(process.kappa(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            2,
            ConstantParameter::with_value(process.sigma(), Arc::new(PositiveConstraint))?
                .into_parameter(),
        )?;
        base.set_argument(
            3,
            ConstantParameter::with_value(
                process.rho(),
                Arc::new(BoundaryConstraint::new(-1.0, 1.0)),
            )?
            .into_parameter(),
        )?;
        base.set_argument(
            4,
            ConstantParameter::with_value(process.v0(), Arc::new(PositiveConstraint))?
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

    /// Returns the underlying [`HestonProcess`].
    #[must_use]
    pub const fn process(&self) -> &Arc<HestonProcess> {
        &self.process
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for HestonModel {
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

/// Piecewise time-dependent Heston model (`QuantLib::PiecewiseTimeDependentHestonModel`).
#[derive(Clone)]
pub struct PiecewiseTimeDependentHestonModel {
    base: CalibratedModelBase,
    s0: Arc<dyn Quote>,
    risk_free_rate: Arc<dyn YieldTermStructure>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    time_grid: TimeGrid,
}

impl std::fmt::Debug for PiecewiseTimeDependentHestonModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseTimeDependentHestonModel")
            .field("v0", &self.v0())
            .field("grid_len", &self.time_grid.len())
            .finish_non_exhaustive()
    }
}

impl PiecewiseTimeDependentHestonModel {
    /// Creates a `PiecewiseTimeDependentHestonModel` with time-dependent parameters
    /// `theta`, `kappa`, `sigma`, `rho` over `time_grid`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::PiecewiseTimeDependentHestonModel constructor"
    )]
    pub fn new(
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        s0: Arc<dyn Quote>,
        v0: Real,
        theta: Parameter,
        kappa: Parameter,
        sigma: Parameter,
        rho: Parameter,
        time_grid: TimeGrid,
    ) -> Result<Self> {
        let mut base = CalibratedModelBase::new(5);
        base.set_argument(0, theta)?;
        base.set_argument(1, kappa)?;
        base.set_argument(2, sigma)?;
        base.set_argument(3, rho)?;
        base.set_argument(
            4,
            ConstantParameter::with_value(v0, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        Ok(Self {
            base,
            s0,
            risk_free_rate,
            dividend_yield,
            time_grid,
        })
    }

    /// Variance mean-reversion level $\theta(t)$.
    #[must_use]
    pub fn theta(&self, t: Time) -> Real {
        self.base.arguments()[0].value(t)
    }

    /// Variance mean-reversion speed $\kappa(t)$.
    #[must_use]
    pub fn kappa(&self, t: Time) -> Real {
        self.base.arguments()[1].value(t)
    }

    /// Volatility of variance $\sigma(t)$.
    #[must_use]
    pub fn sigma(&self, t: Time) -> Real {
        self.base.arguments()[2].value(t)
    }

    /// Correlation $\rho(t)$.
    #[must_use]
    pub fn rho(&self, t: Time) -> Real {
        self.base.arguments()[3].value(t)
    }

    /// Spot variance $v_0$.
    #[must_use]
    pub fn v0(&self) -> Real {
        self.base.arguments()[4].value(0.0)
    }

    /// Spot underlying value $S_0$.
    pub fn s0(&self) -> Result<Real> {
        self.s0.value()
    }

    /// Returns the spot quote handle.
    #[must_use]
    pub const fn s0_quote(&self) -> &Arc<dyn Quote> {
        &self.s0
    }

    /// Returns the piecewise parameter time grid.
    #[must_use]
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Returns the dividend yield curve.
    #[must_use]
    pub const fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.dividend_yield
    }

    /// Returns the risk-free rate curve.
    #[must_use]
    pub const fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.risk_free_rate
    }

    /// Returns the calibration state base.
    #[must_use]
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

impl CalibratedModel for PiecewiseTimeDependentHestonModel {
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
