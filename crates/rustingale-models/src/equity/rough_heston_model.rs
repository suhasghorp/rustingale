//! Rough Heston stochastic-volatility model
//! (`ql/models/equity/roughhestonmodel.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size};
use rustingale_math::Array;
use rustingale_math::optimization::{BoundaryConstraint, Constraint, PositiveConstraint};

use crate::calibration::model::{CalibratedModel, CalibratedModelBase, CalibrationResult};
use crate::calibration::parameter::ConstantParameter;
use crate::processes::heston::HestonProcess;

/// Calibrated Heston model whose variance is driven by fractional noise
/// (`QuantLib::RoughHestonModel`).
///
/// The Hurst exponent `H` in `[0, 1/2]` sets the roughness of the variance;
/// `H = 1/2` is the classical Heston model. See El Euch and Rosenbaum, *The
/// characteristic function of rough Heston models* (2019).
#[derive(Clone)]
pub struct RoughHestonModel {
    base: CalibratedModelBase,
    process: Arc<HestonProcess>,
}

impl std::fmt::Debug for RoughHestonModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoughHestonModel")
            .field("theta", &self.theta())
            .field("kappa", &self.kappa())
            .field("sigma", &self.sigma())
            .field("rho", &self.rho())
            .field("v0", &self.v0())
            .field("hurst", &self.hurst())
            .finish_non_exhaustive()
    }
}

impl RoughHestonModel {
    /// The model with the curves, spot and parameters of `process` and the
    /// Hurst exponent `hurst`.
    ///
    /// The parameters are ordered `[theta, kappa, sigma, rho, v0, hurst]`.
    ///
    /// # Errors
    /// Returns an error if a parameter is out of its range: `theta`,
    /// `kappa`, `sigma` and `v0` positive, `rho` in `[-1, 1]` and `hurst`
    /// in `[0, 1/2]`.
    pub fn new(process: Arc<HestonProcess>, hurst: Real) -> Result<Self> {
        let positive: Arc<dyn Constraint> = Arc::new(PositiveConstraint);
        let parameters: [(Real, Arc<dyn Constraint>); 6] = [
            (process.theta(), Arc::clone(&positive)),
            (process.kappa(), Arc::clone(&positive)),
            (process.sigma(), Arc::clone(&positive)),
            (process.rho(), Arc::new(BoundaryConstraint::new(-1.0, 1.0))),
            (process.v0(), positive),
            (hurst, Arc::new(BoundaryConstraint::new(0.0, 0.5))),
        ];
        let mut base = CalibratedModelBase::new(parameters.len());
        for (i, (value, constraint)) in parameters.into_iter().enumerate() {
            base.set_argument(
                i,
                ConstantParameter::with_value(value, constraint)?.into_parameter(),
            )?;
        }
        Ok(Self { base, process })
    }

    fn argument(&self, i: Size) -> Real {
        self.base.arguments()[i].value(0.0)
    }

    /// Variance mean-reversion level.
    #[must_use]
    pub fn theta(&self) -> Real {
        self.argument(0)
    }

    /// Variance mean-reversion speed.
    #[must_use]
    pub fn kappa(&self) -> Real {
        self.argument(1)
    }

    /// Volatility of the variance.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.argument(2)
    }

    /// Correlation of the spot and the variance.
    #[must_use]
    pub fn rho(&self) -> Real {
        self.argument(3)
    }

    /// Spot variance.
    #[must_use]
    pub fn v0(&self) -> Real {
        self.argument(4)
    }

    /// Hurst exponent of the variance process.
    #[must_use]
    pub fn hurst(&self) -> Real {
        self.argument(5)
    }

    /// The classical Heston process with the model's curves, spot and
    /// current parameters, bar the Hurst exponent.
    #[must_use]
    pub const fn process(&self) -> &Arc<HestonProcess> {
        &self.process
    }
}

impl CalibratedModel for RoughHestonModel {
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
            Arc::clone(self.process.risk_free_rate()),
            Arc::clone(self.process.dividend_yield()),
            Arc::clone(self.process.s0()),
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
