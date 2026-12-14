//! Black–Karasinski log-normal short-rate model matching
//! `ql/models/shortrate/onefactormodels/blackkarasinski.{hpp,cpp}`.

use crate::calibration::model::{
    CalibratedModel, CalibratedModelBase, CalibrationResult, ShortRateModel,
    TermStructureConsistentModel,
};
use crate::calibration::parameter::{ConstantParameter, Parameter, TermStructureFittingParameter};
use crate::processes::short_rate::OrnsteinUhlenbeckProcess;
use crate::shortrate::one_factor::{
    OneFactorModel, OneFactorShortRateDynamics, OneFactorShortRateTree,
};
use rustingale_core::{QlError, Rate, Real, Result, Time};
use rustingale_math::Array;
use rustingale_math::optimization::{Constraint, PositiveConstraint};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::{Lattice, Tree, TrinomialTree};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Short-rate dynamics in the [`BlackKarasinski`] model (`QuantLib::BlackKarasinski::Dynamics`):
/// $$r_t = e^{\varphi(t) + x_t}.$$
#[derive(Debug, Clone)]
pub struct BlackKarasinskiDynamics {
    process: Arc<OrnsteinUhlenbeckProcess>,
    fitting: Parameter,
}

impl BlackKarasinskiDynamics {
    /// Creates `BlackKarasinskiDynamics`.
    pub fn new(fitting: Parameter, alpha: Real, sigma: Real) -> Result<Self> {
        let process = Arc::new(OrnsteinUhlenbeckProcess::with_defaults(alpha, sigma)?);
        Ok(Self { process, fitting })
    }
}

impl OneFactorShortRateDynamics for BlackKarasinskiDynamics {
    fn variable(&self, t: Time, r: Rate) -> Real {
        r.ln() - self.fitting.value(t)
    }

    fn short_rate(&self, t: Time, x: Real) -> Rate {
        (x + self.fitting.value(t)).exp()
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        self.process.clone()
    }
}

/// Black–Karasinski short-rate model (`QuantLib::BlackKarasinski`):
/// $$d\ln r_t = (\theta(t) - \alpha \ln r_t)\,dt + \sigma\,dW_t.$$
#[derive(Clone)]
pub struct BlackKarasinski {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    phi: TermStructureFittingParameter,
}

impl std::fmt::Debug for BlackKarasinski {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackKarasinski")
            .field("a", &self.a())
            .field("sigma", &self.sigma())
            .finish_non_exhaustive()
    }
}

impl BlackKarasinski {
    /// Creates a `BlackKarasinski` model fitted to `term_structure` with parameters `(a, sigma)`.
    pub fn new(term_structure: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Result<Self> {
        let mut base = CalibratedModelBase::new(2);
        base.set_argument(
            0,
            ConstantParameter::with_value(a, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        let phi = TermStructureFittingParameter::new(term_structure.clone());
        Ok(Self {
            base,
            term_structure,
            phi,
        })
    }

    /// Creates a `BlackKarasinski` model with QuantLib defaults `a = 0.1` and `sigma = 0.1`.
    pub fn with_defaults(term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        Self::new(term_structure, 0.1, 0.1)
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub fn a(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Returns the log-rate volatility $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }
}

impl CalibratedModel for BlackKarasinski {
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

impl TermStructureConsistentModel for BlackKarasinski {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ShortRateModel for BlackKarasinski {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let numeric_dynamics: Arc<dyn OneFactorShortRateDynamics> = Arc::new(
            BlackKarasinskiDynamics::new(self.phi.as_parameter().clone(), self.a(), self.sigma())?,
        );
        let trinomial =
            TrinomialTree::new(numeric_dynamics.process().as_ref(), grid.clone(), false)?;
        let n_steps = grid.len().saturating_sub(1);
        let dx_vals: Vec<Real> = (0..n_steps).map(|i| trinomial.dx(i)).collect();
        let x0_vals: Vec<Real> = (0..n_steps).map(|i| trinomial.underlying(i, 0)).collect();

        let numeric_tree = OneFactorShortRateTree::new(trinomial, numeric_dynamics)?;
        let impl_ = self
            .phi
            .numerical_impl()
            .ok_or_else(|| QlError::InvalidOperation("expected numerical fitting impl".into()))?;
        impl_.reset();

        let mut value = 1.0;
        let v_min = -50.0;
        let v_max = 50.0;
        for i in 0..n_steps {
            let discount_bond = self.term_structure.discount_time(grid[i + 1], false)?;
            let x_min = x0_vals[i];
            let dx = dx_vals[i];
            let dt = grid.dt(i);
            let size = numeric_tree.size(i);
            let state_prices = numeric_tree.state_prices(i)?;

            let mut solver = Brent::new();
            solver.set_max_evaluations(1000);
            value = solver.solve_with_bracket(
                |theta| {
                    let mut diff = discount_bond;
                    let mut x = x_min;
                    for j in 0..size {
                        let discount = (-(theta + x).exp() * dt).exp();
                        diff -= state_prices[j] * discount;
                        x += dx;
                    }
                    diff
                },
                1e-7,
                value,
                v_min,
                v_max,
            )?;
            impl_.set(grid[i], value);
        }
        Ok(Arc::new(numeric_tree))
    }
}

impl OneFactorModel for BlackKarasinski {
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        let steps = 50;
        let max_t = self.term_structure.max_time();
        let grid = TimeGrid::new(max_t, steps)?;
        let _ = self.tree(&grid)?;
        Ok(Arc::new(BlackKarasinskiDynamics::new(
            self.phi.as_parameter().clone(),
            self.a(),
            self.sigma(),
        )?))
    }
}
