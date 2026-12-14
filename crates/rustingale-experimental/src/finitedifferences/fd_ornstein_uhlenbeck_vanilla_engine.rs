//! Finite-difference engine for vanilla options on an Ornstein-Uhlenbeck
//! process (`ql/experimental/finitedifferences/fdornsteinuhlenbeckvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, Real, Result, Size, StrikedPayoff, Time};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    Fdm1DimSolver, FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmLinearOpIterator,
    FdmMesher, FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc, fdm_simple_process_1d_mesher,
};
use rustingale_models::finitedifferences::{FdmOrnsteinUhlenbeckOp, vanilla_step_conditions};
use rustingale_models::processes::OrnsteinUhlenbeckProcess;
use rustingale_termstructures::yields::YieldTermStructure;

type Underlying = Arc<dyn Fn(Real) -> Real + Send + Sync>;

/// Prices vanilla options whose underlying is an Ornstein-Uhlenbeck process,
/// or a function of one, by finite differences
/// (`QuantLib::FdOrnsteinUhlenbeckVanillaEngine`).
///
/// European, American and Bermudan exercise are handled. Value, delta,
/// gamma and theta are given, with respect to the process's value.
///
/// Deviations: the underlying can be a function of the process, set by
/// [`Self::with_underlying`]; C++ needs a payoff class that applies it.
/// Discrete dividends are not supported: C++ takes them off the exponential
/// of the process's value, which is not the underlying. An option whose
/// exercise date is before the curve's reference date is expired and worth
/// nothing; one expiring on it is worth its intrinsic value, without greeks.
#[derive(Clone)]
pub struct FdOrnsteinUhlenbeckVanillaEngine {
    process: OrnsteinUhlenbeckProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    underlying: Underlying,
    t_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    epsilon: Real,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdOrnsteinUhlenbeckVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdOrnsteinUhlenbeckVanillaEngine")
            .field("process", &self.process)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("damping_steps", &self.damping_steps)
            .field("epsilon", &self.epsilon)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdOrnsteinUhlenbeckVanillaEngine {
    /// Engine on `process`, discounting on `discount_curve`, with C++'s
    /// defaults: 100 time steps, 100 grid points, no damping, `epsilon`
    /// 1e-4 and the Douglas scheme.
    pub fn new(
        process: OrnsteinUhlenbeckProcess,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            process,
            discount_curve,
            underlying: Arc::new(|x| x),
            t_grid: 100,
            x_grid: 100,
            damping_steps: 0,
            epsilon: 1.0e-4,
            scheme: FdmSchemeDesc::douglas(),
        }
    }

    /// Takes `underlying` of the process's value as the option's underlying.
    #[must_use]
    pub fn with_underlying(
        mut self,
        underlying: impl Fn(Real) -> Real + Send + Sync + 'static,
    ) -> Self {
        self.underlying = Arc::new(underlying);
        self
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `x_grid` grid points.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Takes `damping_steps` implicit Euler steps before the scheme's.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Bounds the grid at the `epsilon` and `1 - epsilon` quantiles.
    #[must_use]
    pub const fn with_epsilon(mut self, epsilon: Real) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

/// The payoff at the grid points, not averaged over the cells.
struct InnerValue {
    payoff: StrikedPayoff,
    underlying: Underlying,
    mesher: Arc<dyn FdmMesher>,
}

impl FdmInnerValueCalculator for InnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        let x = self.mesher.location(iter, 0);
        Ok(self.payoff.value((self.underlying)(x)))
    }
}

impl PricingEngine<VanillaOption> for FdOrnsteinUhlenbeckVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let day_counter = self.discount_curve.day_counter();
        let reference_date = self.discount_curve.reference_date();
        let exercise = option.exercise();
        let maturity_date = exercise.last_date()?;
        if maturity_date < reference_date {
            return Ok(OptionResults::from_value(0.0));
        }
        let payoff = *option.payoff();
        let x0 = self.process.x0();
        let maturity = day_counter.year_fraction(reference_date, maturity_date);
        if maturity <= 0.0 {
            let intrinsic = payoff.value((self.underlying)(x0));
            return Ok(OptionResults::from_value(intrinsic));
        }

        let locations = fdm_simple_process_1d_mesher(
            self.x_grid,
            &self.process,
            maturity,
            1,
            self.epsilon,
            None,
        )?;
        let mesher: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(Arc::new(locations))?);
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(InnerValue {
            payoff,
            underlying: Arc::clone(&self.underlying),
            mesher: Arc::clone(&mesher),
        });
        let conditions = vanilla_step_conditions(
            &[],
            exercise,
            &mesher,
            &calculator,
            reference_date,
            day_counter,
        )?;
        let op = FdmOrnsteinUhlenbeckOp::new(
            &mesher,
            &self.process,
            Arc::clone(&self.discount_curve),
            0,
        )?;
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let solver = Fdm1DimSolver::new(&desc, self.scheme, Box::new(op))?;
        Ok(OptionResults {
            delta: Some(solver.derivative_x(x0)?),
            gamma: Some(solver.derivative_xx(x0)?),
            theta: solver.theta_at(x0)?,
            ..OptionResults::from_value(solver.interpolate_at(x0)?)
        })
    }
}
