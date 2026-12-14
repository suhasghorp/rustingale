//! Finite-difference engine for vanilla options with a Cox-Ingersoll-Ross
//! short rate (`ql/pricingengines/vanilla/fdcirvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{Payoff, Real, Result, Size, StrikedTypePayoff};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc, fdm_simple_process_1d_mesher,
};
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmCirSolver, FdmQuantoHelper, fdm_black_scholes_mesher,
    vanilla_step_conditions,
};
use rustingale_models::processes::{CoxIngersollRossProcess, GeneralizedBlackScholesProcess};

use super::expired_results;

/// Prices vanilla options on a Black-Scholes equity whose short rate
/// follows a CIR process, correlated by `rho`, on an `(ln S, r)` grid
/// (`QuantLib::FdCIRVanillaEngine`).
///
/// The rate grid follows the CIR process's quantiles; the equity grid is
/// the Black-Scholes one, concentrated at the strike. Discrete dividends
/// and European, American and Bermudan exercise are handled. Value, delta,
/// gamma and theta are given at the spot and the CIR process's `x0`. The
/// Black-Scholes process's risk-free curve sets the dates and times only:
/// the rate is the CIR one. With a quanto helper the equity drift is lowered
/// by its adjustment; C++'s helper moves only the equity grid, so that its
/// price is not the quanto one. An option whose exercise date is before the
/// reference date is expired and worth nothing; one expiring on it is worth
/// its exercise value, without Greeks (C++ counts it as expired; the grid
/// is degenerate there).
#[derive(Clone)]
pub struct FdCirVanillaEngine {
    cir_process: Arc<CoxIngersollRossProcess>,
    bs_process: Arc<GeneralizedBlackScholesProcess>,
    rho: Real,
    dividends: Vec<Arc<dyn Dividend>>,
    t_grid: Size,
    x_grid: Size,
    r_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
}

impl std::fmt::Debug for FdCirVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdCirVanillaEngine")
            .field("cir_process", &self.cir_process)
            .field("bs_process", &self.bs_process)
            .field("rho", &self.rho)
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("r_grid", &self.r_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .field("quanto", &self.quanto_helper.is_some())
            .finish()
    }
}

impl FdCirVanillaEngine {
    /// Engine with C++'s `MakeFdCIRVanillaEngine` defaults: 10 time steps,
    /// 100 points in `ln S` and in `r`, no damping, modified Hundsdorfer.
    pub fn new(
        cir_process: Arc<CoxIngersollRossProcess>,
        bs_process: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Self {
        Self {
            cir_process,
            bs_process,
            rho,
            dividends: Vec::new(),
            t_grid: 10,
            x_grid: 100,
            r_grid: 100,
            damping_steps: 0,
            scheme: FdmSchemeDesc::modified_hundsdorfer(),
            quanto_helper: None,
        }
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `x_grid` points in `ln S`.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Uses `r_grid` points in the short rate.
    #[must_use]
    pub const fn with_r_grid(mut self, r_grid: Size) -> Self {
        self.r_grid = r_grid;
        self
    }

    /// Takes `damping_steps` implicit Euler steps before the scheme's.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }

    /// Pays the discrete cash `dividends`.
    #[must_use]
    pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
        self.dividends = dividends;
        self
    }

    /// Prices a quanto option: the equity drift is lowered by
    /// `quanto_helper`'s adjustment.
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Arc<FdmQuantoHelper>) -> Self {
        self.quanto_helper = Some(quanto_helper);
        self
    }
}

impl PricingEngine<VanillaOption> for FdCirVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = self.bs_process.as_ref();
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let exercise = option.exercise();
        let exercise_date = exercise.last_date()?;
        if exercise_date < reference_date {
            return Ok(expired_results());
        }
        let maturity = process.time(exercise_date)?;
        let payoff = *option.payoff();
        if maturity <= 0.0 {
            return Ok(OptionResults::from_value(payoff.value(process.x0())));
        }
        let strike = payoff.strike();

        // 1. Mesher: ln S, then the short rate
        let rate_mesher = fdm_simple_process_1d_mesher(
            self.r_grid,
            self.cir_process.as_ref(),
            maturity,
            self.t_grid,
            1e-4,
            None,
        )?;
        let params = FdmBlackScholesMesherParams {
            c_point: Some((strike, 0.1)),
            quanto_helper: self.quanto_helper.clone(),
            ..FdmBlackScholesMesherParams::default()
        };
        let equity_mesher = fdm_black_scholes_mesher(
            self.x_grid,
            process,
            maturity,
            strike,
            &params,
            &self.dividends,
        )?;
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            Arc::new(equity_mesher),
            Arc::new(rate_mesher),
        )?);

        // 2. Calculator and step conditions
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmLogInnerValue::new(
            Arc::new(move |s| payoff.value(s)),
            Arc::clone(&mesher),
            0,
        ));
        let conditions = vanilla_step_conditions(
            &self.dividends,
            exercise,
            &mesher,
            &calculator,
            reference_date,
            risk_free.day_counter(),
        )?;

        // 3. No boundary conditions; 4. solver
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let solver = FdmCirSolver::new(
            &self.cir_process,
            process,
            &desc,
            self.scheme,
            self.rho,
            strike,
            self.quanto_helper.clone(),
        )?;
        let (spot, r0) = (process.x0(), self.cir_process.x0());
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot, r0)?),
            gamma: Some(solver.gamma_at(spot, r0)?),
            theta: solver.theta_at(spot, r0)?,
            ..OptionResults::from_value(solver.value_at(spot, r0)?)
        })
    }
}
