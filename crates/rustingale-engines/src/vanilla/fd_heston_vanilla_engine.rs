//! Finite-difference Heston engine for vanilla options
//! (`ql/pricingengines/vanilla/fdhestonvanillaengine.{hpp,cpp}`).

use std::fmt;
use std::sync::{Arc, RwLock};

use rustingale_cashflows::Dividend;
use rustingale_core::{Payoff, QlError, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::HestonModel;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmHestonSolver, FdmHestonVarianceMesher,
    FdmHestonVarianceMesherParams, FdmQuantoHelper, fdm_black_scholes_mesher,
    fdm_black_scholes_multi_strike_mesher, vanilla_step_conditions,
};
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::{BlackConstantVol, LocalVolTermStructure};
use rustingale_time::Calendar;
use rustingale_time::calendars::null_calendar::NullCalendar;

use super::analytic_european_engine::expired_results;

/// Prices vanilla options by solving the Heston PDE on a `(ln S, v)` grid
/// (`QuantLib::FdHestonVanillaEngine`).
///
/// Handles European, American and Bermudan exercise, discrete cash dividends
/// (spot model), a quanto adjustment ([`FdmQuantoHelper`]) and a leverage
/// function, which makes the model a stochastic local volatility one. Value,
/// delta, gamma and theta are read off the solution at today's spot and `v0`.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, 50 variance
/// points, no damping steps, the Hundsdorfer scheme, no leverage function and
/// mixing factor 1.
///
/// C++'s `enableMultipleStrikesCaching` keeps a mutable result cache. Here
/// [`with_multiple_strikes`](Self::with_multiple_strikes) only selects the
/// multi-strike equity mesher, and
/// [`calculate_strikes`](Self::calculate_strikes) returns, from one solve,
/// the results C++ would put in its cache.
pub struct FdHestonVanillaEngine {
    model: Arc<RwLock<HestonModel>>,
    dividends: Vec<Arc<dyn Dividend>>,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
    t_grid: Size,
    x_grid: Size,
    v_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
    leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
    mixing_factor: Real,
    strikes: Vec<Real>,
}

impl fmt::Debug for FdHestonVanillaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdHestonVanillaEngine")
            .field("dividends", &self.dividends.len())
            .field("quanto", &self.quanto_helper.is_some())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("v_grid", &self.v_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .field("leverage", &self.leverage_fct.is_some())
            .field("mixing_factor", &self.mixing_factor)
            .field("strikes", &self.strikes)
            .finish_non_exhaustive()
    }
}

impl Clone for FdHestonVanillaEngine {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            dividends: self.dividends.clone(),
            quanto_helper: self.quanto_helper.clone(),
            leverage_fct: self.leverage_fct.clone(),
            strikes: self.strikes.clone(),
            ..*self
        }
    }
}

impl FdHestonVanillaEngine {
    /// Engine for `model` with C++'s defaults.
    pub fn new(model: Arc<RwLock<HestonModel>>) -> Self {
        Self {
            model,
            dividends: Vec::new(),
            quanto_helper: None,
            t_grid: 100,
            x_grid: 100,
            v_grid: 50,
            damping_steps: 0,
            scheme: FdmSchemeDesc::hundsdorfer(),
            leverage_fct: None,
            mixing_factor: 1.0,
            strikes: Vec::new(),
        }
    }

    /// Discrete cash dividends (spot model).
    #[must_use]
    pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
        self.dividends = dividends;
        self
    }

    /// Prices a quanto option: the drift is lowered by `quanto_helper`'s
    /// adjustment.
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Arc<FdmQuantoHelper>) -> Self {
        self.quanto_helper = Some(quanto_helper);
        self
    }

    /// Number of time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Number of spot points.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Number of variance points.
    #[must_use]
    pub const fn with_v_grid(mut self, v_grid: Size) -> Self {
        self.v_grid = v_grid;
        self
    }

    /// Number of implicit damping steps.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Time-stepping scheme.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }

    /// Leverage function of a stochastic local volatility model.
    #[must_use]
    pub fn with_leverage_function(mut self, leverage_fct: Arc<dyn LocalVolTermStructure>) -> Self {
        self.leverage_fct = Some(leverage_fct);
        self
    }

    /// Factor applied to the vol of vol.
    #[must_use]
    pub const fn with_mixing_factor(mut self, mixing_factor: Real) -> Self {
        self.mixing_factor = mixing_factor;
        self
    }

    /// Prices on the multi-strike equity mesher, which covers all of
    /// `strikes` so that [`calculate_strikes`](Self::calculate_strikes) can
    /// read every strike's results off one solve. Not with dividends.
    #[must_use]
    pub fn with_multiple_strikes(mut self, strikes: Vec<Real>) -> Self {
        self.strikes = strikes;
        self
    }

    /// The `(ln S, v)` mesher (`FdHestonVanillaEngine::getSolverDesc`, step 1).
    fn mesher(
        &self,
        process: &HestonProcess,
        maturity: Real,
        strike: Real,
    ) -> Result<Arc<dyn FdmMesher>> {
        let t_grid_avg_steps = (self.t_grid / 50).max(5);
        let v_mesher = FdmHestonVarianceMesher::with_leverage_function(
            self.v_grid,
            process,
            self.leverage_fct.as_ref(),
            maturity,
            &FdmHestonVarianceMesherParams {
                t_avg_steps: t_grid_avg_steps,
                epsilon: 0.0001,
                mixing_factor: self.mixing_factor,
            },
        )?;
        // C++ calls FdmBlackScholesMesher::processHelper(s0, rTS, qTS, vol)
        // with the dividend curve as rTS and the risk-free curve as qTS, so
        // the helper process has the two curves swapped; kept to place the
        // grid as C++ does
        let helper = swapped_process_helper(process, v_mesher.vola_estimate())?;
        let equity_mesher = if self.strikes.is_empty() {
            // C++'s eps 1e-4 is the default
            let params = FdmBlackScholesMesherParams {
                scale_factor: 2.0,
                c_point: Some((strike, 0.1)),
                quanto_helper: self.quanto_helper.clone(),
                ..FdmBlackScholesMesherParams::default()
            };
            fdm_black_scholes_mesher(
                self.x_grid,
                &helper,
                maturity,
                strike,
                &params,
                &self.dividends,
            )?
        } else {
            ql_require!(
                self.dividends.is_empty(),
                "multiple strikes engine does not work with discrete dividends"
            );
            fdm_black_scholes_multi_strike_mesher(
                self.x_grid,
                &helper,
                maturity,
                &self.strikes,
                0.0001,
                1.5,
                Some((strike, 0.075)),
            )?
        };
        Ok(Arc::new(FdmMesherComposite::from_2d(
            Arc::new(equity_mesher),
            Arc::new(v_mesher),
        )?))
    }
}

impl FdHestonVanillaEngine {
    /// The problem this engine solves for `option`: mesher, step
    /// conditions, payoff, maturity and time steps
    /// (`FdHestonVanillaEngine::getSolverDesc`, whose unused argument is
    /// dropped). `None` if the option has expired. With it an
    /// [`FdmHestonSolver`] can solve the same problem under another scheme.
    ///
    /// # Errors
    /// Returns an error if the mesher, payoff or step conditions cannot be
    /// built.
    pub fn solver_desc(&self, option: &VanillaOption) -> Result<Option<FdmSolverDesc>> {
        let process = self.process()?;
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let exercise = option.exercise();
        let exercise_date = exercise.last_date()?;
        if exercise_date < reference_date {
            return Ok(None);
        }
        let maturity = process.time(exercise_date)?;
        let payoff = *option.payoff();

        // 1. Mesher
        let mesher = self.mesher(&process, maturity, payoff.strike())?;

        // 2. Calculator
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmLogInnerValue::new(
            Arc::new(move |s| payoff.value(s)),
            Arc::clone(&mesher),
            0,
        ));

        // 3. Step conditions
        let conditions = vanilla_step_conditions(
            &self.dividends,
            exercise,
            &mesher,
            &calculator,
            reference_date,
            risk_free.day_counter(),
        )?;

        // 4. Boundary conditions: none. 5. Solver
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        Ok(Some(desc))
    }

    /// The model's process.
    fn process(&self) -> Result<Arc<HestonProcess>> {
        let guard = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        Ok(Arc::clone(guard.process()))
    }

    /// Solves the PDE for `option`; `None` if it has expired.
    fn solve(&self, option: &VanillaOption) -> Result<Option<Solved>> {
        let Some(desc) = self.solver_desc(option)? else {
            return Ok(None);
        };
        let process = self.process()?;
        let strike = option.payoff().strike();
        let solver = FdmHestonSolver::new(
            &process,
            &desc,
            self.scheme,
            self.leverage_fct.clone(),
            self.mixing_factor,
            self.quanto_helper.clone(),
        )?;

        Ok(Some(Solved {
            solver,
            spot: process.s0().value()?,
            v0: process.v0(),
            strike,
        }))
    }

    /// Results for every strike given to
    /// [`with_multiple_strikes`](Self::with_multiple_strikes), in that order,
    /// from the one solve at `option`'s strike: C++'s multiple-strike cache.
    /// The price for strike `K_i` is the solved one at spot `S · K / K_i`,
    /// rescaled by `K_i / K` (the Heston price is homogeneous in spot and
    /// strike).
    ///
    /// # Errors
    /// Returns an error if the solve or an interpolation fails.
    pub fn calculate_strikes(&self, option: &VanillaOption) -> Result<Vec<OptionResults>> {
        let Some(solved) = self.solve(option)? else {
            return Ok(vec![expired_results(); self.strikes.len()]);
        };
        self.strikes
            .iter()
            .map(|&k| solved.results_for_strike(k))
            .collect()
    }
}

/// A rolled-back Heston PDE.
struct Solved {
    solver: FdmHestonSolver,
    spot: Real,
    v0: Real,
    strike: Real,
}

impl Solved {
    /// Results at spot `spot · d` scaled to strike `strike / d`.
    fn results_for_strike(&self, strike: Real) -> Result<OptionResults> {
        let d = self.strike / strike;
        let (s, v0) = (self.spot * d, self.v0);
        Ok(OptionResults {
            delta: Some(self.solver.delta_at(s, v0)?),
            gamma: Some(self.solver.gamma_at(s, v0)? * d),
            theta: self.solver.theta_at(s, v0)?.map(|theta| theta / d),
            ..OptionResults::from_value(self.solver.value_at(s, v0)? / d)
        })
    }
}

/// Black-Scholes process placing the equity grid: C++'s
/// `FdmBlackScholesMesher::processHelper(s0, dividendYield, riskFreeRate,
/// vol)`, which passes the curves in swapped order (see
/// [`FdHestonVanillaEngine`]'s mesher).
pub(crate) fn swapped_process_helper(
    process: &HestonProcess,
    vola_estimate: Real,
) -> Result<GeneralizedBlackScholesProcess> {
    let (helper_r_ts, helper_q_ts) = (process.dividend_yield(), process.risk_free_rate());
    GeneralizedBlackScholesProcess::with_constant_vol(
        Arc::clone(process.s0()),
        Arc::clone(helper_q_ts),
        Arc::clone(helper_r_ts),
        Arc::new(BlackConstantVol::new(
            helper_r_ts.reference_date(),
            Calendar::new(NullCalendar::new()),
            vola_estimate,
            helper_r_ts.day_counter().clone(),
        )),
    )
}

impl PricingEngine<VanillaOption> for FdHestonVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        // expiring today: the exercise value (C++ counts the option as
        // expired; the grid is degenerate there)
        let process = self.process()?;
        if option.exercise().last_date()? == process.risk_free_rate().reference_date() {
            return Ok(OptionResults::from_value(
                option.payoff().value(process.s0().value()?),
            ));
        }
        match self.solve(option)? {
            Some(solved) => solved.results_for_strike(solved.strike),
            None => Ok(expired_results()),
        }
    }
}
