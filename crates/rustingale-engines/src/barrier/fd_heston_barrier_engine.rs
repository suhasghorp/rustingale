//! Finite-difference Heston engines for barrier options
//! (`ql/pricingengines/barrier/fdhestonbarrierengine.{hpp,cpp}` and
//! `fdhestonrebateengine.{hpp,cpp}`).

use std::fmt;
use std::sync::{Arc, RwLock};

use rustingale_cashflows::Dividend;
use rustingale_core::{
    CashOrNothingPayoff, OptionType, Payoff, QlError, Real, Result, Size, Time, ql_require,
};
use rustingale_instruments::{BarrierOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    FdmBoundaryCondition, FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary,
    FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher, FdmMesherComposite, FdmSchemeDesc,
    FdmSolverDesc, FdmStepConditionComposite, StepCondition,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::HestonModel;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmDividendHandler, FdmHestonSolver, FdmHestonVarianceMesher,
    FdmHestonVarianceMesherParams, fdm_black_scholes_mesher, vanilla_step_conditions,
};
use rustingale_models::processes::HestonProcess;
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_time::ExerciseType;

use crate::vanilla::{FdHestonVanillaEngine, expired_results, swapped_process_helper};

/// Where the spot grid ends and what it holds there.
#[derive(Debug, Clone, Copy)]
pub(super) struct GridBarriers {
    /// The strike the grid concentrates on.
    pub(super) strike: Real,
    /// The value on the barriers.
    pub(super) rebate: Real,
    /// The lower barrier, if the grid ends at one.
    pub(super) lower: Option<Real>,
    /// The upper barrier, if the grid ends at one.
    pub(super) upper: Option<Real>,
}

impl GridBarriers {
    /// The grid of a single-barrier option.
    fn single(option: &BarrierOption) -> Self {
        let barrier = Some(option.barrier());
        let down = option.barrier_type().is_down();
        Self {
            strike: option.strike(),
            rebate: option.rebate(),
            lower: if down { barrier } else { None },
            upper: if down { None } else { barrier },
        }
    }
}

/// The model, grid, scheme and dividends shared by the Heston barrier
/// engines.
#[derive(Clone)]
pub(super) struct HestonSettings {
    pub(super) model: Arc<RwLock<HestonModel>>,
    pub(super) dividends: Vec<Arc<dyn Dividend>>,
    pub(super) t_grid: Size,
    pub(super) x_grid: Size,
    pub(super) v_grid: Size,
    pub(super) damping_steps: Size,
    pub(super) scheme: FdmSchemeDesc,
    pub(super) leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
    pub(super) mixing_factor: Real,
}

impl fmt::Debug for HestonSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HestonSettings")
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("v_grid", &self.v_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .field("leverage_fct", &self.leverage_fct.is_some())
            .field("mixing_factor", &self.mixing_factor)
            .finish_non_exhaustive()
    }
}

impl HestonSettings {
    /// C++'s defaults: 100 time steps, 100 spot and 50 variance points, no
    /// damping steps, Hundsdorfer, no leverage function, mixing factor 1.
    pub(super) fn new(model: Arc<RwLock<HestonModel>>) -> Self {
        Self {
            model,
            dividends: Vec::new(),
            t_grid: 100,
            x_grid: 100,
            v_grid: 50,
            damping_steps: 0,
            scheme: FdmSchemeDesc::hundsdorfer(),
            leverage_fct: None,
            mixing_factor: 1.0,
        }
    }

    pub(super) fn process(&self) -> Result<Arc<HestonProcess>> {
        let guard = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        Ok(Arc::clone(guard.process()))
    }

    /// Solves on a (`ln S`, variance) grid whose spot direction ends at the
    /// barriers, which hold the rebate, from `payoff` at maturity. Returns
    /// the value, delta, gamma and theta at today's spot and variance.
    pub(super) fn solve(
        &self,
        process: &HestonProcess,
        barriers: &GridBarriers,
        maturity: Time,
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        conditions: impl FnOnce(
            &Arc<dyn FdmMesher>,
            &Arc<dyn FdmInnerValueCalculator>,
        ) -> Result<FdmStepConditionComposite>,
    ) -> Result<OptionResults> {
        // 1.1 The variance mesher
        let v_mesher = FdmHestonVarianceMesher::with_leverage_function(
            self.v_grid,
            process,
            self.leverage_fct.as_ref(),
            maturity,
            &FdmHestonVarianceMesherParams {
                t_avg_steps: (self.t_grid / 50).max(5),
                epsilon: 0.0001,
                mixing_factor: self.mixing_factor,
            },
        )?;
        // 1.2 The equity mesher, on C++'s helper process with the curves
        // swapped (see `FdHestonVanillaEngine`)
        let helper = swapped_process_helper(process, v_mesher.vola_estimate())?;
        let params = FdmBlackScholesMesherParams {
            x_min_constraint: barriers.lower.map(Real::ln),
            x_max_constraint: barriers.upper.map(Real::ln),
            ..FdmBlackScholesMesherParams::default()
        };
        let equity_mesher = fdm_black_scholes_mesher(
            self.x_grid,
            &helper,
            maturity,
            barriers.strike,
            &params,
            &self.dividends,
        )?;
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            Arc::new(equity_mesher),
            Arc::new(v_mesher),
        )?);

        // 2. Calculator
        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0));

        // 3. Step conditions
        let conditions = conditions(&mesher, &calculator)?;

        // 4. Boundary conditions: the rebate on the barriers
        let mut boundaries: Vec<Arc<dyn FdmBoundaryCondition>> = Vec::with_capacity(2);
        for (barrier, side) in [
            (barriers.lower, FdmBoundarySide::Lower),
            (barriers.upper, FdmBoundarySide::Upper),
        ] {
            if barrier.is_some() {
                boundaries.push(Arc::new(FdmDirichletBoundary::new(
                    mesher.as_ref(),
                    barriers.rebate,
                    0,
                    side,
                )?));
            }
        }

        // 5. Solver
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::new(boundaries),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let solver = FdmHestonSolver::new(
            process,
            &desc,
            self.scheme,
            self.leverage_fct.clone(),
            self.mixing_factor,
            None,
        )?;
        let (spot, v0) = (process.s0().value()?, process.v0());
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot, v0)?),
            gamma: Some(solver.gamma_at(spot, v0)?),
            theta: solver.theta_at(spot, v0)?,
            ..OptionResults::from_value(solver.value_at(spot, v0)?)
        })
    }
}

/// Builder methods shared by the Heston barrier engines.
macro_rules! heston_builder {
    ($engine:ident) => {
        impl $engine {
            /// Engine with C++'s default grid and scheme.
            pub fn new(model: Arc<RwLock<HestonModel>>) -> Self {
                Self {
                    settings: HestonSettings::new(model),
                }
            }

            /// Uses `t_grid` time steps.
            #[must_use]
            pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
                self.settings.t_grid = t_grid;
                self
            }

            /// Uses `x_grid` points in `ln S`.
            #[must_use]
            pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
                self.settings.x_grid = x_grid;
                self
            }

            /// Uses `v_grid` points in the variance.
            #[must_use]
            pub const fn with_v_grid(mut self, v_grid: Size) -> Self {
                self.settings.v_grid = v_grid;
                self
            }

            /// Takes `damping_steps` implicit Euler steps before the scheme's.
            #[must_use]
            pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
                self.settings.damping_steps = damping_steps;
                self
            }

            /// Uses `scheme` for time stepping.
            #[must_use]
            pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
                self.settings.scheme = scheme;
                self
            }

            /// Prices under the Heston stochastic local volatility model
            /// with `leverage_fct` (C++ `leverageFct`).
            #[must_use]
            pub fn with_leverage_function(
                mut self,
                leverage_fct: Arc<dyn LocalVolTermStructure>,
            ) -> Self {
                self.settings.leverage_fct = Some(leverage_fct);
                self
            }

            /// Scales the variance's volatility by `mixing_factor` (C++
            /// `mixingFactor`, default 1).
            #[must_use]
            pub const fn with_mixing_factor(mut self, mixing_factor: Real) -> Self {
                self.settings.mixing_factor = mixing_factor;
                self
            }
        }
    };
}

/// Prices European barrier options by solving the Heston PDE in `ln S` and
/// the variance on a grid whose spot direction ends at the barrier, where
/// the value is the rebate (`QuantLib::FdHestonBarrierEngine`).
///
/// A knock-out is solved directly. A knock-in is the vanilla option
/// ([`FdHestonVanillaEngine`] on the same grid and damping steps) plus the
/// rebate option ([`FdHestonRebateEngine`] on a quarter of the spot and
/// variance points, at least 20 and 10, with one damping step if the engine
/// has two or more) minus the knock-out; Greeks likewise. As in C++, those
/// two engines use neither the leverage function nor the mixing factor, and
/// the spot is not checked against the barrier.
///
/// Discrete cash dividends drop the spot on their payment dates; those past
/// maturity are ignored.
///
/// The defaults are C++'s: 100 time steps, 100 spot and 50 variance points,
/// no damping steps, the Hundsdorfer scheme.
#[derive(Debug, Clone)]
pub struct FdHestonBarrierEngine {
    settings: HestonSettings,
}

/// `with_dividends` for the single-barrier engines.
macro_rules! dividends_builder {
    ($engine:ident) => {
        impl $engine {
            /// Pays the discrete cash `dividends`: the spot drops by each on
            /// its payment date.
            #[must_use]
            pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
                self.settings.dividends = dividends;
                self
            }
        }
    };
}

pub(super) use heston_builder;

heston_builder!(FdHestonBarrierEngine);
dividends_builder!(FdHestonBarrierEngine);

impl PricingEngine<BarrierOption> for FdHestonBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let settings = &self.settings;
        let process = settings.process()?;
        let risk_free = process.risk_free_rate();
        let last_date = option.exercise().last_date()?;
        if last_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let maturity = process.time(last_date)?;
        let payoff = *option.payoff();
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| payoff.value(s));
        let knock_out = settings.solve(
            &process,
            &GridBarriers::single(option),
            maturity,
            payoff_fn,
            |mesher, _| {
                // the dividends only; those past maturity stop at maturity,
                // where the handler, keyed on their own times, skips them
                let mut stopping_times = Vec::new();
                let mut conditions: Vec<Arc<dyn StepCondition>> = Vec::new();
                if !settings.dividends.is_empty() {
                    let handler = FdmDividendHandler::new(
                        &settings.dividends,
                        Arc::clone(mesher),
                        risk_free.reference_date(),
                        risk_free.day_counter(),
                        0,
                    )?;
                    stopping_times.push(
                        handler
                            .dividend_times()
                            .iter()
                            .map(|&t| t.min(maturity))
                            .collect(),
                    );
                    conditions.push(Arc::new(handler));
                }
                ql_require!(
                    option.exercise().exercise_type() == ExerciseType::European,
                    "only european style option are supported"
                );
                Ok(FdmStepConditionComposite::new(&stopping_times, conditions))
            },
        )?;
        if !option.barrier_type().is_knock_in() {
            return Ok(knock_out);
        }

        // 6. A knock-in is the vanilla option plus the rebate option minus
        // the knock-out
        let vanilla = FdHestonVanillaEngine::new(Arc::clone(&settings.model))
            .with_dividends(settings.dividends.clone())
            .with_t_grid(settings.t_grid)
            .with_x_grid(settings.x_grid)
            .with_v_grid(settings.v_grid)
            .with_damping_steps(settings.damping_steps)
            .with_scheme(settings.scheme)
            .calculate(&VanillaOption::new(payoff, option.exercise().clone()))?;
        let rebate_damping_steps = if settings.damping_steps > 0 {
            1.min(settings.damping_steps / 2)
        } else {
            0
        };
        let rebate = FdHestonRebateEngine {
            settings: HestonSettings {
                x_grid: (settings.x_grid / 4).max(20),
                v_grid: (settings.v_grid / 4).max(10),
                damping_steps: rebate_damping_steps,
                leverage_fct: None,
                mixing_factor: 1.0,
                ..settings.clone()
            },
        }
        .calculate(option)?;
        let combine = |v: Option<Real>, r: Option<Real>, k: Option<Real>| -> Option<Real> {
            Some(v? + r? - k?)
        };
        Ok(OptionResults {
            delta: combine(vanilla.delta, rebate.delta, knock_out.delta),
            gamma: combine(vanilla.gamma, rebate.gamma, knock_out.gamma),
            theta: combine(vanilla.theta, rebate.theta, knock_out.theta),
            ..OptionResults::from_value(vanilla.value + rebate.value - knock_out.value)
        })
    }
}

/// Prices a barrier option's rebate under Heston: paid at the hit if the
/// barrier is touched, at maturity otherwise
/// (`QuantLib::FdHestonRebateEngine`).
///
/// As [`FdBlackScholesRebateEngine`](crate::FdBlackScholesRebateEngine), on
/// the Heston grid of [`FdHestonBarrierEngine`]; discrete cash dividends
/// between today and maturity drop the spot on their payment dates.
#[derive(Debug, Clone)]
pub struct FdHestonRebateEngine {
    settings: HestonSettings,
}

heston_builder!(FdHestonRebateEngine);
dividends_builder!(FdHestonRebateEngine);

impl PricingEngine<BarrierOption> for FdHestonRebateEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let settings = &self.settings;
        let process = settings.process()?;
        let risk_free = process.risk_free_rate();
        let last_date = option.exercise().last_date()?;
        if last_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let maturity = process.time(last_date)?;
        let rebate = CashOrNothingPayoff::new(OptionType::Call, 0.0, option.rebate());
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| rebate.value(s));
        settings.solve(
            &process,
            &GridBarriers::single(option),
            maturity,
            payoff_fn,
            |mesher, calculator| {
                ql_require!(
                    option.exercise().exercise_type() == ExerciseType::European,
                    "only european style option are supported"
                );
                vanilla_step_conditions(
                    &settings.dividends,
                    option.exercise(),
                    mesher,
                    calculator,
                    risk_free.reference_date(),
                    risk_free.day_counter(),
                )
            },
        )
    }
}
