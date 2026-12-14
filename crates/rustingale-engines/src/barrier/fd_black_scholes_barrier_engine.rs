//! Finite-difference Black-Scholes engines for barrier options
//! (`ql/pricingengines/barrier/fdblackscholesbarrierengine.{hpp,cpp}` and
//! `fdblackscholesrebateengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{
    CashOrNothingPayoff, OptionType, Payoff, Real, Result, Size, Time, ql_require,
};
use rustingale_instruments::{BarrierOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    FdmBoundaryCondition, FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary,
    FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher, FdmMesherComposite, FdmSchemeDesc,
    FdmSolverDesc, FdmStepConditionComposite, StepCondition,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmBlackScholesSolver, FdmBlackScholesVolatility,
    FdmDividendHandler, fdm_black_scholes_mesher, vanilla_step_conditions,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::vanilla::{FdBlackScholesVanillaEngine, expired_results};

/// The grid, scheme and dividends shared by the barrier and rebate engines.
#[derive(Clone)]
struct FdSettings {
    process: Arc<GeneralizedBlackScholesProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
    t_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
    volatility: FdmBlackScholesVolatility,
}

impl std::fmt::Debug for FdSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdSettings")
            .field("process", &self.process)
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .field("volatility", &self.volatility)
            .finish()
    }
}

impl FdSettings {
    /// C++'s defaults: 100 time steps, 100 spot points, no damping steps,
    /// Douglas, the Black volatility.
    fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            dividends: Vec::new(),
            t_grid: 100,
            x_grid: 100,
            damping_steps: 0,
            scheme: FdmSchemeDesc::douglas(),
            volatility: FdmBlackScholesVolatility::Black,
        }
    }

    /// Solves on a `ln S` grid bounded by the barrier, which holds the
    /// rebate, from `payoff` at maturity; the conditions are built on the
    /// mesh. Returns the value, delta, gamma and theta at today's spot.
    fn solve(
        &self,
        option: &BarrierOption,
        maturity: Time,
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        conditions: impl FnOnce(
            &Arc<dyn FdmMesher>,
            &Arc<dyn FdmInnerValueCalculator>,
        ) -> Result<FdmStepConditionComposite>,
    ) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let strike = option.strike();
        let log_barrier = option.barrier().ln();
        let down = option.barrier_type().is_down();

        // 1. Mesher
        let params = FdmBlackScholesMesherParams {
            x_min_constraint: down.then_some(log_barrier),
            x_max_constraint: (!down).then_some(log_barrier),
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
        let mesher: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(Arc::new(equity_mesher))?);

        // 2. Calculator
        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0));

        // 3. Step conditions
        let conditions = conditions(&mesher, &calculator)?;

        // 4. Boundary conditions: the rebate on the barrier
        let side = if down {
            FdmBoundarySide::Lower
        } else {
            FdmBoundarySide::Upper
        };
        let boundary: Arc<dyn FdmBoundaryCondition> = Arc::new(FdmDirichletBoundary::new(
            mesher.as_ref(),
            option.rebate(),
            0,
            side,
        )?);

        // 5. Solver
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::new(vec![boundary]),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let solver =
            FdmBlackScholesSolver::new(process, strike, &desc, self.scheme, self.volatility, None)?;
        let spot = process.x0();
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot)?),
            gamma: Some(solver.gamma_at(spot)?),
            theta: solver.theta_at(spot)?,
            ..OptionResults::from_value(solver.value_at(spot)?)
        })
    }
}

/// Builder methods shared by the two engines.
macro_rules! fd_builder {
    ($engine:ident) => {
        impl $engine {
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

            /// Takes the volatility from `volatility` (C++ `localVol` and
            /// `illegalLocalVolOverwrite`).
            #[must_use]
            pub const fn with_volatility(mut self, volatility: FdmBlackScholesVolatility) -> Self {
                self.settings.volatility = volatility;
                self
            }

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

/// Checks the option and returns its maturity, or `None` when it has
/// expired.
fn maturity(
    process: &GeneralizedBlackScholesProcess,
    option: &BarrierOption,
) -> Result<Option<Time>> {
    let last_date = option.exercise().last_date()?;
    if last_date < process.risk_free_rate().reference_date() {
        return Ok(None);
    }
    ql_require!(
        option.exercise().exercise_type() == ExerciseType::European,
        "only european style option are supported"
    );
    Ok(Some(process.time(last_date)?))
}

/// Prices European barrier options by solving the Black-Scholes PDE in
/// `ln S` on a grid that ends at the barrier, where the value is the rebate
/// (`QuantLib::FdBlackScholesBarrierEngine`).
///
/// A knock-out is solved directly. A knock-in is the vanilla option
/// ([`FdBlackScholesVanillaEngine`], no damping steps) plus the rebate
/// option ([`FdBlackScholesRebateEngine`] on a fifth of the spot points, at
/// least 50) minus the knock-out; Greeks likewise.
///
/// Discrete cash dividends drop the spot on their payment dates; those past
/// maturity are ignored. Value, delta, gamma and theta come from the grid.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, no damping
/// steps, the Douglas scheme and the Black volatility at the strike.
#[derive(Debug, Clone)]
pub struct FdBlackScholesBarrierEngine {
    settings: FdSettings,
}

impl FdBlackScholesBarrierEngine {
    /// Engine with C++'s default grid and scheme.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            settings: FdSettings::new(process),
        }
    }
}

fd_builder!(FdBlackScholesBarrierEngine);

impl PricingEngine<BarrierOption> for FdBlackScholesBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let settings = &self.settings;
        let process = settings.process.as_ref();
        let Some(maturity) = maturity(process, option)? else {
            return Ok(expired_results());
        };
        ql_require!(option.strike() > 0.0, "strike must be positive");
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");

        let payoff = *option.payoff();
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| payoff.value(s));
        let risk_free = process.risk_free_rate();
        let knock_out = settings.solve(option, maturity, payoff_fn, |mesher, _| {
            // the dividends only; those past maturity stop at maturity,
            // where the handler, keyed on their own times, skips them
            if settings.dividends.is_empty() {
                return Ok(FdmStepConditionComposite::new(&[], Vec::new()));
            }
            let handler = FdmDividendHandler::new(
                &settings.dividends,
                Arc::clone(mesher),
                risk_free.reference_date(),
                risk_free.day_counter(),
                0,
            )?;
            let times: Vec<Time> = handler
                .dividend_times()
                .iter()
                .map(|&t| t.min(maturity))
                .collect();
            let handler: Arc<dyn StepCondition> = Arc::new(handler);
            Ok(FdmStepConditionComposite::new(&[times], vec![handler]))
        })?;
        if !option.barrier_type().is_knock_in() {
            return Ok(knock_out);
        }

        // 6. A knock-in is the vanilla option plus the rebate option minus
        // the knock-out
        let vanilla = FdBlackScholesVanillaEngine::new(Arc::clone(&settings.process))
            .with_dividends(settings.dividends.clone())
            .with_t_grid(settings.t_grid)
            .with_x_grid(settings.x_grid)
            .with_damping_steps(0)
            .with_scheme(settings.scheme)
            .with_volatility(settings.volatility)
            .calculate(&VanillaOption::new(payoff, option.exercise().clone()))?;
        let rebate_damping_steps = if settings.damping_steps > 0 {
            1.min(settings.damping_steps / 2)
        } else {
            0
        };
        let rebate = FdBlackScholesRebateEngine {
            settings: FdSettings {
                x_grid: settings.x_grid.div_euclid(5).max(50),
                damping_steps: rebate_damping_steps,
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

/// Prices a barrier option's rebate: paid at the hit if the barrier is
/// touched, at maturity otherwise (`QuantLib::FdBlackScholesRebateEngine`).
///
/// The PDE is solved on a grid ending at the barrier, holding the rebate
/// there, from the rebate at maturity. Only the barrier, its type and the
/// rebate of the option are used, and its strike to concentrate the grid.
/// [`FdBlackScholesBarrierEngine`] uses it for knock-ins. Discrete cash
/// dividends between today and maturity drop the spot on their payment dates.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, no damping
/// steps, the Douglas scheme and the Black volatility at the strike.
#[derive(Debug, Clone)]
pub struct FdBlackScholesRebateEngine {
    settings: FdSettings,
}

impl FdBlackScholesRebateEngine {
    /// Engine with C++'s default grid and scheme.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            settings: FdSettings::new(process),
        }
    }
}

fd_builder!(FdBlackScholesRebateEngine);

impl PricingEngine<BarrierOption> for FdBlackScholesRebateEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let settings = &self.settings;
        let process = settings.process.as_ref();
        let Some(maturity) = maturity(process, option)? else {
            return Ok(expired_results());
        };
        let rebate = CashOrNothingPayoff::new(OptionType::Call, 0.0, option.rebate());
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| rebate.value(s));
        let risk_free = process.risk_free_rate();
        settings.solve(option, maturity, payoff_fn, |mesher, calculator| {
            vanilla_step_conditions(
                &settings.dividends,
                option.exercise(),
                mesher,
                calculator,
                risk_free.reference_date(),
                risk_free.day_counter(),
            )
        })
    }
}
