//! Finite-difference Black-Scholes engine for vanilla options
//! (`ql/pricingengines/vanilla/fdblackscholesvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Dividend, FixedDividend};
use rustingale_core::{Payoff, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    EscrowedDividendAdjustment, FdmBlackScholesMesherParams, FdmBlackScholesSolver,
    FdmBlackScholesVolatility, FdmEscrowedLogInnerValue, FdmQuantoHelper, fdm_black_scholes_mesher,
    vanilla_step_conditions,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;

/// Prices vanilla options by solving the Black-Scholes PDE in `ln S` on a finite-
/// difference grid (`QuantLib::FdBlackScholesVanillaEngine`).
///
/// Handles European, American and Bermudan exercise and discrete cash dividends
/// in the spot or escrowed model ([`CashDividendModel`]), and a quanto
/// adjustment ([`FdmQuantoHelper`]). The grid
/// concentrates points at the strike; value, delta, gamma and theta are read off
/// the solution at today's spot.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, no damping steps, the
/// Douglas scheme and the Black volatility at the strike. Set them with the
/// `with_*` methods.
///
#[derive(Clone)]
pub struct FdBlackScholesVanillaEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
    t_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
    volatility: FdmBlackScholesVolatility,
    cash_dividend_model: CashDividendModel,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
}

/// How [`FdBlackScholesVanillaEngine`] models discrete cash dividends (C++
/// `FdBlackScholesVanillaEngine::CashDividendModel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CashDividendModel {
    /// The spot drops by the dividend on its payment date.
    #[default]
    Spot,
    /// The process diffuses the spot net of the present value of the dividends
    /// still to be paid; that value is added back for early exercise.
    Escrowed,
}

impl std::fmt::Debug for FdBlackScholesVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdBlackScholesVanillaEngine")
            .field("process", &self.process)
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .field("volatility", &self.volatility)
            .field("cash_dividend_model", &self.cash_dividend_model)
            .field("quanto", &self.quanto_helper.is_some())
            .finish()
    }
}

impl FdBlackScholesVanillaEngine {
    /// Engine with C++'s default grid and scheme.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            dividends: Vec::new(),
            t_grid: 100,
            x_grid: 100,
            damping_steps: 0,
            scheme: FdmSchemeDesc::douglas(),
            volatility: FdmBlackScholesVolatility::Black,
            cash_dividend_model: CashDividendModel::Spot,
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

    /// Takes the volatility from `volatility` (C++ `localVol` and
    /// `illegalLocalVolOverwrite`).
    #[must_use]
    pub const fn with_volatility(mut self, volatility: FdmBlackScholesVolatility) -> Self {
        self.volatility = volatility;
        self
    }

    /// Pays the discrete cash `dividends`, modelled as set by
    /// [`Self::with_cash_dividend_model`].
    #[must_use]
    pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
        self.dividends = dividends;
        self
    }

    /// Models the cash dividends with `model` (default [`CashDividendModel::Spot`]).
    #[must_use]
    pub const fn with_cash_dividend_model(mut self, model: CashDividendModel) -> Self {
        self.cash_dividend_model = model;
        self
    }
    /// Prices a quanto option: the drift is lowered by `quanto_helper`'s
    /// adjustment (C++'s constructors taking a quanto helper).
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Arc<FdmQuantoHelper>) -> Self {
        self.quanto_helper = Some(quanto_helper);
        self
    }
}

impl PricingEngine<VanillaOption> for FdBlackScholesVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let exercise = option.exercise();
        let exercise_date = exercise.last_date()?;
        if exercise_date < reference_date {
            return Ok(expired_results());
        }
        let maturity = process.time(exercise_date)?;
        let payoff = *option.payoff();
        let strike = payoff.strike();
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| payoff.value(s));

        // 0. Cash dividend model
        let (dividends, escrowed, spot_adjustment) = match self.cash_dividend_model {
            CashDividendModel::Spot => (self.dividends.clone(), None, 0.0),
            CashDividendModel::Escrowed => {
                // the dividend dates stay stopping times for early exercise
                let stops = if exercise.exercise_type() == ExerciseType::European {
                    Vec::new()
                } else {
                    self.dividends
                        .iter()
                        .map(|d| Arc::new(FixedDividend::new(0.0, d.date())) as Arc<dyn Dividend>)
                        .collect()
                };
                let adjustment = Arc::new(EscrowedDividendAdjustment::new(
                    &self.dividends,
                    Arc::clone(risk_free),
                    Arc::clone(process.dividend_yield()),
                    |d| process.time(d),
                    maturity,
                )?);
                let spot_adjustment =
                    adjustment.dividend_adjustment(process.time(reference_date)?)?;
                ql_require!(
                    process.x0() + spot_adjustment > 0.0,
                    "spot minus dividends becomes negative"
                );
                (stops, Some(adjustment), spot_adjustment)
            }
        };

        // 1. Mesher
        let params = FdmBlackScholesMesherParams {
            c_point: Some((strike, 0.1)),
            spot_adjustment,
            quanto_helper: self.quanto_helper.clone(),
            ..FdmBlackScholesMesherParams::default()
        };
        let equity_mesher =
            fdm_black_scholes_mesher(self.x_grid, process, maturity, strike, &params, &dividends)?;
        let mesher: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(Arc::new(equity_mesher))?);

        // 2. Calculator
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmLogInnerValue::new(
            Arc::clone(&payoff_fn),
            Arc::clone(&mesher),
            0,
        ));
        let early_exercise_calculator: Arc<dyn FdmInnerValueCalculator> = match escrowed {
            None => Arc::clone(&calculator),
            Some(adjustment) => Arc::new(FdmEscrowedLogInnerValue::new(
                adjustment,
                payoff_fn,
                Arc::clone(&mesher),
                0,
            )),
        };

        // 3. Step conditions
        let conditions = vanilla_step_conditions(
            &dividends,
            exercise,
            &mesher,
            &early_exercise_calculator,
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
        let solver = FdmBlackScholesSolver::new(
            process,
            strike,
            &desc,
            self.scheme,
            self.volatility,
            self.quanto_helper.clone(),
        )?;

        let spot = process.x0() + spot_adjustment;
        ql_require!(spot > 0.0, "negative or null underlying given");
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot)?),
            gamma: Some(solver.gamma_at(spot)?),
            theta: solver.theta_at(spot)?,
            ..OptionResults::from_value(solver.value_at(spot)?)
        })
    }
}
