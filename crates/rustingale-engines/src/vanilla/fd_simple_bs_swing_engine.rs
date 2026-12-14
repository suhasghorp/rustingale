//! Finite-difference Black-Scholes engine for swing options
//! (`ql/pricingengines/vanilla/fdsimplebsswingengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaSwingOption};
use rustingale_methods::finitedifferences::{
    Fdm2DimSolver, FdmBoundaryConditionSet, FdmLogInnerValue, FdmMesher, FdmMesherComposite,
    FdmSchemeDesc, FdmSimpleSwingCondition, FdmSolverDesc, FdmStepConditionComposite,
    FdmZeroInnerValue, Uniform1dMesher,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmBlackScholesOp, fdm_black_scholes_mesher,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::expired_results;

/// Prices swing options on a Black-Scholes process by finite differences in
/// the spot and the number of exercises used
/// (`QuantLib::FdSimpleBSSwingEngine`).
///
/// Value, delta, gamma (both by bumping the spot 1%) and theta are given.
///
/// Deviations: the times of day of the exercise are used, where C++ ignores
/// them. An option whose last date is past is worth nothing, and one with
/// only today left its payoff.
#[derive(Clone, Debug)]
pub struct FdSimpleBsSwingEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    t_grid: Size,
    x_grid: Size,
    scheme: FdmSchemeDesc,
}

impl FdSimpleBsSwingEngine {
    /// Engine for `process` with C++'s defaults: 50 time steps, 100 spot
    /// points and the Douglas scheme.
    #[must_use]
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            t_grid: 50,
            x_grid: 100,
            scheme: FdmSchemeDesc::douglas(),
        }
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

    /// Time-stepping scheme.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

impl PricingEngine<VanillaSwingOption> for FdSimpleBsSwingEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaSwingOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let curve = process.risk_free_rate();
        let reference_date = curve.reference_date();
        let exercise = option.exercise();
        if exercise.exercise().last_date()? < reference_date {
            return Ok(expired_results());
        }
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        let times = exercise.exercise_times(curve.day_counter(), reference_date)?;
        let maturity = times.last().copied().unwrap_or_default();
        if maturity <= 0.0 {
            return Ok(OptionResults::from_value(option.final_value(spot)));
        }

        let payoff = *option.payoff();
        let strike = payoff.strike();
        let equity_mesher = fdm_black_scholes_mesher(
            self.x_grid,
            process,
            maturity,
            strike,
            &FdmBlackScholesMesherParams::default(),
            &[],
        )?;
        let rights = option.max_exercise_rights();
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            Arc::new(equity_mesher),
            Arc::new(Uniform1dMesher::new(0.0, rights as Real, rights + 1)?),
        )?);
        let cash_flow =
            FdmLogInnerValue::new(Arc::new(move |s| payoff.value(s)), Arc::clone(&mesher), 0);
        let condition = FdmSimpleSwingCondition::new(
            times.clone(),
            Arc::clone(&mesher),
            Arc::new(cash_flow),
            1,
            option.min_exercise_rights(),
        )?;
        let op = FdmBlackScholesOp::new(&mesher, process, strike, 0)?;
        let desc = FdmSolverDesc {
            mesher,
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(FdmStepConditionComposite::new(
                &[times],
                vec![Arc::new(condition)],
            )),
            calculator: Arc::new(FdmZeroInnerValue),
            maturity,
            time_steps: self.t_grid,
            damping_steps: 0,
        };
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;

        // with no exercise used yet
        let value_at = |s: Real| solver.interpolate_at(s.ln(), 0.0);
        let value = value_at(spot)?;
        let eps = 0.01 * spot;
        let (up, down) = (value_at(spot + eps)?, value_at(spot - eps)?);
        Ok(OptionResults {
            delta: Some((up - down) / (2.0 * eps)),
            gamma: Some((up + down - 2.0 * value) / (eps * eps)),
            theta: solver.theta_at(spot.ln(), 0.0)?,
            ..OptionResults::from_value(value)
        })
    }
}
