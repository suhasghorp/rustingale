//! Finite-difference Black-Scholes engine for shout options
//! (`ql/pricingengines/vanilla/fdblackscholesshoutengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Dividend, FixedDividend};
use rustingale_core::{QlError, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmMesher, FdmMesherComposite, FdmSchemeDesc,
    FdmSolverDesc,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    EscrowedDividendAdjustment, FdmBlackScholesMesherParams, FdmBlackScholesSolver,
    FdmBlackScholesVolatility, FdmShoutLogInnerValue, fdm_black_scholes_mesher,
    vanilla_step_conditions,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::analytic_european_engine::expired_results;

/// Prices shout options, priced as American-exercise vanilla options, by
/// finite differences (`QuantLib::FdBlackScholesShoutEngine`).
///
/// Shouting at time `t` locks in the intrinsic value, paid at maturity, and
/// leaves an at-the-money option on the rest of the life; the exercise of the
/// option is the shout. Cash dividends follow the escrowed model. Value, delta,
/// gamma and theta are provided.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, no damping steps and
/// the Douglas scheme.
#[derive(Clone)]
pub struct FdBlackScholesShoutEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
    t_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdBlackScholesShoutEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdBlackScholesShoutEngine")
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdBlackScholesShoutEngine {
    /// Engine for `process` with C++'s default grid and scheme.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            dividends: Vec::new(),
            t_grid: 100,
            x_grid: 100,
            damping_steps: 0,
            scheme: FdmSchemeDesc::douglas(),
        }
    }

    /// Discrete cash dividends (escrowed model).
    #[must_use]
    pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
        self.dividends = dividends;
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
}

impl PricingEngine<VanillaOption> for FdBlackScholesShoutEngine {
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

        let adjustment = Arc::new(EscrowedDividendAdjustment::new(
            &self.dividends,
            Arc::clone(risk_free),
            Arc::clone(process.dividend_yield()),
            |d| process.time(d),
            maturity,
        )?);
        let spot_adjustment = adjustment.dividend_adjustment(process.time(reference_date)?)?;
        ql_require!(
            process.x0() + spot_adjustment > 0.0,
            "spot minus dividends becomes negative"
        );

        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument(
                "non plain vanilla payoff given".into(),
            ));
        };
        let strike = payoff.strike();

        let params = FdmBlackScholesMesherParams {
            c_point: Some((strike, 0.1)),
            spot_adjustment,
            ..FdmBlackScholesMesherParams::default()
        };
        let equity_mesher =
            fdm_black_scholes_mesher(self.x_grid, process, maturity, strike, &params, &[])?;
        let mesher: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(Arc::new(equity_mesher))?);

        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmShoutLogInnerValue::new(
            Arc::clone(process.black_volatility()),
            adjustment,
            maturity,
            payoff,
            Arc::clone(&mesher),
            0,
        ));

        // the dividend dates stay stopping times for the shout
        let stops: Vec<Arc<dyn Dividend>> = self
            .dividends
            .iter()
            .map(|d| Arc::new(FixedDividend::new(0.0, d.date())) as Arc<dyn Dividend>)
            .collect();
        let conditions = vanilla_step_conditions(
            &stops,
            exercise,
            &mesher,
            &calculator,
            reference_date,
            risk_free.day_counter(),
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
        let solver = FdmBlackScholesSolver::new(
            process,
            strike,
            &desc,
            self.scheme,
            FdmBlackScholesVolatility::Black,
            None,
        )?;

        let spot = process.x0() + spot_adjustment;
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot)?),
            gamma: Some(solver.gamma_at(spot)?),
            theta: solver.theta_at(spot)?,
            ..OptionResults::from_value(solver.value_at(spot)?)
        })
    }
}
