//! Finite-difference engine for discrete arithmetic average-price Asian
//! options (`ql/pricingengines/asian/fdblackscholesasianengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_methods::finitedifferences::{
    Fdm2DimSolver, FdmArithmeticAverageCondition, FdmBoundaryConditionSet, FdmInnerValueCalculator,
    FdmLogInnerValue, FdmMesher, FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc,
    FdmStepConditionComposite, StepCondition,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmBlackScholesOp, fdm_black_scholes_mesher,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::mc_discrete::checked_option;
use crate::vanilla::expired_results;

/// Prices discrete arithmetic average-price Asian options by finite
/// differences in the spot and the running average
/// (`QuantLib::FdBlackScholesAsianEngine`).
///
/// The grid is `ln S` by `ln A`. At each fixing the
/// [`FdmArithmeticAverageCondition`] moves the average; the payoff is on the
/// average. Value, delta and gamma (by bumping the spot 1%) are provided.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, 50 average
/// points and the Douglas scheme.
#[derive(Clone, Debug)]
pub struct FdBlackScholesAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    t_grid: Size,
    x_grid: Size,
    a_grid: Size,
    scheme: FdmSchemeDesc,
}

impl FdBlackScholesAsianEngine {
    /// Engine for `process` with C++'s default grid and scheme.
    #[must_use]
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            t_grid: 100,
            x_grid: 100,
            a_grid: 50,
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

    /// Number of average points.
    #[must_use]
    pub const fn with_a_grid(mut self, a_grid: Size) -> Self {
        self.a_grid = a_grid;
        self
    }

    /// Time-stepping scheme.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

impl PricingEngine<DiscreteAveragingAsianOption> for FdBlackScholesAsianEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let Some((averaging, payoff, ex_date)) = checked_option(
            process.risk_free_rate().reference_date(),
            option,
            AverageType::Arithmetic,
        )?
        else {
            return Ok(expired_results());
        };
        let (running_sum, past_fixings) = (averaging.running_accumulator, averaging.past_fixings);
        // C++ refuses a running sum without past fixings; the option
        // ignores it, so there is none here
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        let average = if running_sum == 0.0 {
            spot
        } else {
            running_sum / past_fixings as Real
        };
        let mut average_times = Vec::with_capacity(averaging.fixing_dates.len());
        for &date in &averaging.fixing_dates {
            let t = process.time(date)?;
            ql_require!(t >= 0.0, "Fixing dates must not contain past date");
            average_times.push(t);
        }
        let maturity = process.time(ex_date)?;
        if maturity == 0.0 {
            // no time to roll back over: the fixings left are today's
            let fixings_today = average_times.iter().filter(|&&t| t == 0.0).count();
            return Ok(expiring_today(
                &payoff,
                running_sum,
                past_fixings,
                fixings_today,
                spot,
            ));
        }

        // 1. Mesher: the average's range covers today's average and the
        // spot's likely range
        let strike = payoff.strike();
        let equity_mesher = fdm_black_scholes_mesher(
            self.x_grid,
            process,
            maturity,
            strike,
            &FdmBlackScholesMesherParams::default(),
            &[],
        )?;
        let width = process
            .black_volatility()
            .black_vol_time(maturity, strike, false)?
            * maturity.sqrt()
            * InverseCumulativeNormal::standard().value(1.0 - 0.0001);
        let params = FdmBlackScholesMesherParams {
            x_min_constraint: Some((average.ln() - 0.25 * width).min(spot.ln() - 1.5 * width)),
            x_max_constraint: Some((average.ln() + 0.25 * width).max(spot.ln() + 1.5 * width)),
            ..FdmBlackScholesMesherParams::default()
        };
        let average_mesher =
            fdm_black_scholes_mesher(self.a_grid, process, maturity, strike, &params, &[])?;
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            Arc::new(equity_mesher),
            Arc::new(average_mesher),
        )?);

        // 2. Calculator: the payoff on the average
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmLogInnerValue::new(
            Arc::new(move |a| payoff.value(a)),
            Arc::clone(&mesher),
            1,
        ));

        // 3. Step conditions: the fixings
        let condition: Arc<dyn StepCondition> = Arc::new(FdmArithmeticAverageCondition::new(
            average_times.clone(),
            past_fixings,
            &mesher,
            0,
        )?);
        let conditions = FdmStepConditionComposite::new(&[average_times], vec![condition]);

        // 4. Solver (C++ `FdmSimple2dBSSolver`), no boundary conditions
        let desc = FdmSolverDesc {
            mesher: Arc::clone(&mesher),
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: 0,
        };
        let op = FdmBlackScholesOp::new(&mesher, process, strike, 0)?;
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;
        let value_at = |s: Real| solver.interpolate_at(s.ln(), average.ln());

        let value = value_at(spot)?;
        let eps = 0.01 * spot;
        let (up, down) = (value_at(spot + eps)?, value_at(spot - eps)?);
        Ok(OptionResults {
            delta: Some((up - down) / (2.0 * eps)),
            gamma: Some((up + down - 2.0 * value) / (eps * eps)),
            ..OptionResults::from_value(value)
        })
    }
}

/// The payoff on the final average when the option expires today, its
/// remaining `fixings_today` at `spot`; delta and gamma bump the spot 1% as
/// the engine does.
fn expiring_today(
    payoff: &PlainVanillaPayoff,
    running_sum: Real,
    past_fixings: Size,
    fixings_today: Size,
    spot: Real,
) -> OptionResults {
    let today = fixings_today as Real;
    let value_at =
        |s: Real| payoff.value((running_sum + today * s) / (past_fixings as Real + today));
    let value = value_at(spot);
    let eps = 0.01 * spot;
    let (up, down) = (value_at(spot + eps), value_at(spot - eps));
    OptionResults {
        delta: Some((up - down) / (2.0 * eps)),
        gamma: Some((up + down - 2.0 * value) / (eps * eps)),
        ..OptionResults::from_value(value)
    }
}
