//! Finite-difference Heston-Hull-White engine for vanilla options
//! (`ql/pricingengines/vanilla/fdhestonhullwhitevanillaengine.{hpp,cpp}` and
//! `ql/methods/finitedifferences/solvers/fdmhestonhullwhitesolver.{hpp,cpp}`).

use std::fmt;
use std::sync::{Arc, RwLock};

use rustingale_cashflows::Dividend;
use rustingale_core::{
    Payoff, PlainVanillaPayoff, QlError, Real, Result, Size, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    Fdm3DimSolver, FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc, fdm_simple_process_1d_mesher,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::HestonModel;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmHestonHullWhiteOp, FdmHestonVarianceMesher,
    FdmHestonVarianceMesherParams, fdm_black_scholes_mesher, fdm_black_scholes_multi_strike_mesher,
    vanilla_step_conditions,
};
use rustingale_models::processes::{HestonProcess, HullWhiteProcess, OrnsteinUhlenbeckProcess};

use super::analytic_european_engine::expired_results;
use super::analytic_heston_engine::AnalyticHestonEngine;
use super::fd_heston_vanilla_engine::{FdHestonVanillaEngine, swapped_process_helper};

/// Prices vanilla options by solving the Heston-Hull-White PDE on a
/// `(ln S, v, r)` grid (`QuantLib::FdHestonHullWhiteVanillaEngine`).
///
/// The short rate follows `hw_process`'s Hull-White dynamics fitted to the
/// Heston process's risk-free curve, correlated with the equity by
/// `equity_short_rate_correlation`. With the control variate (the default)
/// the price is corrected by the analytic minus the finite-difference pure
/// Heston price of the European option on the same grid. Value, delta, gamma
/// and theta are provided; delta and gamma are central differences with a 1%
/// spot bump, as in C++.
///
/// The defaults are C++'s: 50 time steps, 100 spot, 40 variance and 20 rate
/// points, no damping steps, control variate on, the Hundsdorfer scheme.
///
/// C++'s `enableMultipleStrikesCaching` keeps a mutable result cache. Here
/// [`with_multiple_strikes`](Self::with_multiple_strikes) only selects the
/// multi-strike equity mesher, and
/// [`calculate_strikes`](Self::calculate_strikes) returns, from one solve,
/// the results C++ would put in its cache.
pub struct FdHestonHullWhiteVanillaEngine {
    model: Arc<RwLock<HestonModel>>,
    hw_process: Arc<HullWhiteProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
    equity_short_rate_correlation: Real,
    t_grid: Size,
    x_grid: Size,
    v_grid: Size,
    r_grid: Size,
    damping_steps: Size,
    control_variate: bool,
    scheme: FdmSchemeDesc,
    strikes: Vec<Real>,
}

impl fmt::Debug for FdHestonHullWhiteVanillaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdHestonHullWhiteVanillaEngine")
            .field("dividends", &self.dividends.len())
            .field(
                "equity_short_rate_correlation",
                &self.equity_short_rate_correlation,
            )
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("v_grid", &self.v_grid)
            .field("r_grid", &self.r_grid)
            .field("damping_steps", &self.damping_steps)
            .field("control_variate", &self.control_variate)
            .field("scheme", &self.scheme)
            .field("strikes", &self.strikes)
            .finish_non_exhaustive()
    }
}

impl Clone for FdHestonHullWhiteVanillaEngine {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            hw_process: Arc::clone(&self.hw_process),
            dividends: self.dividends.clone(),
            strikes: self.strikes.clone(),
            ..*self
        }
    }
}

/// A rolled-back Heston-Hull-White PDE.
struct Solved {
    solver: Fdm3DimSolver,
    spot: Real,
    v0: Real,
    strike: Real,
}

impl Solved {
    /// Value at spot `s`, variance `v` and short-rate state 0
    /// (`FdmHestonHullWhiteSolver::valueAt`).
    fn value_at(&self, s: Real, v: Real) -> Result<Real> {
        self.solver.interpolate_at(s.ln(), v, 0.0)
    }

    /// Results at spot `spot · d` scaled to strike `strike / d`, with C++'s
    /// 1% spot bump for delta and gamma.
    fn results_for_strike(&self, strike: Real) -> Result<OptionResults> {
        let d = self.strike / strike;
        let (s, v0) = (self.spot * d, self.v0);
        let eps = s * 0.01;
        let (up, mid, down) = (
            self.value_at(s + eps, v0)?,
            self.value_at(s, v0)?,
            self.value_at(s - eps, v0)?,
        );
        Ok(OptionResults {
            delta: Some((up - down) / (2.0 * eps)),
            gamma: Some((up + down - 2.0 * mid) / (eps * eps) * d),
            theta: self
                .solver
                .theta_at(s.ln(), v0, 0.0)?
                .map(|theta| theta / d),
            ..OptionResults::from_value(mid / d)
        })
    }
}

impl FdHestonHullWhiteVanillaEngine {
    /// Engine for `model` and the short rate `hw_process`, with C++'s
    /// defaults.
    pub fn new(
        model: Arc<RwLock<HestonModel>>,
        hw_process: Arc<HullWhiteProcess>,
        equity_short_rate_correlation: Real,
    ) -> Self {
        Self {
            model,
            hw_process,
            dividends: Vec::new(),
            equity_short_rate_correlation,
            t_grid: 50,
            x_grid: 100,
            v_grid: 40,
            r_grid: 20,
            damping_steps: 0,
            control_variate: true,
            scheme: FdmSchemeDesc::hundsdorfer(),
            strikes: Vec::new(),
        }
    }

    /// Discrete cash dividends (spot model).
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

    /// Number of variance points.
    #[must_use]
    pub const fn with_v_grid(mut self, v_grid: Size) -> Self {
        self.v_grid = v_grid;
        self
    }

    /// Number of short-rate points.
    #[must_use]
    pub const fn with_r_grid(mut self, r_grid: Size) -> Self {
        self.r_grid = r_grid;
        self
    }

    /// Number of implicit damping steps.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Whether to correct with the pure Heston control variate.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: bool) -> Self {
        self.control_variate = control_variate;
        self
    }

    /// Time-stepping scheme.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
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

    /// The `(ln S, v, r)` mesher.
    fn mesher(
        &self,
        process: &HestonProcess,
        maturity: Real,
        strike: Real,
    ) -> Result<Arc<dyn FdmMesher>> {
        let variance_mesher = FdmHestonVarianceMesher::new(
            self.v_grid,
            process,
            maturity,
            &FdmHestonVarianceMesherParams {
                t_avg_steps: (self.t_grid / 50).max(5),
                ..FdmHestonVarianceMesherParams::default()
            },
        )?;
        // the same swapped-curve helper process as FdHestonVanillaEngine
        let helper = swapped_process_helper(process, variance_mesher.vola_estimate())?;
        let equity_mesher = if self.strikes.is_empty() {
            let params = FdmBlackScholesMesherParams {
                eps: 0.0001,
                scale_factor: 1.5,
                c_point: Some((strike, 0.1)),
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
        let ou =
            OrnsteinUhlenbeckProcess::new(self.hw_process.a(), self.hw_process.sigma(), 0.0, 0.0)?;
        let short_rate_mesher =
            fdm_simple_process_1d_mesher(self.r_grid, &ou, maturity, 10, 0.0001, None)?;
        Ok(Arc::new(FdmMesherComposite::from_3d(
            Arc::new(equity_mesher),
            Arc::new(variance_mesher),
            Arc::new(short_rate_mesher),
        )?))
    }

    /// Solves the PDE for `option`; `None` if it has expired.
    fn solve(&self, option: &VanillaOption) -> Result<Option<Solved>> {
        let process = {
            let guard = self
                .model
                .read()
                .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
            Arc::clone(guard.process())
        };
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let exercise = option.exercise();
        let exercise_date = exercise.last_date()?;
        if exercise_date < reference_date {
            return Ok(None);
        }
        let maturity = process.time(exercise_date)?;
        let payoff = *option.payoff();

        let mesher = self.mesher(&process, maturity, payoff.strike())?;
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
        let op = FdmHestonHullWhiteOp::new(
            &mesher,
            &process,
            &self.hw_process,
            self.equity_short_rate_correlation,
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
        let solver = Fdm3DimSolver::new(&desc, self.scheme, Box::new(op))?;
        let solved = Solved {
            solver,
            spot: process.s0().value()?,
            v0: process.v0(),
            strike: payoff.strike(),
        };
        Ok(Some(solved))
    }

    /// The pure Heston engines of the control variate: C++'s analytic engine
    /// at 164 Laguerre points and the FD Heston engine on the same grid (with
    /// the same multiple strikes).
    fn control_variate_engines(&self) -> (AnalyticHestonEngine, FdHestonVanillaEngine) {
        (
            AnalyticHestonEngine::with_laguerre(Arc::clone(&self.model), 164),
            FdHestonVanillaEngine::new(Arc::clone(&self.model))
                .with_t_grid(self.t_grid)
                .with_x_grid(self.x_grid)
                .with_v_grid(self.v_grid)
                .with_damping_steps(self.damping_steps)
                .with_scheme(self.scheme)
                .with_multiple_strikes(self.strikes.clone()),
        )
    }

    /// Results for every strike given to
    /// [`with_multiple_strikes`](Self::with_multiple_strikes), in that order,
    /// from the one solve at `option`'s strike: C++'s multiple-strike cache.
    /// The price for strike `K_i` is the solved one at spot `S · K / K_i`,
    /// rescaled by `K_i / K`; with the control variate each is corrected by
    /// its own analytic minus FD Heston difference.
    ///
    /// # Errors
    /// Returns an error if a solve or an interpolation fails.
    pub fn calculate_strikes(&self, option: &VanillaOption) -> Result<Vec<OptionResults>> {
        let Some(solved) = self.solve(option)? else {
            return Ok(vec![expired_results(); self.strikes.len()]);
        };
        let mut results = self
            .strikes
            .iter()
            .map(|&k| solved.results_for_strike(k))
            .collect::<Result<Vec<_>>>()?;
        if self.control_variate {
            let (analytic, fd) = self.control_variate_engines();
            let expiry = option.exercise().last_date()?;
            let option_type = option.payoff().option_type();
            let base = VanillaOption::european(
                PlainVanillaPayoff::new(option_type, solved.strike),
                expiry,
            );
            for ((result, fd_k), &k) in results
                .iter_mut()
                .zip(fd.calculate_strikes(&base)?)
                .zip(&self.strikes)
            {
                let european =
                    VanillaOption::european(PlainVanillaPayoff::new(option_type, k), expiry);
                result.value += analytic.calculate(&european)?.value - fd_k.value;
            }
        }
        Ok(results)
    }
}

impl PricingEngine<VanillaOption> for FdHestonHullWhiteVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let Some(solved) = self.solve(option)? else {
            return Ok(expired_results());
        };
        let mut results = solved.results_for_strike(solved.strike)?;
        if self.control_variate {
            let (analytic, fd) = self.control_variate_engines();
            let european =
                VanillaOption::european(*option.payoff(), option.exercise().last_date()?);
            results.value += analytic.calculate(&european)?.value - fd.calculate(&european)?.value;
        }
        Ok(results)
    }
}
