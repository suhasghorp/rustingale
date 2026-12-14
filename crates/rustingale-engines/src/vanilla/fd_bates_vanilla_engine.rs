//! Finite-difference Bates engine for vanilla options
//! (`ql/pricingengines/vanilla/fdbatesvanillaengine.{hpp,cpp}`).

use std::fmt;
use std::sync::{Arc, RwLock};

use rustingale_cashflows::Dividend;
use rustingale_core::{Payoff, QlError, Result, Size};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::equity::{BatesModel, HestonModel};
use rustingale_models::finitedifferences::FdmBatesSolver;

use super::analytic_european_engine::expired_results;
use super::fd_heston_vanilla_engine::FdHestonVanillaEngine;

/// Prices vanilla options by solving the Bates partial integro-differential
/// equation on a `(ln S, v)` grid (`QuantLib::FdBatesVanillaEngine`).
///
/// Handles European, American and Bermudan exercise and discrete cash
/// dividends (spot model). The grid is the one of
/// [`FdHestonVanillaEngine`] for the model without its jumps. Value, delta,
/// gamma and theta are read off the solution at today's spot and `v0`.
///
/// The defaults are C++'s: 100 time steps, 100 spot points, 50 variance
/// points, no damping steps, the Hundsdorfer scheme.
pub struct FdBatesVanillaEngine {
    model: Arc<RwLock<BatesModel>>,
    dividends: Vec<Arc<dyn Dividend>>,
    t_grid: Size,
    x_grid: Size,
    v_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
}

impl fmt::Debug for FdBatesVanillaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdBatesVanillaEngine")
            .field("dividends", &self.dividends.len())
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("v_grid", &self.v_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl Clone for FdBatesVanillaEngine {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            dividends: self.dividends.clone(),
            ..*self
        }
    }
}

impl FdBatesVanillaEngine {
    /// Engine for `model` with C++'s defaults.
    pub fn new(model: Arc<RwLock<BatesModel>>) -> Self {
        Self {
            model,
            dividends: Vec::new(),
            t_grid: 100,
            x_grid: 100,
            v_grid: 50,
            damping_steps: 0,
            scheme: FdmSchemeDesc::hundsdorfer(),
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

impl PricingEngine<VanillaOption> for FdBatesVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = {
            let guard = self
                .model
                .read()
                .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
            Arc::clone(guard.process())
        };
        let spot = process.s0().value()?;
        // expiring today: the exercise value (C++ counts the option as
        // expired; the grid is degenerate there)
        if option.exercise().last_date()? == process.risk_free_rate().reference_date() {
            return Ok(OptionResults::from_value(option.payoff().value(spot)));
        }

        let without_jumps = HestonModel::new(Arc::new(process.heston_process().clone()))?;
        let Some(desc) = FdHestonVanillaEngine::new(Arc::new(RwLock::new(without_jumps)))
            .with_dividends(self.dividends.clone())
            .with_t_grid(self.t_grid)
            .with_x_grid(self.x_grid)
            .with_v_grid(self.v_grid)
            .with_damping_steps(self.damping_steps)
            .solver_desc(option)?
        else {
            return Ok(expired_results());
        };
        let solver = FdmBatesSolver::new(
            &process,
            &desc,
            self.scheme,
            FdmBatesSolver::DEFAULT_INTEGRATION_ORDER,
            None,
        )?;
        let v0 = process.v0();
        Ok(OptionResults {
            delta: Some(solver.delta_at(spot, v0)?),
            gamma: Some(solver.gamma_at(spot, v0)?),
            theta: solver.theta_at(spot, v0)?,
            ..OptionResults::from_value(solver.value_at(spot, v0)?)
        })
    }
}
