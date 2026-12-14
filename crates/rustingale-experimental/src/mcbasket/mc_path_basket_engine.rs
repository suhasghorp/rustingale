//! Monte Carlo engine for path-dependent options without early exercise
//! (`ql/experimental/mcbasket/mcpathbasketengine.{hpp,cpp}`).

use rustingale_core::{Real, Result};
use rustingale_engines::{McTimeSteps, MultiAssetSimulation};
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MultiPath, PathPricer};

use super::{PathMultiAssetOption, PayoffOnPaths};

/// Prices the payments of path-dependent options by Monte Carlo simulation
/// of correlated Black-Scholes processes, never exercising
/// (`QuantLib::MCPathBasketEngine<RNG, S>`).
#[derive(Debug, Clone)]
pub struct McPathBasketEngine<R> {
    simulation: MultiAssetSimulation<R>,
    time_steps: McTimeSteps,
}

impl<R> McPathBasketEngine<R> {
    /// Engine that simulates the assets in `time_steps` and at the fixings.
    pub const fn new(simulation: MultiAssetSimulation<R>, time_steps: McTimeSteps) -> Self {
        Self {
            simulation,
            time_steps,
        }
    }
}

/// The discounted payments (C++ `EuropeanPathMultiPathPricer`).
#[derive(Debug)]
struct PaymentsPathPricer(PayoffOnPaths);

impl PathPricer<MultiPath> for PaymentsPathPricer {
    fn price(&self, path: &MultiPath) -> Result<Real> {
        let cash_flows = self.0.cash_flows(path)?;
        Ok(cash_flows
            .payments
            .iter()
            .zip(&self.0.discounts)
            .map(|(payment, discount)| payment * discount)
            .sum())
    }
}

impl<R> PricingEngine<PathMultiAssetOption> for McPathBasketEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &PathMultiAssetOption) -> Result<OptionResults> {
        if option.is_expired(self.simulation.risk_free_rate().reference_date())? {
            return Ok(OptionResults::expired());
        }
        let (payoff, grid) = PayoffOnPaths::on_grid(option, &self.simulation, self.time_steps)?;
        self.simulation.simulate(&grid, PaymentsPathPricer(payoff))
    }
}
