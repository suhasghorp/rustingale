//! Monte Carlo engine for Pagoda options
//! (`ql/experimental/exoticoptions/mcpagodaengine.{hpp,cpp}`).

use rustingale_core::{Real, Result};
use rustingale_engines::MultiAssetSimulation;
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MultiPath, PathPricer};

use super::{PagodaOption, fixing_grid};

/// Prices Pagoda options by Monte Carlo simulation of correlated
/// Black-Scholes processes from fixing to fixing
/// (`QuantLib::MCPagodaEngine<RNG, S>`).
#[derive(Debug, Clone)]
pub struct McPagodaEngine<R> {
    simulation: MultiAssetSimulation<R>,
}

impl<R> McPagodaEngine<R> {
    /// Engine that simulates the assets at the fixings.
    pub const fn new(simulation: MultiAssetSimulation<R>) -> Self {
        Self { simulation }
    }
}

/// The discounted payoff on the portfolio's performance (C++
/// `PagodaMultiPathPricer`).
#[derive(Debug, Clone, Copy)]
struct PagodaPathPricer {
    roof: Real,
    fraction: Real,
    discount: Real,
}

impl PathPricer<MultiPath> for PagodaPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        let total: Real = multi_path
            .paths()
            .iter()
            .map(|path| {
                let returns: Real = path
                    .values()
                    .as_slice()
                    .windows(2)
                    .map(|s| s[1] / s[0] - 1.0)
                    .sum();
                path.value(0) * returns
            })
            .sum();
        let performance = total / multi_path.asset_number() as Real;
        Ok(self.discount * self.fraction * performance.min(self.roof).max(0.0))
    }
}

impl<R> PricingEngine<PagodaOption> for McPagodaEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &PagodaOption) -> Result<OptionResults> {
        let risk_free = self.simulation.risk_free_rate();
        if option.is_expired(risk_free.reference_date())? {
            return Ok(OptionResults::expired());
        }
        let grid = fixing_grid(&self.simulation, option.fixing_dates())?;
        let discount = risk_free.discount(option.maturity_date(), false)?;
        self.simulation.simulate(
            &grid,
            PagodaPathPricer {
                roof: option.roof(),
                fraction: option.fraction(),
                discount,
            },
        )
    }
}
