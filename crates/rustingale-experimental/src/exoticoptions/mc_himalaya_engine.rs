//! Monte Carlo engine for Himalaya options
//! (`ql/experimental/exoticoptions/mchimalayaengine.{hpp,cpp}`).

use rustingale_core::{Real, Result, ql_require};
use rustingale_engines::MultiAssetSimulation;
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MultiPath, PathPricer};

use super::{HimalayaOption, fixing_grid};

/// Prices Himalaya options by Monte Carlo simulation of correlated
/// Black-Scholes processes from fixing to fixing
/// (`QuantLib::MCHimalayaEngine<RNG, S>`).
#[derive(Debug, Clone)]
pub struct McHimalayaEngine<R> {
    simulation: MultiAssetSimulation<R>,
}

impl<R> McHimalayaEngine<R> {
    /// Engine that simulates the assets at the fixings.
    pub const fn new(simulation: MultiAssetSimulation<R>) -> Self {
        Self { simulation }
    }
}

/// The discounted call on the average of the best performers (C++
/// `HimalayaMultiPathPricer`).
#[derive(Debug, Clone, Copy)]
struct HimalayaPathPricer {
    strike: Real,
    discount: Real,
}

impl PathPricer<MultiPath> for HimalayaPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        let mut remaining: Vec<_> = multi_path.paths().iter().collect();
        let fixings = multi_path.path_size().saturating_sub(1).min(remaining.len());
        ql_require!(
            fixings > 0,
            "Himalaya option requires at least one fixing date and asset"
        );
        let mut sum = 0.0;
        for i in 1..=fixings {
            let performance = |asset: usize| remaining[asset].value(i) / remaining[asset].value(0);
            // The last of equal performers, as in C++.
            let best = (1..remaining.len()).fold(0, |best, asset| {
                if performance(asset) >= performance(best) {
                    asset
                } else {
                    best
                }
            });
            sum += remaining.remove(best).value(i);
        }
        Ok((sum / fixings as Real - self.strike).max(0.0) * self.discount)
    }
}

impl<R> PricingEngine<HimalayaOption> for McHimalayaEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &HimalayaOption) -> Result<OptionResults> {
        let risk_free = self.simulation.risk_free_rate();
        if option.is_expired(risk_free.reference_date())? {
            return Ok(OptionResults::expired());
        }
        let grid = fixing_grid(&self.simulation, option.fixing_dates())?;
        let discount = risk_free.discount(option.maturity_date(), false)?;
        self.simulation.simulate(
            &grid,
            HimalayaPathPricer {
                strike: option.strike(),
                discount,
            },
        )
    }
}
