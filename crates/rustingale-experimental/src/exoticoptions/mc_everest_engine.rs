//! Monte Carlo engine for Everest options
//! (`ql/experimental/exoticoptions/mceverestengine.{hpp,cpp}`).

use rustingale_core::{Rate, Real, Result};
use rustingale_engines::{McTimeSteps, MultiAssetSimulation};
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MultiPath, PathPricer};

use super::{EverestOption, EverestOptionResults};

/// Prices Everest options by Monte Carlo simulation of correlated
/// Black-Scholes processes (`QuantLib::MCEverestEngine<RNG, S>`).
#[derive(Debug, Clone)]
pub struct McEverestEngine<R> {
    simulation: MultiAssetSimulation<R>,
    time_steps: McTimeSteps,
}

impl<R> McEverestEngine<R> {
    /// Engine that simulates the assets with `time_steps` up to maturity.
    pub const fn new(simulation: MultiAssetSimulation<R>, time_steps: McTimeSteps) -> Self {
        Self {
            simulation,
            time_steps,
        }
    }
}

/// The discounted payoff on the worst performance (C++
/// `EverestMultiPathPricer`).
#[derive(Debug, Clone, Copy)]
struct EverestPathPricer {
    notional: Real,
    guarantee: Rate,
    discount: Real,
}

impl PathPricer<MultiPath> for EverestPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        let last = multi_path.path_size() - 1;
        let worst = multi_path
            .paths()
            .iter()
            .map(|p| p.value(last) / p.value(0))
            .fold(Real::INFINITY, Real::min);
        Ok((worst + self.guarantee) * self.notional * self.discount)
    }
}

impl<R> PricingEngine<EverestOption> for McEverestEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = EverestOptionResults;

    fn calculate(&self, option: &EverestOption) -> Result<EverestOptionResults> {
        let risk_free = self.simulation.risk_free_rate();
        if option.is_expired(risk_free.reference_date())? {
            return Ok(EverestOptionResults {
                results: OptionResults::expired(),
                expected_yield: None,
            });
        }
        let maturity = option.exercise().last_date()?;
        let grid = self.time_steps.grid(self.simulation.time(maturity)?)?;
        let discount = risk_free.discount(maturity, false)?;
        let results = self.simulation.simulate(
            &grid,
            EverestPathPricer {
                notional: option.notional(),
                guarantee: option.guarantee(),
                discount,
            },
        )?;
        Ok(EverestOptionResults {
            expected_yield: Some(results.value / (option.notional() * discount) - 1.0),
            results,
        })
    }
}
