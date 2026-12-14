//! Options on several assets whose payments depend on the whole path, and
//! their Monte Carlo engines (`ql/experimental/mcbasket/`).

mod longstaff_schwartz_multi_path_pricer;
mod mc_american_path_engine;
mod mc_path_basket_engine;
mod path_multi_asset_option;
mod path_payoff;

use std::sync::Arc;

use rustingale_core::{DiscountFactor, Result, Size, ql_require};
use rustingale_engines::{McTimeSteps, MultiAssetSimulation};
use rustingale_math::Matrix;
use rustingale_math::randomnumbers::RngTraits;
use rustingale_methods::montecarlo::MultiPath;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::yields::ImpliedTermStructure;
use rustingale_time::{Date, TimeGrid};

pub use longstaff_schwartz_multi_path_pricer::LongstaffSchwartzMultiPathPricer;
pub use mc_american_path_engine::McAmericanPathEngine;
pub use mc_path_basket_engine::McPathBasketEngine;
pub use path_multi_asset_option::PathMultiAssetOption;
pub use path_payoff::{AdaptedPathPayoff, AdaptedValuation, PathCashFlows, PathPayoff};

/// A path-dependent payoff on simulated paths: where its fixings are on the
/// grid and what discounts from them.
#[derive(Clone)]
pub struct PayoffOnPaths {
    payoff: Arc<dyn PathPayoff>,
    /// Index on the grid of each fixing (C++ `timePositions`).
    positions: Vec<Size>,
    /// The risk-free curve as it will be at each fixing.
    forward_curves: Vec<Arc<dyn YieldTermStructure>>,
    /// Discount factor to each fixing.
    discounts: Vec<DiscountFactor>,
}

impl std::fmt::Debug for PayoffOnPaths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PayoffOnPaths")
            .field("payoff", &self.payoff)
            .field("positions", &self.positions)
            .field("discounts", &self.discounts)
            .finish_non_exhaustive()
    }
}

impl PayoffOnPaths {
    /// `payoff` fixed at `positions` on the paths, with the `forward_curves`
    /// at the fixings and the `discounts` to them.
    ///
    /// # Errors
    /// Returns an error if there are no fixings or the sizes differ.
    pub fn new(
        payoff: Arc<dyn PathPayoff>,
        positions: Vec<Size>,
        forward_curves: Vec<Arc<dyn YieldTermStructure>>,
        discounts: Vec<DiscountFactor>,
    ) -> Result<Self> {
        ql_require!(!positions.is_empty(), "no fixings given");
        ql_require!(
            positions.len() == forward_curves.len() && positions.len() == discounts.len(),
            "{} fixings, {} curves and {} discounts given",
            positions.len(),
            forward_curves.len(),
            discounts.len()
        );
        Ok(Self {
            payoff,
            positions,
            forward_curves,
            discounts,
        })
    }

    /// The payoff of `option` on the paths of `simulation`, and the grid
    /// with its fixings they need.
    fn on_grid<R: RngTraits>(
        option: &PathMultiAssetOption,
        simulation: &MultiAssetSimulation<R>,
        time_steps: McTimeSteps,
    ) -> Result<(Self, TimeGrid)> {
        let risk_free = simulation.risk_free_rate();
        let dates: &[Date] = option.fixing_dates();
        let times = dates
            .iter()
            .map(|&d| simulation.time(d))
            .collect::<Result<Vec<_>>>()?;
        ql_require!(
            times.iter().all(|&t| t >= 0.0),
            "seasoned options are not handled"
        );
        let grid = time_steps.grid_through(times.clone())?;
        let payoff = Self::new(
            Arc::clone(option.payoff()),
            times
                .iter()
                .map(|&t| grid.index(t))
                .collect::<Result<_>>()?,
            dates
                .iter()
                .map(|&d| {
                    Arc::new(ImpliedTermStructure::new(Arc::clone(risk_free), d))
                        as Arc<dyn YieldTermStructure>
                })
                .collect(),
            times
                .iter()
                .map(|&t| risk_free.discount_time(t, false))
                .collect::<Result<_>>()?,
        )?;
        Ok((payoff, grid))
    }

    /// Number of fixings.
    fn fixings(&self) -> Size {
        self.positions.len()
    }

    /// What the payoff gives on `path`.
    fn cash_flows(&self, path: &MultiPath) -> Result<PathCashFlows> {
        let mut prices = Matrix::zeros(path.asset_number(), self.fixings());
        for (asset, asset_path) in path.paths().iter().enumerate() {
            for (fixing, &position) in self.positions.iter().enumerate() {
                prices[(asset, fixing)] = asset_path.value(position);
            }
        }
        let mut cash_flows = PathCashFlows::new(self.fixings());
        self.payoff
            .evaluate(&prices, &self.forward_curves, &mut cash_flows)?;
        ql_require!(
            cash_flows.payments.len() == self.fixings()
                && cash_flows.exercises.len() == self.fixings()
                && cash_flows.states.len() == self.fixings(),
            "the payoff changed the number of fixings"
        );
        Ok(cash_flows)
    }
}
