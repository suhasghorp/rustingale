//! The time grid of an engine on a short-rate tree
//! (`ql/pricingengines/latticeshortratemodelengine.hpp`).

use rustingale_core::{Result, Size, Time};
use rustingale_time::TimeGrid;

/// How a tree engine lays out time.
#[derive(Debug, Clone)]
pub(crate) enum LatticeSteps {
    /// At least this many steps, through the instrument's own times.
    AtLeast(Size),
    /// On a given grid, which must have the instrument's times.
    On(TimeGrid),
}

impl LatticeSteps {
    /// The grid for an instrument with events at `times`; those gone by are
    /// left out.
    pub(crate) fn grid(&self, times: impl IntoIterator<Item = Time>) -> Result<TimeGrid> {
        match self {
            Self::AtLeast(steps) => TimeGrid::from_mandatory_times_with_steps(
                times.into_iter().filter(|&t| t >= 0.0).collect::<Vec<_>>(),
                *steps,
            ),
            Self::On(grid) => Ok(grid.clone()),
        }
    }
}
