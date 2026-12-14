//! Exotic options on several assets and their Monte Carlo engines
//! (`ql/experimental/exoticoptions/`).

mod everest_option;
mod himalaya_option;
mod mc_everest_engine;
mod mc_himalaya_engine;
mod mc_pagoda_engine;
mod pagoda_option;

use rustingale_core::{Result, ql_require};
use rustingale_engines::MultiAssetSimulation;
use rustingale_math::randomnumbers::RngTraits;
use rustingale_time::{Date, TimeGrid};

pub use everest_option::{EverestOption, EverestOptionResults};
pub use himalaya_option::HimalayaOption;
pub use mc_everest_engine::McEverestEngine;
pub use mc_himalaya_engine::McHimalayaEngine;
pub use mc_pagoda_engine::McPagodaEngine;
pub use pagoda_option::PagodaOption;

/// Checks that there are fixing dates and that they increase.
pub(crate) fn check_fixing_dates(fixing_dates: &[Date]) -> Result<()> {
    ql_require!(!fixing_dates.is_empty(), "no fixing dates given");
    ql_require!(
        fixing_dates.windows(2).all(|d| d[0] < d[1]),
        "fixing dates not sorted"
    );
    Ok(())
}

/// Grid through the fixings. A fixing at the reference date is the start of
/// the paths and no node of its own.
fn fixing_grid<R: RngTraits>(
    simulation: &MultiAssetSimulation<R>,
    fixing_dates: &[Date],
) -> Result<TimeGrid> {
    let times = fixing_dates
        .iter()
        .map(|&d| simulation.time(d))
        .collect::<Result<Vec<_>>>()?;
    ql_require!(
        times.iter().all(|&t| t >= 0.0),
        "seasoned options are not handled"
    );
    ql_require!(
        times.last().is_some_and(|&t| t > 0.0),
        "no fixing after the reference date"
    );
    TimeGrid::from_mandatory_times(times)
}
