//! A lattice discounting at a spread over another one
//! (`QuantLib::OneFactorModel::ShortRateTree::setSpread`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Spread, Time, close, ql_require};
use rustingale_math::Array;
use rustingale_methods::lattices::{DiscretizedAsset, Lattice};
use rustingale_time::TimeGrid;

/// `lattice` with a continuous `spread` added to every short rate.
///
/// A constant spread multiplies each step's discount factors by
/// `exp(-spread * dt)`, so it can be applied outside the lattice: any
/// short-rate model works, where C++ allows only one-factor trees.
pub(super) struct SpreadedLattice {
    lattice: Arc<dyn Lattice>,
    spread: Spread,
}

impl SpreadedLattice {
    pub(super) const fn new(lattice: Arc<dyn Lattice>, spread: Spread) -> Self {
        Self { lattice, spread }
    }
}

impl Lattice for SpreadedLattice {
    fn time_grid(&self) -> &TimeGrid {
        self.lattice.time_grid()
    }

    fn initialize(&self, asset: &mut dyn DiscretizedAsset, t: Time) -> Result<()> {
        self.lattice.initialize(asset, t)
    }

    fn rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()> {
        self.partial_rollback(asset, to)?;
        asset.adjust_values()
    }

    fn partial_rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()> {
        let from = asset.state().time;
        if close(from, to) {
            return Ok(());
        }
        ql_require!(
            from > to,
            "cannot roll the asset back to {to} (it is already at t = {from})"
        );
        let grid = self.lattice.time_grid();
        let (i_from, i_to) = (grid.index(from)?, grid.index(to)?);
        for i in (i_to..i_from).rev() {
            self.lattice.partial_rollback(asset, grid[i])?;
            let discount = (-self.spread * grid.dt(i)).exp();
            for value in &mut asset.state_mut().values {
                *value *= discount;
            }
            if i != i_to {
                asset.adjust_values()?;
            }
        }
        Ok(())
    }

    fn present_value(&self, asset: &dyn DiscretizedAsset) -> Result<Real> {
        let discount = (-self.spread * asset.state().time).exp();
        Ok(self.lattice.present_value(asset)? * discount)
    }

    fn grid(&self, t: Time) -> Result<Array> {
        self.lattice.grid(t)
    }
}
