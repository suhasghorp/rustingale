//! Abstract two-factor short-rate model, dynamics, and 2-D trinomial lattice tree matching
//! `ql/models/shortrate/twofactormodel.{hpp,cpp}`.

use crate::calibration::model::ShortRateModel;
use crate::processes::composite::StochasticProcessArray;
use rustingale_core::{DiscountFactor, Rate, Real, Result, Size, Time};
use rustingale_math::{Array, Matrix};
use rustingale_methods::lattices::{
    DiscretizedAsset, Lattice, TreeLattice, TreeLattice2D, TreeLatticeModel, TrinomialTree,
};
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Short-rate dynamics of two correlated state variables $x_t$ and $y_t$
/// (`QuantLib::TwoFactorModel::ShortRateDynamics`).
pub trait TwoFactorShortRateDynamics: Send + Sync {
    /// Computes the short rate $r_t = f(t, x_t, y_t)$.
    fn short_rate(&self, t: Time, x: Real, y: Real) -> Rate;

    /// Returns the risk-neutral 1-D process for the first factor $x_t$.
    fn x_process(&self) -> Arc<dyn StochasticProcess1D>;

    /// Returns the risk-neutral 1-D process for the second factor $y_t$.
    fn y_process(&self) -> Arc<dyn StochasticProcess1D>;

    /// Returns the instantaneous correlation $\rho$ between $W^x$ and $W^y$.
    fn correlation(&self) -> Real;

    /// Returns the joint 2-D stochastic process $(x_t, y_t)$.
    fn process(&self) -> Result<Arc<dyn StochasticProcess>> {
        let mut corr = Matrix::zeros(2, 2);
        corr[(0, 0)] = 1.0;
        corr[(1, 1)] = 1.0;
        corr[(0, 1)] = self.correlation();
        corr[(1, 0)] = self.correlation();
        let arr = StochasticProcessArray::new(vec![self.x_process(), self.y_process()], &corr)?;
        Ok(Arc::new(arr))
    }
}

/// Abstract two-factor short-rate model (`QuantLib::TwoFactorModel`).
pub trait TwoFactorModel: ShortRateModel {
    /// Returns the two-factor short-rate dynamics.
    fn dynamics(&self) -> Result<Arc<dyn TwoFactorShortRateDynamics>>;

    /// Builds a default 2-D recombining trinomial short-rate tree over `grid`.
    fn default_two_factor_tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let dyn_ = self.dynamics()?;
        let tree1 = TrinomialTree::new(dyn_.x_process().as_ref(), grid.clone(), false)?;
        let tree2 = TrinomialTree::new(dyn_.y_process().as_ref(), grid.clone(), false)?;
        let tree = TwoFactorShortRateTree::new(tree1, tree2, dyn_)?;
        Ok(Arc::new(tree))
    }
}

/// [`TreeLatticeModel`] implementation for [`TwoFactorShortRateTree`].
pub struct TwoFactorShortRateTreeModel {
    lattice2d: TreeLattice2D,
    dynamics: Arc<dyn TwoFactorShortRateDynamics>,
}

impl std::fmt::Debug for TwoFactorShortRateTreeModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoFactorShortRateTreeModel")
            .field("correlation", &self.dynamics.correlation())
            .finish_non_exhaustive()
    }
}

impl TwoFactorShortRateTreeModel {
    /// Creates a `TwoFactorShortRateTreeModel` from two trinomial trees and `dynamics`.
    pub fn new(
        tree1: TrinomialTree,
        tree2: TrinomialTree,
        dynamics: Arc<dyn TwoFactorShortRateDynamics>,
    ) -> Result<Self> {
        let lattice2d = TreeLattice2D::new(tree1, tree2, dynamics.correlation())?;
        Ok(Self {
            lattice2d,
            dynamics,
        })
    }
}

impl TreeLatticeModel for TwoFactorShortRateTreeModel {
    fn time_grid(&self) -> &TimeGrid {
        self.lattice2d.time_grid()
    }

    fn branches(&self) -> Size {
        9
    }

    fn size(&self, i: Size) -> Size {
        self.lattice2d.size(i)
    }

    fn discount(&self, i: Size, index: Size) -> DiscountFactor {
        let x = self.lattice2d.underlying1(i, index);
        let y = self.lattice2d.underlying2(i, index);
        let t = self.lattice2d.time_grid()[i];
        let dt = self.lattice2d.time_grid().dt(i);
        let r = self.dynamics.short_rate(t, x, y);
        (-r * dt).exp()
    }

    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size {
        self.lattice2d.descendant(i, index, branch)
    }

    fn probability(&self, i: Size, index: Size, branch: Size) -> Real {
        self.lattice2d.probability(i, index, branch)
    }

    fn stepback(&self, i: Size, values: &Array, new_values: &mut Array) -> Result<()> {
        let t = self.lattice2d.time_grid()[i];
        let dt = self.lattice2d.time_grid().dt(i);
        let dynamics = self.dynamics.as_ref();
        self.lattice2d.stepback_with_discounts(
            i,
            values.as_slice(),
            new_values.as_mut_slice(),
            |x, y| (-dynamics.short_rate(t, x, y) * dt).exp(),
        );
        Ok(())
    }
}

/// Recombining 2-D trinomial lattice discretizing a two-factor short-rate model
/// (`QuantLib::TwoFactorModel::ShortRateTree`).
#[derive(Debug)]
pub struct TwoFactorShortRateTree {
    lattice: TreeLattice<TwoFactorShortRateTreeModel>,
}

impl TwoFactorShortRateTree {
    /// Creates a `TwoFactorShortRateTree` from two 1-D trinomial trees and `dynamics`.
    pub fn new(
        tree1: TrinomialTree,
        tree2: TrinomialTree,
        dynamics: Arc<dyn TwoFactorShortRateDynamics>,
    ) -> Result<Self> {
        let model = TwoFactorShortRateTreeModel::new(tree1, tree2, dynamics)?;
        let lattice = TreeLattice::new(model)?;
        Ok(Self { lattice })
    }

    /// Returns a reference to the underlying [`TreeLattice`].
    #[must_use]
    pub const fn lattice(&self) -> &TreeLattice<TwoFactorShortRateTreeModel> {
        &self.lattice
    }
}

impl Lattice for TwoFactorShortRateTree {
    fn time_grid(&self) -> &TimeGrid {
        self.lattice.time_grid()
    }

    fn initialize(&self, asset: &mut dyn DiscretizedAsset, t: Time) -> Result<()> {
        self.lattice.initialize(asset, t)
    }

    fn rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()> {
        self.lattice.rollback(asset, to)
    }

    fn partial_rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()> {
        self.lattice.partial_rollback(asset, to)
    }

    fn present_value(&self, asset: &dyn DiscretizedAsset) -> Result<Real> {
        self.lattice.present_value(asset)
    }

    fn grid(&self, t: Time) -> Result<Array> {
        self.lattice.grid(t)
    }
}
