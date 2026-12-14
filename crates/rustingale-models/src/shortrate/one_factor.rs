//! Abstract one-factor short-rate model, dynamics, and trinomial lattice tree matching
//! `ql/models/shortrate/onefactormodel.{hpp,cpp}`.

use crate::calibration::model::{AffineModel, ShortRateModel};
use crate::calibration::parameter::TermStructureFittingImpl;
use rustingale_core::{DiscountFactor, Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::{Lattice, Tree, TreeLattice, TreeLatticeModel, TrinomialTree};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Short-rate dynamics mapping a 1-D state variable $x_t$ to the short rate $r_t$
/// (`QuantLib::OneFactorModel::ShortRateDynamics`).
pub trait OneFactorShortRateDynamics: Send + Sync {
    /// Computes the state variable $x_t$ from time `t` and short rate `r`.
    fn variable(&self, t: Time, r: Rate) -> Real;

    /// Computes the short rate $r_t$ from time `t` and state variable `x`.
    fn short_rate(&self, t: Time, x: Real) -> Rate;

    /// Returns the risk-neutral 1-D process governing $x_t$.
    fn process(&self) -> Arc<dyn StochasticProcess1D>;
}

/// Abstract single-factor short-rate model (`QuantLib::OneFactorModel`).
pub trait OneFactorModel: ShortRateModel {
    /// Returns the short-rate state-variable dynamics for this model.
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>>;

    /// Builds a default recombining trinomial short-rate tree over `grid`.
    fn default_one_factor_tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let dyn_ = self.dynamics()?;
        let trinomial = TrinomialTree::new(dyn_.process().as_ref(), grid.clone(), false)?;
        let tree = OneFactorShortRateTree::new(trinomial, dyn_)?;
        Ok(Arc::new(tree))
    }
}

/// Abstract single-factor affine short-rate model (`QuantLib::OneFactorAffineModel`),
/// pricing zero-coupon bonds via $P(t, T, r_t) = A(t, T) e^{-B(t, T) r_t}$.
pub trait OneFactorAffineModel: OneFactorModel + AffineModel {
    /// Computes the affine factor $A(t, T)$.
    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real>;

    /// Computes the affine factor $B(t, T)$.
    fn b_factor(&self, t: Time, maturity: Time) -> Result<Real>;

    /// Prices a zero-coupon bond at time `now` maturing at `maturity` given scalar `rate`.
    fn discount_bond_rate(&self, now: Time, maturity: Time, rate: Rate) -> Result<Real> {
        let a = self.a_factor(now, maturity)?;
        let b = self.b_factor(now, maturity)?;
        Ok(a * (-b * rate).exp())
    }
}

/// [`TreeLatticeModel`] implementation for [`OneFactorShortRateTree`].
pub struct OneFactorShortRateTreeModel {
    tree: TrinomialTree,
    dynamics: Arc<dyn OneFactorShortRateDynamics>,
    spread: Spread,
}

impl std::fmt::Debug for OneFactorShortRateTreeModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneFactorShortRateTreeModel")
            .field("spread", &self.spread)
            .finish_non_exhaustive()
    }
}

impl OneFactorShortRateTreeModel {
    /// Creates a new `OneFactorShortRateTreeModel`.
    pub fn new(tree: TrinomialTree, dynamics: Arc<dyn OneFactorShortRateDynamics>) -> Self {
        Self {
            tree,
            dynamics,
            spread: 0.0,
        }
    }

    /// Returns a reference to the underlying [`TrinomialTree`].
    #[must_use]
    pub const fn trinomial_tree(&self) -> &TrinomialTree {
        &self.tree
    }

    /// Sets an additive short-rate spread on the tree.
    pub const fn set_spread(&mut self, spread: Spread) {
        self.spread = spread;
    }

    /// Returns the short-rate spread.
    #[must_use]
    pub const fn spread(&self) -> Spread {
        self.spread
    }

    /// Returns the underlying value $x$ at column `i` and node `index`.
    pub fn underlying(&self, i: Size, index: Size) -> Real {
        self.tree.underlying(i, index)
    }
}

impl TreeLatticeModel for OneFactorShortRateTreeModel {
    fn time_grid(&self) -> &TimeGrid {
        self.tree.time_grid()
    }

    fn branches(&self) -> Size {
        3
    }

    fn size(&self, i: Size) -> Size {
        self.tree.size(i)
    }

    fn discount(&self, i: Size, index: Size) -> DiscountFactor {
        let x = self.tree.underlying(i, index);
        let t = self.tree.time_grid()[i];
        let dt = self.tree.time_grid().dt(i);
        let r = self.dynamics.short_rate(t, x) + self.spread;
        (-r * dt).exp()
    }

    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size {
        self.tree.descendant(i, index, branch)
    }

    fn probability(&self, i: Size, index: Size, branch: Size) -> Real {
        self.tree.probability(i, index, branch)
    }
}

/// Recombining trinomial lattice discretizing a one-factor short-rate model
/// (`QuantLib::OneFactorModel::ShortRateTree`).
#[derive(Debug)]
pub struct OneFactorShortRateTree {
    lattice: TreeLattice<OneFactorShortRateTreeModel>,
}

impl OneFactorShortRateTree {
    /// Creates a plain short-rate tree without numerical term-structure fitting.
    pub fn new(tree: TrinomialTree, dynamics: Arc<dyn OneFactorShortRateDynamics>) -> Result<Self> {
        let model = OneFactorShortRateTreeModel::new(tree, dynamics);
        let lattice = TreeLattice::new(model)?;
        Ok(Self { lattice })
    }

    /// Creates a short-rate tree and numerically calibrates `theta` at every step to match
    /// `theta.term_structure()`.
    pub fn new_fitted(
        tree: TrinomialTree,
        dynamics: Arc<dyn OneFactorShortRateDynamics>,
        theta: &Arc<TermStructureFittingImpl>,
    ) -> Result<Self> {
        let n_steps = tree.time_grid().len().saturating_sub(1);
        let lattice = TreeLattice::new(OneFactorShortRateTreeModel::new(tree, dynamics))?;
        theta.reset();

        let mut value = 1.0;
        let v_min = -100.0;
        let v_max = 100.0;
        for i in 0..n_steps {
            let t_i = lattice.time_grid()[i];
            let t_next = lattice.time_grid()[i + 1];
            let discount_bond = theta.term_structure().discount_time(t_next, false)?;
            let state_prices = lattice.state_prices(i)?;
            let size = lattice.model().size(i);
            theta.set(t_i, 0.0);

            let mut solver = Brent::new();
            solver.set_max_evaluations(1000);
            let mut inner_err: Option<rustingale_core::QlError> = None;
            value = solver.solve_with_bracket(
                |guess| {
                    if let Err(err) = theta.change(guess) {
                        if inner_err.is_none() {
                            inner_err = Some(err);
                        }
                        return Real::NAN;
                    }
                    let mut diff = discount_bond;
                    for j in 0..size {
                        diff -= state_prices[j] * lattice.model().discount(i, j);
                    }
                    diff
                },
                1e-7,
                value,
                v_min,
                v_max,
            )?;
            if let Some(err) = inner_err {
                return Err(err);
            }
            theta.change(value)?;
        }
        Ok(Self { lattice })
    }

    /// Returns a reference to the underlying [`TreeLattice`].
    #[must_use]
    pub const fn lattice(&self) -> &TreeLattice<OneFactorShortRateTreeModel> {
        &self.lattice
    }

    /// Returns the Arrow–Debreu state prices at column `i`.
    pub fn state_prices(&self, i: Size) -> Result<Array> {
        self.lattice.state_prices(i)
    }

    /// Returns the number of nodes at column `i`.
    pub fn size(&self, i: Size) -> Size {
        self.lattice.model().size(i)
    }

    /// Returns the underlying value at column `i` and node `index`.
    pub fn underlying(&self, i: Size, index: Size) -> Real {
        self.lattice.model().underlying(i, index)
    }
}

impl Lattice for OneFactorShortRateTree {
    fn time_grid(&self) -> &TimeGrid {
        self.lattice.time_grid()
    }

    fn initialize(
        &self,
        asset: &mut dyn rustingale_methods::lattices::DiscretizedAsset,
        t: Time,
    ) -> Result<()> {
        self.lattice.initialize(asset, t)
    }

    fn rollback(
        &self,
        asset: &mut dyn rustingale_methods::lattices::DiscretizedAsset,
        to: Time,
    ) -> Result<()> {
        self.lattice.rollback(asset, to)
    }

    fn partial_rollback(
        &self,
        asset: &mut dyn rustingale_methods::lattices::DiscretizedAsset,
        to: Time,
    ) -> Result<()> {
        self.lattice.partial_rollback(asset, to)
    }

    fn present_value(
        &self,
        asset: &dyn rustingale_methods::lattices::DiscretizedAsset,
    ) -> Result<Real> {
        self.lattice.present_value(asset)
    }

    fn grid(&self, t: Time) -> Result<Array> {
        let i = self.lattice.time_grid().index(t)?;
        let n = self.lattice.model().size(i);
        ql_require!(n > 0, "empty tree grid at time {t}");
        Ok(Array::from_iter(
            (0..n).map(|j| self.lattice.model().underlying(i, j)),
        ))
    }
}
