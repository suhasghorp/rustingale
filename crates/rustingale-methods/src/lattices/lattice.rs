//! Lattice traits, 1-D/2-D tree lattices, Black–Scholes lattice, and discretized assets.
//!
//! Mirrors `ql/numericalmethod.hpp`, `ql/discretizedasset.hpp`,
//! `ql/methods/lattices/lattice.hpp`, `lattice1d.hpp`, `lattice2d.hpp`, and `bsmlattice.hpp`.

use crate::lattices::binomial_tree::Tree;
use crate::lattices::trinomial_tree::TrinomialTree;
use rustingale_core::{
    DiscountFactor, Rate, Real, Result, Size, Time, close, close_enough, ql_require,
};
use rustingale_math::{Array, Matrix, dot_product};
use rustingale_time::{ExerciseType, TimeGrid};
use std::sync::{Arc, RwLock};

/// State of a discretized asset being rolled back on a [`Lattice`].
#[derive(Debug, Clone)]
pub struct AssetState {
    /// Current time of the discretized asset on the lattice grid.
    pub time: Time,
    /// Node values at [`Self::time`].
    pub values: Array,
    /// Latest pre-adjustment timestamp (guards against double adjustment).
    pub latest_pre_adjustment: Time,
    /// Latest post-adjustment timestamp (guards against double adjustment).
    pub latest_post_adjustment: Time,
}

impl Default for AssetState {
    fn default() -> Self {
        Self {
            time: 0.0,
            values: Array::new(0),
            latest_pre_adjustment: f64::MAX,
            latest_post_adjustment: f64::MAX,
        }
    }
}

/// Abstract discretized asset rolled back on a [`Lattice`] (`QuantLib::DiscretizedAsset`).
pub trait DiscretizedAsset: Send + Sync {
    /// Returns an immutable view of the asset's time and node values.
    fn state(&self) -> &AssetState;

    /// Returns a mutable view of the asset's time and node values.
    fn state_mut(&mut self) -> &mut AssetState;

    /// Initializes the asset values vector for `size` nodes at the current time.
    fn reset(&mut self, size: Size) -> Result<()>;

    /// Mandatory stopping times (exercise dates, coupon dates, maturity, ...).
    fn mandatory_times(&self) -> Vec<Time>;

    /// Hook invoked right after stepback and before child options inspect values.
    fn pre_adjust_values_impl(&mut self) -> Result<()> {
        Ok(())
    }

    /// Hook invoked after `pre_adjust_values_impl` and after any dependent values.
    fn post_adjust_values_impl(&mut self) -> Result<()> {
        Ok(())
    }

    /// Performs pre-adjustment once for the current `time`.
    fn pre_adjust_values(&mut self) -> Result<()> {
        let t = self.state().time;
        let last = self.state().latest_pre_adjustment;
        if !close_enough(t, last) {
            self.pre_adjust_values_impl()?;
            self.state_mut().latest_pre_adjustment = t;
        }
        Ok(())
    }

    /// Performs post-adjustment once for the current `time`.
    fn post_adjust_values(&mut self) -> Result<()> {
        let t = self.state().time;
        let last = self.state().latest_post_adjustment;
        if !close_enough(t, last) {
            self.post_adjust_values_impl()?;
            self.state_mut().latest_post_adjustment = t;
        }
        Ok(())
    }

    /// Performs both pre- and post-adjustment.
    fn adjust_values(&mut self) -> Result<()> {
        self.pre_adjust_values()?;
        self.post_adjust_values()
    }
}

/// Discretized zero-coupon unit discount bond (`QuantLib::DiscretizedDiscountBond`).
#[derive(Debug, Clone, Default)]
pub struct DiscretizedDiscountBond {
    state: AssetState,
}

impl DiscretizedAsset for DiscretizedDiscountBond {
    fn state(&self) -> &AssetState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }
    fn reset(&mut self, size: Size) -> Result<()> {
        self.state.values = Array::from_elem(size, 1.0);
        Ok(())
    }
    fn mandatory_times(&self) -> Vec<Time> {
        Vec::new()
    }
}

/// Shared thread-safe handle to a [`DiscretizedAsset`].
#[derive(Clone)]
pub struct DiscretizedAssetHandle(Arc<RwLock<Box<dyn DiscretizedAsset>>>);

impl std::fmt::Debug for DiscretizedAssetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscretizedAssetHandle")
            .finish_non_exhaustive()
    }
}

impl DiscretizedAssetHandle {
    /// Wraps a concrete [`DiscretizedAsset`].
    pub fn new(asset: impl DiscretizedAsset + 'static) -> Self {
        Self(Arc::new(RwLock::new(Box::new(asset))))
    }

    /// Wraps a boxed [`DiscretizedAsset`].
    pub fn from_boxed(asset: Box<dyn DiscretizedAsset>) -> Self {
        Self(Arc::new(RwLock::new(asset)))
    }
}

impl From<Arc<RwLock<Box<dyn DiscretizedAsset>>>> for DiscretizedAssetHandle {
    fn from(inner: Arc<RwLock<Box<dyn DiscretizedAsset>>>) -> Self {
        Self(inner)
    }
}

impl From<Box<dyn DiscretizedAsset>> for DiscretizedAssetHandle {
    fn from(asset: Box<dyn DiscretizedAsset>) -> Self {
        Self::from_boxed(asset)
    }
}

/// Discretized European/Bermudan/American option rolled alongside its underlying asset.
pub struct DiscretizedOption {
    state: AssetState,
    underlying: DiscretizedAssetHandle,
    exercise_type: ExerciseType,
    exercise_times: Vec<Time>,
    time_grid: TimeGrid,
}

impl std::fmt::Debug for DiscretizedOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscretizedOption")
            .field("time", &self.state.time)
            .field("exercise_type", &self.exercise_type)
            .field("exercise_times", &self.exercise_times)
            .finish_non_exhaustive()
    }
}

impl DiscretizedOption {
    /// Creates a discretized option wrapping an `underlying` discretized asset.
    pub fn new(
        underlying: impl Into<DiscretizedAssetHandle>,
        exercise_type: ExerciseType,
        exercise_times: Vec<Time>,
        time_grid: TimeGrid,
    ) -> Self {
        Self {
            state: AssetState::default(),
            underlying: underlying.into(),
            exercise_type,
            exercise_times,
            time_grid,
        }
    }

    fn apply_exercise_condition(&mut self) -> Result<()> {
        let guard = self.underlying.0.read().map_err(|_| {
            rustingale_core::QlError::InvalidOperation("underlying asset lock poisoned".to_string())
        })?;
        let under = &guard.state().values;
        ql_require!(
            under.len() == self.state.values.len(),
            "underlying asset size ({}) != option size ({})",
            under.len(),
            self.state.values.len()
        );
        for (opt_v, &u_v) in self.state.values.iter_mut().zip(under.iter()) {
            if u_v > *opt_v {
                *opt_v = u_v;
            }
        }
        Ok(())
    }

    fn is_on_time(&self, t: Time) -> Result<bool> {
        let idx = self.time_grid.index(t)?;
        Ok(close_enough(self.time_grid[idx], self.state.time))
    }
}

impl DiscretizedAsset for DiscretizedOption {
    fn state(&self) -> &AssetState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }

    fn reset(&mut self, size: Size) -> Result<()> {
        self.state.values = Array::new(size);
        self.adjust_values()
    }

    fn mandatory_times(&self) -> Vec<Time> {
        let mut times = self
            .underlying
            .0
            .read()
            .map(|g| g.mandatory_times())
            .unwrap_or_default();
        times.extend(self.exercise_times.iter().copied().filter(|&t| t >= 0.0));
        times
    }

    fn post_adjust_values_impl(&mut self) -> Result<()> {
        let t = self.state.time;
        match self.exercise_type {
            ExerciseType::European => {
                if let Some(&last_ex) = self.exercise_times.last() {
                    if t >= 0.0 && self.is_on_time(last_ex)? {
                        self.apply_exercise_condition()?;
                    }
                }
            }
            ExerciseType::American => {
                if self.exercise_times.len() >= 2
                    && t >= self.exercise_times[0]
                    && t <= self.exercise_times[1]
                {
                    self.apply_exercise_condition()?;
                }
            }
            ExerciseType::Bermudan => {
                for &ex_t in &self.exercise_times {
                    if ex_t >= 0.0 && self.is_on_time(ex_t)? {
                        self.apply_exercise_condition()?;
                        break;
                    }
                }
            }
            _ => {
                return Err(rustingale_core::QlError::InvalidArgument(format!(
                    "unsupported exercise type: {:?}",
                    self.exercise_type
                )));
            }
        }
        Ok(())
    }
}

/// Abstract lattice method for rolling back discretized assets (`QuantLib::Lattice`).
pub trait Lattice: Send + Sync {
    /// Time grid associated with this lattice.
    fn time_grid(&self) -> &TimeGrid;

    /// Initializes `asset` at time `t` on this lattice.
    fn initialize(&self, asset: &mut dyn DiscretizedAsset, t: Time) -> Result<()>;

    /// Rolls `asset` back to time `to`, applying pre/post adjustments at the final step.
    fn rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()>;

    /// Rolls `asset` back to `to` without applying final-step adjustments.
    fn partial_rollback(&self, asset: &mut dyn DiscretizedAsset, to: Time) -> Result<()>;

    /// Present value of `asset` at its current time using Arrow–Debreu state prices.
    fn present_value(&self, asset: &dyn DiscretizedAsset) -> Result<Real>;

    /// Underlying grid points at time `t`.
    fn grid(&self, t: Time) -> Result<Array>;
}

/// Node topology, discounting, and state-price methods required for tree-based lattices.
pub trait TreeLatticeModel: Send + Sync {
    /// Time grid for this tree lattice.
    fn time_grid(&self) -> &TimeGrid;

    /// Branches per node.
    fn branches(&self) -> Size;

    /// Number of nodes at column `i`.
    fn size(&self, i: Size) -> Size;

    /// One-step discount factor from node `(i, index)`.
    fn discount(&self, i: Size, index: Size) -> DiscountFactor;

    /// Descendant node index at column `i + 1` along `branch`.
    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size;

    /// Branch transition probability from `(i, index)` along `branch`.
    fn probability(&self, i: Size, index: Size, branch: Size) -> Real;

    /// Rolls node values one step back from column `i + 1` to column `i`.
    fn stepback(&self, i: Size, values: &Array, new_values: &mut Array) -> Result<()> {
        let n_nodes = self.size(i);
        let n_branches = self.branches();
        for j in 0..n_nodes {
            let mut val = 0.0;
            for branch in 0..n_branches {
                let p = self.probability(i, j, branch);
                let d = self.descendant(i, j, branch);
                val += p * values[d];
            }
            new_values[j] = val * self.discount(i, j);
        }
        Ok(())
    }
}

/// Generic tree-based lattice with Arrow–Debreu state price caching (`QuantLib::TreeLattice`).
#[derive(Debug)]
pub struct TreeLattice<M: TreeLatticeModel> {
    model: M,
    state_prices: RwLock<Vec<Array>>,
}

impl<M: TreeLatticeModel> TreeLattice<M> {
    /// Creates a new `TreeLattice` wrapping `model`.
    pub fn new(model: M) -> Result<Self> {
        ql_require!(model.branches() > 0, "there is no zeronomial lattice");
        Ok(Self {
            model,
            state_prices: RwLock::new(vec![Array::from_elem(1, 1.0)]),
        })
    }

    /// Reference to the underlying model.
    pub const fn model(&self) -> &M {
        &self.model
    }

    /// Returns the Arrow–Debreu state prices at column `i`.
    pub fn state_prices(&self, i: Size) -> Result<Array> {
        {
            let guard = self.state_prices.read().map_err(|_| {
                rustingale_core::QlError::InvalidOperation("state_prices lock poisoned".to_string())
            })?;
            if i < guard.len() {
                return Ok(guard[i].clone());
            }
        }
        let mut guard = self.state_prices.write().map_err(|_| {
            rustingale_core::QlError::InvalidOperation("state_prices lock poisoned".to_string())
        })?;
        while guard.len() <= i {
            let cur = guard.len() - 1;
            let next_len = self.model.size(cur + 1);
            let mut next_sp = Array::new(next_len);
            let n_branches = self.model.branches();
            for j in 0..self.model.size(cur) {
                let disc = self.model.discount(cur, j);
                let sp = guard[cur][j];
                for l in 0..n_branches {
                    let desc = self.model.descendant(cur, j, l);
                    let prob = self.model.probability(cur, j, l);
                    next_sp[desc] += sp * disc * prob;
                }
            }
            guard.push(next_sp);
        }
        Ok(guard[i].clone())
    }
}

impl<M: TreeLatticeModel> Lattice for TreeLattice<M> {
    fn time_grid(&self) -> &TimeGrid {
        self.model.time_grid()
    }

    fn initialize(&self, asset: &mut dyn DiscretizedAsset, t: Time) -> Result<()> {
        let i = self.model.time_grid().index(t)?;
        asset.state_mut().time = t;
        asset.reset(self.model.size(i))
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
        let grid = self.model.time_grid();
        let i_from = grid.index(from)?;
        let i_to = grid.index(to)?;
        let mut scratch: Vec<Real> = Vec::new();
        for i in (i_to..i_from).rev() {
            let size = self.model.size(i);
            scratch.resize(size, 0.0);
            let mut new_values = Array::from_vec(std::mem::take(&mut scratch));
            self.model
                .stepback(i, &asset.state().values, &mut new_values)?;
            asset.state_mut().time = grid[i];
            let old_values = std::mem::replace(&mut asset.state_mut().values, new_values);
            scratch = old_values.into_vec();
            if i != i_to {
                asset.adjust_values()?;
            }
        }
        Ok(())
    }

    fn present_value(&self, asset: &dyn DiscretizedAsset) -> Result<Real> {
        let i = self.model.time_grid().index(asset.state().time)?;
        let sp = self.state_prices(i)?;
        Ok(dot_product(&asset.state().values, &sp))
    }

    fn grid(&self, t: Time) -> Result<Array> {
        let i = self.model.time_grid().index(t)?;
        Ok(Array::from_iter((0..self.model.size(i)).map(|j| j as Real)))
    }
}

/// Constant-rate Black–Scholes binomial lattice (`QuantLib::BlackScholesLattice`).
#[derive(Debug, Clone)]
pub struct BlackScholesLattice<T: Tree> {
    tree: T,
    time_grid: TimeGrid,
    risk_free_rate: Rate,
    dt: Time,
    discount: DiscountFactor,
}

impl<T: Tree> BlackScholesLattice<T> {
    /// Creates a Black–Scholes lattice around a binomial `tree`.
    pub fn new(tree: T, risk_free_rate: Rate, end: Time, steps: Size) -> Result<Self> {
        ql_require!(steps > 0, "steps must be positive");
        let time_grid = TimeGrid::new(end, steps)?;
        let dt = end / steps as Real;
        let discount = (-risk_free_rate * dt).exp();
        Ok(Self {
            tree,
            time_grid,
            risk_free_rate,
            dt,
            discount,
        })
    }

    /// Reference to the underlying binomial tree.
    pub const fn tree(&self) -> &T {
        &self.tree
    }

    /// Constant risk-free rate.
    pub const fn risk_free_rate(&self) -> Rate {
        self.risk_free_rate
    }

    /// Step duration $\Delta t$.
    pub const fn dt(&self) -> Time {
        self.dt
    }

    /// Underlying asset price at `(i, index)`.
    pub fn underlying(&self, i: Size, index: Size) -> Real {
        self.tree.underlying(i, index)
    }

    /// Prices a European or American payoff directly via backward induction on the lattice.
    pub fn price_option<F>(&self, payoff: F, american: bool) -> Result<Real>
    where
        F: Fn(Real) -> Real,
    {
        let steps = self.time_grid.len() - 1;
        let n_terminal = self.tree.size(steps);
        let mut values =
            Array::from_iter((0..n_terminal).map(|j| payoff(self.tree.underlying(steps, j))));
        for i in (0..steps).rev() {
            let mut next = Array::new(self.tree.size(i));
            self.stepback(i, &values, &mut next)?;
            if american {
                for j in 0..next.len() {
                    let intrinsic = payoff(self.tree.underlying(i, j));
                    if intrinsic > next[j] {
                        next[j] = intrinsic;
                    }
                }
            }
            values = next;
        }
        Ok(values[0])
    }
}

impl<T: Tree> TreeLatticeModel for BlackScholesLattice<T> {
    fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }
    fn branches(&self) -> Size {
        self.tree.branches()
    }
    fn size(&self, i: Size) -> Size {
        self.tree.size(i)
    }
    fn discount(&self, _i: Size, _index: Size) -> DiscountFactor {
        self.discount
    }
    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size {
        self.tree.descendant(i, index, branch)
    }
    fn probability(&self, i: Size, index: Size, branch: Size) -> Real {
        self.tree.probability(i, index, branch)
    }
}

/// 2-D correlated lattice built from two trinomial trees (`QuantLib::TreeLattice2D`).
#[derive(Debug, Clone)]
pub struct TreeLattice2D {
    tree1: TrinomialTree,
    tree2: TrinomialTree,
    m: Matrix,
    rho: Real,
}

impl TreeLattice2D {
    /// Constructs a 2-D trinomial lattice with instantaneous correlation `correlation`.
    ///
    /// # Errors
    /// Returns an error if `correlation` is out of `[-1, 1]` or the two trees have
    /// mismatched time grids.
    pub fn new(tree1: TrinomialTree, tree2: TrinomialTree, correlation: Real) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&correlation),
            "correlation ({correlation}) out of [-1, 1]"
        );
        ql_require!(
            tree1.columns() == tree2.columns() && tree1.columns() >= 2,
            "trinomial trees in TreeLattice2D must have equal column counts >= 2"
        );
        ql_require!(
            tree1.time_grid().len() == tree2.time_grid().len()
                && tree1
                    .time_grid()
                    .times()
                    .iter()
                    .zip(tree2.time_grid().times())
                    .all(|(t1, t2)| close(*t1, *t2)),
            "trinomial trees in TreeLattice2D must share matching time grids"
        );
        let mut m = Matrix::zeros(3, 3);
        if correlation < 0.0 {
            m[(0, 0)] = -1.0;
            m[(0, 1)] = -4.0;
            m[(0, 2)] = 5.0;
            m[(1, 0)] = -4.0;
            m[(1, 1)] = 8.0;
            m[(1, 2)] = -4.0;
            m[(2, 0)] = 5.0;
            m[(2, 1)] = -4.0;
            m[(2, 2)] = -1.0;
        } else {
            m[(0, 0)] = 5.0;
            m[(0, 1)] = -4.0;
            m[(0, 2)] = -1.0;
            m[(1, 0)] = -4.0;
            m[(1, 1)] = 8.0;
            m[(1, 2)] = -4.0;
            m[(2, 0)] = -1.0;
            m[(2, 1)] = -4.0;
            m[(2, 2)] = 5.0;
        }
        Ok(Self {
            tree1,
            tree2,
            m,
            rho: correlation.abs(),
        })
    }

    /// Underlying time grid.
    pub const fn time_grid(&self) -> &TimeGrid {
        self.tree1.time_grid()
    }

    /// Number of nodes in `(i)` equals `tree1.size(i) * tree2.size(i)`.
    pub fn size(&self, i: Size) -> Size {
        self.tree1.size(i) * self.tree2.size(i)
    }

    /// First underlying tree value for 2-D node `index` at column `i`.
    pub fn underlying1(&self, i: Size, index: Size) -> Real {
        let modulo = self.tree1.size(i);
        self.tree1.underlying(i, index % modulo)
    }

    /// Second underlying tree value for 2-D node `index` at column `i`.
    pub fn underlying2(&self, i: Size, index: Size) -> Real {
        let modulo = self.tree1.size(i);
        self.tree2.underlying(i, index / modulo)
    }

    /// Descendant 2-D node index at column `i + 1` along 9-way `branch` (`0..9`).
    pub fn descendant(&self, i: Size, index: Size, branch: Size) -> Size {
        let modulo = self.tree1.size(i);
        let index1 = index % modulo;
        let index2 = index / modulo;
        let branch1 = branch % 3;
        let branch2 = branch / 3;
        let next_modulo = self.tree1.size(i + 1);
        self.tree1.descendant(i, index1, branch1)
            + self.tree2.descendant(i, index2, branch2) * next_modulo
    }

    /// Transition probability for 2-D node `index` at column `i` along `branch` (`0..9`).
    pub fn probability(&self, i: Size, index: Size, branch: Size) -> Real {
        let modulo = self.tree1.size(i);
        let index1 = index % modulo;
        let index2 = index / modulo;
        let branch1 = branch % 3;
        let branch2 = branch / 3;
        let p1 = self.tree1.probability(i, index1, branch1);
        let p2 = self.tree2.probability(i, index2, branch2);
        p1 * p2 + self.rho * self.m[(branch1, branch2)] / 36.0
    }

    /// Rolls `values` (at column `i + 1`) back one step into `new_values` (at column `i`),
    /// multiplying each 2-D node `(x1, y2)` by `discount_at(x1, y2)`.
    pub fn stepback_with_discounts<F>(
        &self,
        i: Size,
        values: &[Real],
        new_values: &mut [Real],
        mut discount_at: F,
    ) where
        F: FnMut(Real, Real) -> Real,
    {
        let n1 = self.tree1.size(i);
        let n2 = self.tree2.size(i);
        let next_n1 = self.tree1.size(i + 1);
        let scale = self.rho / 36.0;
        let c00 = scale * self.m[(0, 0)];
        let c01 = scale * self.m[(1, 0)];
        let c02 = scale * self.m[(2, 0)];
        let c10 = scale * self.m[(0, 1)];
        let c11 = scale * self.m[(1, 1)];
        let c12 = scale * self.m[(2, 1)];
        let c20 = scale * self.m[(0, 2)];
        let c21 = scale * self.m[(1, 2)];
        let c22 = scale * self.m[(2, 2)];

        let tree1_cache: Vec<(Real, [Size; 3], [Real; 3])> = (0..n1)
            .map(|idx1| {
                (
                    self.tree1.underlying(i, idx1),
                    [
                        self.tree1.descendant(i, idx1, 0),
                        self.tree1.descendant(i, idx1, 1),
                        self.tree1.descendant(i, idx1, 2),
                    ],
                    [
                        self.tree1.probability(i, idx1, 0),
                        self.tree1.probability(i, idx1, 1),
                        self.tree1.probability(i, idx1, 2),
                    ],
                )
            })
            .collect();

        for index2 in 0..n2 {
            let y2 = self.tree2.underlying(i, index2);
            let d2_0 = self.tree2.descendant(i, index2, 0) * next_n1;
            let d2_1 = self.tree2.descendant(i, index2, 1) * next_n1;
            let d2_2 = self.tree2.descendant(i, index2, 2) * next_n1;
            let p2_0 = self.tree2.probability(i, index2, 0);
            let p2_1 = self.tree2.probability(i, index2, 1);
            let p2_2 = self.tree2.probability(i, index2, 2);

            let row_out = &mut new_values[index2 * n1..(index2 + 1) * n1];
            for (dst, &(x1, d1, p1)) in row_out.iter_mut().zip(&tree1_cache) {
                let val = (p1[0] * p2_0 + c00) * values[d1[0] + d2_0]
                    + (p1[1] * p2_0 + c01) * values[d1[1] + d2_0]
                    + (p1[2] * p2_0 + c02) * values[d1[2] + d2_0]
                    + (p1[0] * p2_1 + c10) * values[d1[0] + d2_1]
                    + (p1[1] * p2_1 + c11) * values[d1[1] + d2_1]
                    + (p1[2] * p2_1 + c12) * values[d1[2] + d2_1]
                    + (p1[0] * p2_2 + c20) * values[d1[0] + d2_2]
                    + (p1[1] * p2_2 + c21) * values[d1[1] + d2_2]
                    + (p1[2] * p2_2 + c22) * values[d1[2] + d2_2];
                *dst = val * discount_at(x1, y2);
            }
        }
    }
}
