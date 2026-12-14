//! Monte Carlo path containers and path-pricer traits.
//!
//! Mirrors `ql/methods/montecarlo/path.hpp`, `multipath.hpp`,
//! `pathpricer.hpp`, and `earlyexercisepathpricer.hpp`.

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Single-factor discretized sample path (`QuantLib::Path`).
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    time_grid: TimeGrid,
    values: Array,
}

impl Path {
    /// Creates a path on `time_grid`, optionally initialized from `values`.
    pub fn new(time_grid: TimeGrid, values: Option<Array>) -> Result<Self> {
        let vals = match values {
            Some(v) => {
                ql_require!(
                    v.len() == time_grid.len(),
                    "path values length ({}) != time grid size ({})",
                    v.len(),
                    time_grid.len()
                );
                v
            }
            None => Array::new(time_grid.len()),
        };
        Ok(Self {
            time_grid,
            values: vals,
        })
    }

    /// Underlying time grid.
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Number of time nodes (`time_grid.size()`).
    pub fn length(&self) -> Size {
        self.values.len()
    }

    /// Whether the path has zero length.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Time coordinate at step index `i`.
    pub fn time(&self, i: Size) -> Time {
        self.time_grid[i]
    }

    /// First value along the path.
    pub fn front(&self) -> Option<Real> {
        self.values.first()
    }

    /// Terminal value along the path.
    pub fn back(&self) -> Option<Real> {
        self.values.last()
    }

    /// Node value at step index `i`.
    pub fn value(&self, i: Size) -> Real {
        self.values[i]
    }

    /// Read-only view of all values.
    pub const fn values(&self) -> &Array {
        &self.values
    }

    /// Mutable view of all values.
    pub fn values_mut(&mut self) -> &mut Array {
        &mut self.values
    }
}

impl std::ops::Index<Size> for Path {
    type Output = Real;
    fn index(&self, index: Size) -> &Self::Output {
        &self.values[index]
    }
}

impl std::ops::IndexMut<Size> for Path {
    fn index_mut(&mut self, index: Size) -> &mut Self::Output {
        &mut self.values[index]
    }
}

/// Multi-asset correlated sample path (`QuantLib::MultiPath`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPath {
    multi_path: Vec<Path>,
}

impl MultiPath {
    /// Creates an empty multi-path for `n_assets` assets on `time_grid`.
    pub fn new(n_assets: Size, time_grid: &TimeGrid) -> Result<Self> {
        let mut multi_path = Vec::with_capacity(n_assets);
        for _ in 0..n_assets {
            multi_path.push(Path::new(time_grid.clone(), None)?);
        }
        Ok(Self { multi_path })
    }

    /// Wraps explicit component [`Path`]s.
    pub fn from_paths(multi_path: Vec<Path>) -> Result<Self> {
        ql_require!(
            !multi_path.is_empty(),
            "MultiPath requires at least one path"
        );
        let n = multi_path[0].length();
        ql_require!(
            multi_path.iter().all(|p| p.length() == n),
            "all component paths in MultiPath must share the same length"
        );
        Ok(Self { multi_path })
    }

    /// Number of assets (rows).
    pub fn asset_number(&self) -> Size {
        self.multi_path.len()
    }

    /// Number of time nodes per asset path.
    pub fn path_size(&self) -> Size {
        self.multi_path.first().map_or(0, Path::length)
    }

    /// Component path slice.
    pub fn paths(&self) -> &[Path] {
        &self.multi_path
    }

    /// Mutable component path slice.
    pub fn paths_mut(&mut self) -> &mut [Path] {
        &mut self.multi_path
    }
}

impl std::ops::Index<Size> for MultiPath {
    type Output = Path;
    fn index(&self, index: Size) -> &Self::Output {
        &self.multi_path[index]
    }
}

impl std::ops::IndexMut<Size> for MultiPath {
    fn index_mut(&mut self, index: Size) -> &mut Self::Output {
        &mut self.multi_path[index]
    }
}

/// Prices a single simulated path (`QuantLib::PathPricer<PathType>`).
pub trait PathPricer<P>: Send + Sync {
    /// Computes the discounted path payoff.
    fn price(&self, path: &P) -> Result<Real>;
}

impl<P, T> PathPricer<P> for Arc<T>
where
    T: PathPricer<P> + ?Sized,
{
    fn price(&self, path: &P) -> Result<Real> {
        (**self).price(path)
    }
}

/// Regression-state type alias for [`EarlyExercisePathPricer`].
pub type BasisFunction<S> = Arc<dyn Fn(&S) -> Real + Send + Sync>;

/// Early-exercise payoff and regression basis interface (`QuantLib::EarlyExercisePathPricer`).
pub trait EarlyExercisePathPricer<P, S>: Send + Sync {
    /// Immediate exercise value at time index `t` along `path`.
    fn exercise_value(&self, path: &P, t: Size) -> Real;

    /// Regression state variable at time index `t` along `path`.
    fn state(&self, path: &P, t: Size) -> S;

    /// Basis functions spanning the conditional continuation value at time `t`.
    fn basis_system(&self) -> Vec<BasisFunction<S>>;
}
