//! Transformed 1-D finite-difference grid matching `ql/math/transformedgrid.hpp`.

use crate::Array;
use rustingale_core::{Real, Size};

/// Transformed 1-D grid (`QuantLib::TransformedGrid`).
///
/// Stores a base grid $x_i$, a transformed grid $g(x_i)$, backward spacings
/// $\Delta x_i^-$, forward spacings $\Delta x_i^+$, and central spacings $\Delta x_i$.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransformedGrid {
    grid: Array,
    transformed: Array,
    dxm: Array,
    dxp: Array,
    dx: Array,
}

impl TransformedGrid {
    /// Creates an identity-transformed grid from `grid`.
    pub fn new(grid: Array) -> Self {
        let n = grid.len();
        let transformed = grid.clone();
        let (dxm, dxp, dx) = Self::compute_spacings(&transformed, n);
        Self {
            grid,
            transformed,
            dxm,
            dxp,
            dx,
        }
    }

    /// Creates a transformed grid by applying `func` elementwise to `grid`.
    pub fn with_transform<F: Fn(Real) -> Real>(grid: Array, func: F) -> Self {
        let n = grid.len();
        let transformed = Array::from_fn(n, |i| func(grid[i]));
        let (dxm, dxp, dx) = Self::compute_spacings(&transformed, n);
        Self {
            grid,
            transformed,
            dxm,
            dxp,
            dx,
        }
    }

    /// Creates a transformed grid using forward transform `func` and inverse transform `inv_func`.
    ///
    /// Computes `transformed_grid[i] = func(grid[i])`, and sets spacings via `inv_func`.
    pub fn with_inverse<F: Fn(Real) -> Real, G: Fn(Real) -> Real>(
        grid: Array,
        func: F,
        inv_func: G,
    ) -> Self {
        let n = grid.len();
        let transformed = Array::from_fn(n, |i| func(grid[i]));
        let mut dxm = Array::new(n);
        let mut dxp = Array::new(n);
        let mut dx = Array::new(n);
        if n >= 2 {
            for i in 1..n - 1 {
                dxm[i] = transformed[i] - transformed[i - 1];
                dxp[i] = transformed[i + 1] - transformed[i];
                dx[i] = inv_func(grid[i + 1]) - inv_func(grid[i - 1]);
            }
        }
        Self {
            grid,
            transformed,
            dxm,
            dxp,
            dx,
        }
    }

    fn compute_spacings(tg: &Array, n: Size) -> (Array, Array, Array) {
        let mut dxm = Array::new(n);
        let mut dxp = Array::new(n);
        let mut dx = Array::new(n);
        if n >= 2 {
            for i in 1..n - 1 {
                dxm[i] = tg[i] - tg[i - 1];
                dxp[i] = tg[i + 1] - tg[i];
                dx[i] = dxm[i] + dxp[i];
            }
        }
        (dxm, dxp, dx)
    }

    /// Underlying grid array.
    pub const fn grid_array(&self) -> &Array {
        &self.grid
    }

    /// Transformed grid array.
    pub const fn transformed_grid_array(&self) -> &Array {
        &self.transformed
    }

    /// Backward spacing array.
    pub const fn dxm_array(&self) -> &Array {
        &self.dxm
    }

    /// Forward spacing array.
    pub const fn dxp_array(&self) -> &Array {
        &self.dxp
    }

    /// Central spacing array.
    pub const fn dx_array(&self) -> &Array {
        &self.dx
    }

    /// Grid value at index `i`.
    pub fn grid(&self, i: Size) -> Real {
        self.grid[i]
    }

    /// Transformed grid value at index `i`.
    pub fn transformed_grid(&self, i: Size) -> Real {
        self.transformed[i]
    }

    /// Backward spacing at index `i`.
    pub fn dxm(&self, i: Size) -> Real {
        self.dxm[i]
    }

    /// Forward spacing at index `i`.
    pub fn dxp(&self, i: Size) -> Real {
        self.dxp[i]
    }

    /// Central spacing at index `i`.
    pub fn dx(&self, i: Size) -> Real {
        self.dx[i]
    }

    /// Number of grid points.
    pub fn len(&self) -> Size {
        self.grid.len()
    }

    /// Returns `true` if the grid has zero points.
    pub fn is_empty(&self) -> bool {
        self.grid.is_empty()
    }
}

/// Log-transformed grid (`QuantLib::LogGrid`), mapping `grid` via `Real::exp`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogGrid {
    inner: TransformedGrid,
}

impl LogGrid {
    /// Creates a `LogGrid` from log-space points `grid`.
    pub fn new(grid: Array) -> Self {
        Self {
            inner: TransformedGrid::with_transform(grid, Real::exp),
        }
    }

    /// Returns the log-space grid array.
    pub const fn log_grid_array(&self) -> &Array {
        self.inner.grid_array()
    }

    /// Returns the exponentiated grid array.
    pub const fn grid_array(&self) -> &Array {
        self.inner.transformed_grid_array()
    }

    /// Returns the log-space point at index `i`.
    pub fn log_grid(&self, i: Size) -> Real {
        self.inner.grid(i)
    }

    /// Returns the exponentiated point at index `i`.
    pub fn grid(&self, i: Size) -> Real {
        self.inner.transformed_grid(i)
    }

    /// Returns a reference to the underlying [`TransformedGrid`].
    pub const fn as_transformed_grid(&self) -> &TransformedGrid {
        &self.inner
    }
}
