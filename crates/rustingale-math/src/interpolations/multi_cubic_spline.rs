//! N-dimensional natural cubic spline interpolation matching
//! `ql/math/interpolations/multicubicspline.hpp`.

use rustingale_core::{Real, Result, Size, ql_require};
use std::ops::{Index, IndexMut};

/// Grid coordinates per dimension (`QuantLib::SplineGrid`).
pub type SplineGrid = Vec<Vec<Real>>;

/// N-dimensional data table stored in row-major order (`QuantLib::detail::DataTable`).
#[derive(Debug, Clone, PartialEq)]
pub struct DataTable {
    dims: Vec<Size>,
    strides: Vec<Size>,
    data: Vec<Real>,
}

impl DataTable {
    /// Creates an N-dimensional zero-initialized table with shape `dims`.
    pub fn new(dims: &[Size]) -> Result<Self> {
        ql_require!(!dims.is_empty(), "DataTable requires at least 1 dimension");
        let mut strides = vec![1; dims.len()];
        for i in (0..dims.len() - 1).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        let total: Size = dims.iter().product();
        Ok(Self {
            dims: dims.to_vec(),
            strides,
            data: vec![0.0; total],
        })
    }

    /// Creates a zero-initialized `DataTable` matching the dimensions of `grid`.
    pub fn from_grid(grid: &SplineGrid) -> Result<Self> {
        let dims: Vec<Size> = grid.iter().map(Vec::len).collect();
        Self::new(&dims)
    }

    /// Returns the shape of the table.
    pub fn dims(&self) -> &[Size] {
        &self.dims
    }

    /// Returns the total number of elements.
    pub fn len(&self) -> Size {
        self.data.len()
    }

    /// Returns `true` if the table has zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    fn flat_index(&self, indices: &[Size]) -> Size {
        assert_eq!(
            indices.len(),
            self.dims.len(),
            "index dimension mismatch: expected {}, got {}",
            self.dims.len(),
            indices.len()
        );
        let mut idx = 0;
        for (i, (&k, &d)) in indices.iter().zip(&self.dims).enumerate() {
            assert!(
                k < d,
                "index {k} out of bounds for dimension {i} (size {d})"
            );
            idx += k * self.strides[i];
        }
        idx
    }

    /// Returns the element at `indices`.
    pub fn get(&self, indices: &[Size]) -> Real {
        self.data[self.flat_index(indices)]
    }

    /// Sets the element at `indices` to `val`.
    pub fn set(&mut self, indices: &[Size], val: Real) {
        let idx = self.flat_index(indices);
        self.data[idx] = val;
    }

    /// Returns a reference to the underlying flat row-major storage.
    pub fn as_slice(&self) -> &[Real] {
        &self.data
    }

    /// Returns a mutable reference to the underlying flat row-major storage.
    pub fn as_mut_slice(&mut self) -> &mut [Real] {
        &mut self.data
    }
}

impl Index<&[Size]> for DataTable {
    type Output = Real;

    fn index(&self, indices: &[Size]) -> &Self::Output {
        &self.data[self.flat_index(indices)]
    }
}

impl IndexMut<&[Size]> for DataTable {
    fn index_mut(&mut self, indices: &[Size]) -> &mut Self::Output {
        let idx = self.flat_index(indices);
        &mut self.data[idx]
    }
}

fn base_cubic_spline(d: &[Real], d2: &[Real], y: &[Real], y2: &mut [Real], v: &mut [Real]) {
    let dim = d.len();
    let mut j = 1;
    let mut k = 2;
    let mut l = 3;
    let w_init = (y[1] - y[0]) / d[0];
    let mut u = (y[2] - y[1]) / d[1];
    y2[1] = -d[1] / d2[0];
    v[1] = 6.0 * (u - w_init) / d2[0];
    while k < dim {
        let w = (y[l] - y[k]) / d[k];
        u = (u - w) * 6.0;
        let t = -y2[j] * d[j] - d2[j];
        y2[k] = d[k] / t;
        v[k] = (u + d[j] * v[j]) / t;
        u = w;
        j = k;
        k = l;
        l += 1;
    }
    y2[0] = 0.0;
    y2[dim] = 0.0;
    while k != 0 {
        y2[k - 1] = y2[k - 1] * y2[l - 1] + v[k - 1];
        k -= 1;
        l -= 1;
    }
}

#[inline]
fn base_cubic_splint(
    a: Real,
    b: Real,
    a2: Real,
    b2: Real,
    i: Size,
    y: &[Real],
    y2: &[Real],
) -> Real {
    if i + 1 >= y.len() {
        a * y[i]
    } else {
        a * y[i] + b * y[i + 1] + a2 * y2[i] + b2 * y2[i + 1]
    }
}

/// N-dimensional natural cubic spline interpolation (`QuantLib::MultiCubicSpline`).
///
/// Supports arbitrary dimension $N \ge 1$ where each grid axis has at least 4 strictly
/// increasing coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiCubicSpline {
    grid: SplineGrid,
    y: DataTable,
    ae: Vec<bool>,
    d_data: Vec<Real>,
    d_offsets: Vec<Size>,
    d2_data: Vec<Real>,
    d2_offsets: Vec<Size>,
    y2: DataTable,
}

impl MultiCubicSpline {
    /// Creates and initializes an N-dimensional cubic spline over `grid` and `y`.
    ///
    /// If `allow_extrapolation` is empty, extrapolation is disallowed on all axes.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions mismatch, any axis has fewer than 4 points, or coordinates
    /// are not strictly increasing.
    pub fn new(grid: SplineGrid, y: DataTable, allow_extrapolation: Vec<bool>) -> Result<Self> {
        let ndim = grid.len();
        ql_require!(ndim >= 1, "MultiCubicSpline requires at least 1 dimension");
        let ae = if allow_extrapolation.is_empty() {
            vec![false; ndim]
        } else {
            ql_require!(
                allow_extrapolation.len() == ndim,
                "extrapolation flags length ({}) must match dimensions ({ndim})",
                allow_extrapolation.len()
            );
            allow_extrapolation
        };

        let expected_dims: Vec<Size> = grid.iter().map(Vec::len).collect();
        ql_require!(
            y.dims() == expected_dims.as_slice(),
            "y table dimensions ({:?}) do not match grid dimensions ({expected_dims:?})",
            y.dims()
        );

        let total_d: Size = grid.iter().map(|v| v.len().saturating_sub(1)).sum();
        let total_d2: Size = grid.iter().map(|v| v.len().saturating_sub(2)).sum();
        let mut d_data = Vec::with_capacity(total_d);
        let mut d_offsets = Vec::with_capacity(ndim + 1);
        let mut d2_data = Vec::with_capacity(total_d2);
        let mut d2_offsets = Vec::with_capacity(ndim + 1);
        d_offsets.push(0);
        d2_offsets.push(0);

        for (j, v) in grid.iter().enumerate() {
            let dim = v.len().saturating_sub(1);
            ql_require!(
                dim >= 3,
                "Dimension {j} : not enough points for interpolation"
            );
            for k in 0..dim {
                let step = v[k + 1] - v[k];
                ql_require!(step > 0.0, "Dimension {j} : invalid data");
                d_data.push(step);
                if k != 0 {
                    d2_data.push(2.0 * (v[k + 1] - v[k - 1]));
                }
            }
            d_offsets.push(d_data.len());
            d2_offsets.push(d2_data.len());
        }

        let mut y2 = DataTable::from_grid(&grid)?;
        let last_axis = ndim - 1;
        let last_len = grid[last_axis].len();
        let mut v_work = vec![0.0; last_len];
        let d_last = &d_data[d_offsets[last_axis]..d_offsets[last_axis + 1]];
        let d2_last = &d2_data[d2_offsets[last_axis]..d2_offsets[last_axis + 1]];
        for (y_chunk, y2_chunk) in y
            .as_slice()
            .chunks_exact(last_len)
            .zip(y2.as_mut_slice().chunks_exact_mut(last_len))
        {
            base_cubic_spline(d_last, d2_last, y_chunk, y2_chunk, &mut v_work);
        }

        Ok(Self {
            grid,
            y,
            ae,
            d_data,
            d_offsets,
            d2_data,
            d2_offsets,
            y2,
        })
    }

    /// Evaluates the N-dimensional cubic spline at `x`.
    pub fn value(&self, x: &[Real]) -> Result<Real> {
        let ndim = self.grid.len();
        ql_require!(
            x.len() == ndim,
            "argument length ({}) must match spline dimensions ({ndim})",
            x.len()
        );

        let mut a = vec![0.0; ndim];
        let mut b = vec![0.0; ndim];
        let mut a2 = vec![0.0; ndim];
        let mut b2 = vec![0.0; ndim];
        let mut idx = vec![0; ndim];

        for j in 0..ndim {
            let v = &self.grid[j];
            let sz = v.len() - 1;
            if x[j] < v[0] || x[j] >= v[sz] {
                ql_require!(self.ae[j], "Dimension {j}: extrapolation is not allowed.");
                a[j] = 1.0;
                a2[j] = 0.0;
                b[j] = 0.0;
                b2[j] = 0.0;
                idx[j] = if x[j] < v[0] { 0 } else { sz };
            } else {
                let k = v.partition_point(|&vj| vj <= x[j]) - 1;
                idx[j] = k;
                let h = v[k + 1] - v[k];
                a[j] = (v[k + 1] - x[j]) / h;
                b[j] = (x[j] - v[k]) / h;
                a2[j] = (a[j] * a[j] * a[j] - a[j]) * h * h / 6.0;
                b2[j] = (b[j] * b[j] * b[j] - b[j]) * h * h / 6.0;
            }
        }

        Ok(self.splint_axis(0, 0, &a, &b, &a2, &b2, &idx))
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    fn splint_axis(
        &self,
        axis: Size,
        offset: Size,
        a: &[Real],
        b: &[Real],
        a2: &[Real],
        b2: &[Real],
        idx: &[Size],
    ) -> Real {
        let len = self.y.dims[axis];
        if axis == self.grid.len() - 1 {
            return base_cubic_splint(
                a[axis],
                b[axis],
                a2[axis],
                b2[axis],
                idx[axis],
                &self.y.data[offset..offset + len],
                &self.y2.data[offset..offset + len],
            );
        }

        let stride = self.y.strides[axis];
        let mut v1 = Vec::with_capacity(len);
        for j in 0..len {
            v1.push(self.splint_axis(axis + 1, offset + j * stride, a, b, a2, b2, idx));
        }
        let mut v2 = vec![0.0; len];
        let mut work = vec![0.0; len];
        base_cubic_spline(
            &self.d_data[self.d_offsets[axis]..self.d_offsets[axis + 1]],
            &self.d2_data[self.d2_offsets[axis]..self.d2_offsets[axis + 1]],
            &v1,
            &mut v2,
            &mut work,
        );
        base_cubic_splint(a[axis], b[axis], a2[axis], b2[axis], idx[axis], &v1, &v2)
    }
}
