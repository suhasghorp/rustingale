//! Sparse matrix and Incomplete LU preconditioner matching
//! `ql/math/matrixutilities/sparsematrix.hpp` and `sparseilupreconditioner.{hpp,cpp}`.

use crate::array::Array;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};
use std::collections::{BTreeMap, BTreeSet};

/// Row-major sparse matrix backed by per-row `BTreeMap<Size, Real>`,
/// matching `QuantLib::SparseMatrix`.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMatrix {
    rows: Size,
    columns: Size,
    data: Vec<BTreeMap<Size, Real>>,
}

impl SparseMatrix {
    /// Creates an all-zero `rows x columns` sparse matrix.
    pub fn new(rows: Size, columns: Size) -> Self {
        Self {
            rows,
            columns,
            data: vec![BTreeMap::new(); rows],
        }
    }

    /// Number of rows (`size1` in Boost uBLAS / QuantLib).
    #[inline]
    pub fn rows(&self) -> Size {
        self.rows
    }

    /// Number of columns (`size2` in Boost uBLAS / QuantLib).
    #[inline]
    pub fn columns(&self) -> Size {
        self.columns
    }

    /// Alias for [`rows`](Self::rows) matching Boost uBLAS `size1()`.
    #[inline]
    pub fn size1(&self) -> Size {
        self.rows
    }

    /// Alias for [`columns`](Self::columns) matching Boost uBLAS `size2()`.
    #[inline]
    pub fn size2(&self) -> Size {
        self.columns
    }

    /// Returns the entry at `(row, col)`, or `0.0` if not explicitly stored.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()` or `col >= self.columns()`.
    #[inline]
    pub fn get(&self, row: Size, col: Size) -> Real {
        assert!(
            row < self.rows && col < self.columns,
            "sparse matrix index out of bounds"
        );
        self.data[row].get(&col).copied().unwrap_or(0.0)
    }

    /// Sets the entry at `(row, col)` to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()` or `col >= self.columns()`.
    #[inline]
    pub fn set(&mut self, row: Size, col: Size, value: Real) {
        assert!(
            row < self.rows && col < self.columns,
            "sparse matrix index out of bounds"
        );
        self.data[row].insert(col, value);
    }

    /// Total number of stored entries across all rows.
    pub fn nnz(&self) -> Size {
        self.data.iter().map(BTreeMap::len).sum()
    }

    /// Iterates over stored `(col, value)` entries in `row`, ordered by column index.
    pub fn iter_row(&self, row: Size) -> impl Iterator<Item = (Size, Real)> + '_ {
        self.data[row].iter().map(|(&c, &v)| (c, v))
    }

    /// Iterates over all stored `(row, col, value)` entries in row-major sorted order.
    pub fn iter_entries(&self) -> impl Iterator<Item = (Size, Size, Real)> + '_ {
        self.data
            .iter()
            .enumerate()
            .flat_map(|(r, map)| map.iter().map(move |(&c, &v)| (r, c, v)))
    }

    /// Matrix-vector product $b = A x$.
    pub fn prod(&self, x: &Array) -> Result<Array> {
        ql_require!(
            x.len() == self.columns,
            "vectors and sparse matrices with different sizes ({}, {}x{}) cannot be multiplied",
            x.len(),
            self.rows,
            self.columns
        );
        let mut b = Array::new(self.rows);
        for (i, row_map) in self.data.iter().enumerate() {
            let mut sum = 0.0;
            for (&col, &val) in row_map {
                sum += val * x[col];
            }
            b[i] = sum;
        }
        Ok(b)
    }

    /// Sparse matrix product $A B$ (uBLAS `sparse_prod`).
    ///
    /// # Errors
    /// Returns an error if the inner dimensions differ.
    pub fn sparse_prod(&self, other: &Self) -> Result<Self> {
        ql_require!(
            self.columns == other.rows,
            "sparse matrices with different sizes ({}x{}, {}x{}) cannot be multiplied",
            self.rows,
            self.columns,
            other.rows,
            other.columns
        );
        let mut c = Self::new(self.rows, other.columns);
        for (row, a_row) in c.data.iter_mut().zip(&self.data) {
            for (&k, &a) in a_row {
                for (&j, &b) in &other.data[k] {
                    *row.entry(j).or_insert(0.0) += a * b;
                }
            }
        }
        Ok(c)
    }

    /// Entry-wise sum $A + B$.
    ///
    /// # Errors
    /// Returns an error if the shapes differ.
    pub fn sum(&self, other: &Self) -> Result<Self> {
        ql_require!(
            self.rows == other.rows && self.columns == other.columns,
            "sparse matrices with different sizes ({}x{}, {}x{}) cannot be added",
            self.rows,
            self.columns,
            other.rows,
            other.columns
        );
        let mut c = self.clone();
        for (row, b_row) in c.data.iter_mut().zip(&other.data) {
            for (&j, &b) in b_row {
                *row.entry(j).or_insert(0.0) += b;
            }
        }
        Ok(c)
    }

    /// The matrix scaled by `factor`.
    #[must_use]
    pub fn scaled(&self, factor: Real) -> Self {
        let mut c = self.clone();
        for v in c.data.iter_mut().flat_map(BTreeMap::values_mut) {
            *v *= factor;
        }
        c
    }

    /// Diagonal matrix with `diagonal` on its diagonal.
    #[must_use]
    pub fn from_diagonal(diagonal: &Array) -> Self {
        let n = diagonal.len();
        let mut c = Self::new(n, n);
        for (i, &d) in diagonal.iter().enumerate() {
            c.set(i, i, d);
        }
        c
    }

    /// Compresses this matrix into a contiguous Compressed Sparse Row ([`CsrMatrix`])
    /// representation for cache-friendly repeated SpMV (`prod`).
    #[must_use]
    pub fn to_csr(&self) -> CsrMatrix {
        let nnz = self.nnz();
        let mut row_ptr = Vec::with_capacity(self.rows + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        row_ptr.push(0);
        for row_map in &self.data {
            for (&col, &val) in row_map {
                col_idx.push(col);
                values.push(val);
            }
            row_ptr.push(col_idx.len());
        }
        CsrMatrix {
            rows: self.rows,
            columns: self.columns,
            row_ptr,
            col_idx,
            values,
        }
    }
}

/// Compressed Sparse Row (CSR) matrix for cache-friendly repeated matrix-vector products.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: Size,
    columns: Size,
    row_ptr: Vec<Size>,
    col_idx: Vec<Size>,
    values: Vec<Real>,
}

impl CsrMatrix {
    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> Size {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn columns(&self) -> Size {
        self.columns
    }

    /// Matrix-vector product $b = A x$.
    ///
    /// # Errors
    ///
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `x.len() != self.columns()`.
    pub fn prod(&self, x: &Array) -> Result<Array> {
        ql_require!(
            x.len() == self.columns,
            "vectors and sparse matrices with different sizes ({}, {}x{}) cannot be multiplied",
            x.len(),
            self.rows,
            self.columns
        );
        let mut b = Array::new(self.rows);
        self.prod_into(x.as_slice(), b.as_mut_slice())?;
        Ok(b)
    }

    /// Allocation-free matrix-vector product writing $A x$ into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `x.len() != self.columns()`
    /// or `out.len() != self.rows()`.
    pub fn prod_into(&self, x: &[Real], out: &mut [Real]) -> Result<()> {
        ql_require!(
            x.len() == self.columns && out.len() == self.rows,
            "CSR prod_into dimension mismatch ({}x{} with x={}, out={})",
            self.rows,
            self.columns,
            x.len(),
            out.len()
        );
        for (row, dst) in out.iter_mut().enumerate() {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let mut sum = 0.0;
            for (&col, &val) in self.col_idx[start..end]
                .iter()
                .zip(&self.values[start..end])
            {
                sum += val * x[col];
            }
            *dst = sum;
        }
        Ok(())
    }
}

/// Free-function sparse matrix-vector product matching `QuantLib::prod`.
pub fn prod(a: &SparseMatrix, x: &Array) -> Result<Array> {
    a.prod(x)
}

/// Incomplete LU preconditioner with level-of-fill `lfil`,
/// matching `QuantLib::SparseILUPreconditioner`.
#[derive(Debug, Clone)]
pub struct SparseIluPreconditioner {
    l: SparseMatrix,
    u: SparseMatrix,
    l_bands: Vec<Size>,
    u_bands: Vec<Size>,
}

/// QuantLib-style alias for [`SparseIluPreconditioner`].
pub type SparseILUPreconditioner = SparseIluPreconditioner;

impl SparseIluPreconditioner {
    /// Constructs the ILU(`lfil`) factorization of a square sparse matrix `a`.
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    pub fn new(a: &SparseMatrix, lfil: usize) -> Result<Self> {
        ql_require!(
            a.rows() == a.columns(),
            "sparse ILU preconditioner works only with square matrices"
        );

        let n = a.rows();
        let mut l = SparseMatrix::new(n, n);
        let mut u = SparseMatrix::new(n, n);
        for i in 0..n {
            l.set(i, i, 1.0);
        }

        let mut l_band_set = BTreeSet::new();
        let mut u_band_set = BTreeSet::new();
        let mut levs: Vec<BTreeMap<Size, usize>> = vec![BTreeMap::new(); n];
        let lfilp = lfil + 1;

        for ii in 0..n {
            let mut w = vec![0.0; n];
            for (col, val) in a.iter_row(ii) {
                w[col] = val;
            }

            let mut levii = vec![0usize; n];
            for i in 0..n {
                if w[i] > QL_EPSILON || w[i] < -QL_EPSILON {
                    levii[i] = 1;
                }
            }

            let mut next_search = 0usize;
            while next_search < ii {
                let mut found = None;
                for (k, &lev) in levii.iter().enumerate().skip(next_search) {
                    if lev != 0 {
                        found = Some(k);
                        break;
                    }
                }
                let Some(jj) = found else {
                    break;
                };
                if jj >= ii {
                    break;
                }
                next_search = jj + 1;

                let jlev = levii[jj];
                if jlev <= lfilp {
                    let mut non_zeros = Vec::with_capacity(u_band_set.len() + 1);
                    let mut non_zero_entries = Vec::with_capacity(u_band_set.len() + 1);

                    let diag_entry = u.get(jj, jj);
                    if diag_entry > QL_EPSILON || diag_entry < -QL_EPSILON {
                        non_zeros.push(jj);
                        non_zero_entries.push(diag_entry);
                    }
                    for &band in &u_band_set {
                        let col = jj + band;
                        if col < n {
                            let entry = u.get(jj, col);
                            if entry > QL_EPSILON || entry < -QL_EPSILON {
                                non_zeros.push(col);
                                non_zero_entries.push(entry);
                            }
                        }
                    }

                    let mut fact = w[jj];
                    if !non_zero_entries.is_empty() {
                        fact /= non_zero_entries[0];
                    }

                    for (&j, &entry) in non_zeros.iter().zip(non_zero_entries.iter()) {
                        let temp = levs[jj].get(&j).copied().unwrap_or(0) + jlev;
                        if levii[j] == 0 {
                            if temp <= lfilp {
                                w[j] = -fact * entry;
                                levii[j] = temp;
                            }
                        } else {
                            w[j] -= fact * entry;
                            levii[j] = levii[j].min(temp);
                        }
                    }
                    w[jj] = fact;
                }
            }

            for j in 0..n {
                let entry = w[j];
                if entry > QL_EPSILON || entry < -QL_EPSILON {
                    if j < ii {
                        l.set(ii, j, entry);
                        l_band_set.insert(ii - j);
                    } else {
                        u.set(ii, j, entry);
                        levs[ii].insert(j, levii[j]);
                        if j > ii {
                            u_band_set.insert(j - ii);
                        }
                    }
                }
            }
        }

        Ok(Self {
            l,
            u,
            l_bands: l_band_set.into_iter().collect(),
            u_bands: u_band_set.into_iter().collect(),
        })
    }

    /// Lower-triangular ILU factor $L$.
    pub fn l(&self) -> &SparseMatrix {
        &self.l
    }

    /// Upper-triangular ILU factor $U$.
    pub fn u(&self) -> &SparseMatrix {
        &self.u
    }

    /// Applies the preconditioner $(L U)^{-1} b$.
    pub fn apply(&self, b: &Array) -> Array {
        self.backward_solve(&self.forward_solve(b))
    }

    fn forward_solve(&self, b: &Array) -> Array {
        let n = b.len();
        let mut y = Array::new(n);
        if n == 0 {
            return y;
        }
        y[0] = b[0] / self.l.get(0, 0);
        for i in 1..n {
            let l_ii = self.l.get(i, i);
            y[i] = b[i] / l_ii;
            for &band in self.l_bands.iter().rev() {
                if band <= i {
                    let k = i - band;
                    y[i] -= self.l.get(i, k) * y[k] / l_ii;
                }
            }
        }
        y
    }

    fn backward_solve(&self, y: &Array) -> Array {
        let n = y.len();
        let mut x = Array::new(n);
        if n == 0 {
            return x;
        }
        x[n - 1] = y[n - 1] / self.u.get(n - 1, n - 1);
        for i in (0..(n - 1)).rev() {
            let u_ii = self.u.get(i, i);
            x[i] = y[i] / u_ii;
            for &band in &self.u_bands {
                let col = i + band;
                if col >= n {
                    break;
                }
                x[i] -= self.u.get(i, col) * x[col] / u_ii;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_matrix_and_ilu() {
        let mut m = SparseMatrix::new(3, 3);
        m.set(0, 0, 4.0);
        m.set(0, 1, 1.0);
        m.set(1, 0, 1.0);
        m.set(1, 1, 4.0);
        m.set(1, 2, 1.0);
        m.set(2, 1, 1.0);
        m.set(2, 2, 4.0);

        let b = Array::from_slice(&[5.0, 6.0, 5.0]);
        let ilu = SparseIluPreconditioner::new(&m, 1).unwrap();
        let x = ilu.apply(&b);
        let ax = prod(&m, &x).unwrap();
        assert!((ax - b).norm2() < 1e-12);
    }
}
