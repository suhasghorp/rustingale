//! Cholesky decomposition and solver matching `ql/math/matrixutilities/choleskydecomposition.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{Result, close_enough, ql_require};

/// Decomposition mode controlling strictness on the diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CholeskyMode {
    /// Requires the input matrix to be strictly positive definite.
    #[default]
    Strict,
    /// Allows positive semi-definite matrices by clamping zero/negative pivots to `0.0`.
    Flexible,
}

/// Computes the Cholesky decomposition $S = L L^T$ of a real symmetric positive-definite
/// (or positive semi-definite when `mode == CholeskyMode::Flexible`) matrix.
///
/// Returns the lower triangular matrix $L$.
///
/// # Errors
///
/// Returns an error if `s` is not square, or if `mode == CholeskyMode::Strict` and `s` is not
/// positive definite.
pub fn cholesky_decomposition_with(s: &Matrix, mode: CholeskyMode) -> Result<Matrix> {
    let size = s.rows();
    ql_require!(
        size == s.columns(),
        "input matrix is not a square matrix ({}x{})",
        size,
        s.columns()
    );

    let flexible = mode == CholeskyMode::Flexible;
    // Column-major flat buffer so inner column updates operate on contiguous slices.
    let mut buf = vec![0.0; size * size];
    for i in 0..size {
        let col_i_start = i * size;
        for j in i..size {
            buf[col_i_start + j] = s[(i, j)];
        }
        for k in 0..i {
            let col_k_start = k * size;
            let l_ik = buf[col_k_start + i];
            let (left, right) = buf.split_at_mut(col_i_start);
            let col_k = &left[col_k_start + i..col_k_start + size];
            let col_i = &mut right[i..size];
            for (dst, &src) in col_i.iter_mut().zip(col_k) {
                *dst -= l_ik * src;
            }
        }
        let diag = buf[col_i_start + i];
        ql_require!(
            flexible || diag > 0.0,
            "input matrix is not positive definite"
        );
        // To handle positive semi-definite matrices take the
        // square root of sum if positive, else zero.
        let l_ii = diag.max(0.0).sqrt();
        buf[col_i_start + i] = l_ii;
        if close_enough(l_ii, 0.0) {
            buf[col_i_start + i + 1..col_i_start + size].fill(0.0);
        } else {
            for dst in &mut buf[col_i_start + i + 1..col_i_start + size] {
                *dst /= l_ii;
            }
        }
    }
    Ok(Matrix::from_column_slice(size, size, &buf))
}

/// Computes the Cholesky decomposition $S = L L^T$ of a real symmetric positive-definite
/// (or positive semi-definite when `flexible` is `true`) matrix.
///
/// Returns the lower triangular matrix $L$.
///
/// # Errors
///
/// Returns an error if `s` is not square, or if `flexible` is `false` and `s` is not
/// positive definite.
pub fn cholesky_decomposition(s: &Matrix, flexible: bool) -> Result<Matrix> {
    let mode = if flexible {
        CholeskyMode::Flexible
    } else {
        CholeskyMode::Strict
    };
    cholesky_decomposition_with(s, mode)
}

/// Solves the linear system $L L^T x = b$ given the lower-triangular Cholesky factor $L$
/// and right-hand side vector $b$.
pub fn cholesky_solve_for(l: &Matrix, b: &Array) -> Result<Array> {
    let n = b.len();
    ql_require!(
        l.columns() == n && l.rows() == n,
        "size of input matrix ({}x{}) and vector ({n}) does not match",
        l.rows(),
        l.columns()
    );

    let mut x = Array::new(n);
    for i in 0..n {
        let mut sum = -b[i];
        for k in 0..i {
            sum += l[(i, k)] * x[k];
        }
        x[i] = -sum / l[(i, i)];
    }

    for i in (0..n).rev() {
        let mut sum = -x[i];
        for k in (i + 1)..n {
            sum += l[(k, i)] * x[k];
        }
        x[i] = -sum / l[(i, i)];
    }

    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustingale_core::QL_EPSILON;

    #[test]
    fn test_cholesky_basic_and_solve() {
        let m = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.4, 0.7, 0.4, 1.0]);
        let l = cholesky_decomposition(&m, false).unwrap();
        let prod = &l * l.transpose();
        assert!((&prod - &m).frobenius_norm() < 1e-14);

        let b = Array::from_slice(&[1.0, 2.0, 3.0]);
        let x = cholesky_solve_for(&l, &b).unwrap();
        let diff = (&m * &x) - &b;
        assert!(diff.norm2() < 100.0 * QL_EPSILON);
    }

    #[test]
    fn test_cholesky_non_pd_error() {
        let m = Matrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]);
        assert!(cholesky_decomposition(&m, false).is_err());
    }

    #[test]
    fn test_cholesky_flexible_psd() {
        let mut rho = Matrix::zeros(4, 4);
        rho[(0, 0)] = 1.0;
        rho[(1, 1)] = 1.0;
        rho[(0, 1)] = 0.9;
        rho[(1, 0)] = 0.9;
        let l = cholesky_decomposition(&rho, true).unwrap();
        let prod = &l * l.transpose();
        assert!((&prod - &rho).frobenius_norm() < 100.0 * QL_EPSILON);
    }
}
