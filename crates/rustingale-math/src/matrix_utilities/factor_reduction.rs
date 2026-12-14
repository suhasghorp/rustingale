//! Single-factor correlation matrix reduction matching
//! `ql/math/matrixutilities/factorreduction.{hpp,cpp}`.

use crate::matrix::Matrix;
use crate::matrix_utilities::symmetric_schur::SymmetricSchurDecomposition;
use rustingale_core::{QlError, Real, Result, Size, ql_require};

/// Iteratively reduces a symmetric correlation matrix to a single-factor dependence vector
/// by minimizing residuals (Harman, *Modern Factor Analysis*, Ch. 9),
/// matching `QuantLib::factorReduction`.
pub fn factor_reduction(mut mtrx: Matrix, max_iters: Size) -> Result<Vec<Real>> {
    const TOLERANCE: Real = 1.0e-6;

    ql_require!(
        mtrx.rows() == mtrx.columns(),
        "input matrix is not square ({}x{})",
        mtrx.rows(),
        mtrx.columns()
    );

    let n = mtrx.columns();
    ql_require!(n >= 2, "matrix dimension must be at least 2");

    // Initial guess value.
    let mut previous_correls = vec![0.0; n];
    for (i_col, prev) in previous_correls.iter_mut().enumerate() {
        let mut sum_sq = 0.0;
        for i_row in 0..n {
            sum_sq += mtrx[(i_row, i_col)] * mtrx[(i_row, i_col)];
        }
        *prev = ((sum_sq - 1.0) / ((n - 1) as Real)).sqrt();
    }

    let mut iteration: Size = 0;
    loop {
        for (i_col, &val) in previous_correls.iter().enumerate() {
            mtrx[(i_col, i_col)] = val;
        }
        let ss_dec = SymmetricSchurDecomposition::new(&mtrx)?;
        let eigen_vals = ss_dec.eigenvalues();
        let mut i_max = 0;
        let mut max_eval = eigen_vals[0];
        for i in 1..n {
            if eigen_vals[i] > max_eval {
                max_eval = eigen_vals[i];
                i_max = i;
            }
        }

        let mut new_correls = Vec::with_capacity(n);
        let mut max_distance: Real = 0.0;
        for (i_col, &prev) in previous_correls.iter().enumerate() {
            let this_correl = mtrx[(i_max, i_col)];
            new_correls.push(this_correl);
            let dist = (this_correl - prev).abs() / prev;
            if dist > max_distance {
                max_distance = dist;
            }
        }
        previous_correls = new_correls;

        if max_distance <= TOLERANCE {
            break;
        }
        iteration += 1;
        if iteration > max_iters {
            break;
        }
    }

    if iteration >= max_iters {
        return Err(QlError::NotConverged(format!(
            "convergence not reached after {iteration} iterations"
        )));
    }

    Ok(previous_correls)
}
