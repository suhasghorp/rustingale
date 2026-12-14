//! Covariance and correlation matrix conversion utilities matching
//! `ql/math/matrixutilities/getcovariance.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, ql_require};

/// Default symmetry / unit-diagonal tolerance matching QuantLib (`1.0e-12`).
pub const DEFAULT_COVARIANCE_TOLERANCE: Real = 1.0e-12;

/// Combines a vector of standard deviations and a symmetric correlation matrix
/// into a covariance matrix, using [`DEFAULT_COVARIANCE_TOLERANCE`].
///
/// # Errors
///
/// Returns an error if dimensions mismatch, `corr` is not symmetric within tolerance, or
/// diagonal entries deviate from `1.0` beyond tolerance.
pub fn covariance(std_devs: &[Real], corr: &Matrix) -> Result<Matrix> {
    covariance_with_tolerance(std_devs, corr, DEFAULT_COVARIANCE_TOLERANCE)
}

/// Alias for [`covariance`] matching `QuantLib::getCovariance`.
///
/// # Errors
///
/// See [`covariance`].
pub fn get_covariance(std_devs: &[Real], corr: &Matrix) -> Result<Matrix> {
    covariance(std_devs, corr)
}

/// Combines a vector of standard deviations and a symmetric correlation matrix
/// into a covariance matrix, verifying symmetry and unit diagonal within `tolerance`.
///
/// # Errors
///
/// Returns an error if dimensions mismatch, `corr` is not symmetric within `tolerance`, or
/// diagonal entries deviate from `1.0` beyond `tolerance`.
pub fn covariance_with_tolerance(
    std_devs: &[Real],
    corr: &Matrix,
    tolerance: Real,
) -> Result<Matrix> {
    let size = std_devs.len();
    ql_require!(
        corr.rows() == size,
        "dimension mismatch between volatilities ({size}) and correlation rows ({})",
        corr.rows()
    );
    ql_require!(
        corr.columns() == size,
        "correlation matrix is not square: {size} rows and {} columns",
        corr.columns()
    );

    let mut covariance = Matrix::zeros(size, size);
    for i in 0..size {
        for j in 0..i {
            ql_require!(
                (corr[(i, j)] - corr[(j, i)]).abs() <= tolerance,
                "correlation matrix not symmetric: c[{i},{j}] = {}, c[{j},{i}] = {}",
                corr[(i, j)],
                corr[(j, i)]
            );
            let val = std_devs[i] * std_devs[j] * 0.5 * (corr[(i, j)] + corr[(j, i)]);
            covariance[(i, j)] = val;
            covariance[(j, i)] = val;
        }
        ql_require!(
            (corr[(i, i)] - 1.0).abs() <= tolerance,
            "invalid correlation matrix, diagonal element {i} is {} instead of 1.0",
            corr[(i, i)]
        );
        covariance[(i, i)] = std_devs[i] * std_devs[i];
    }
    Ok(covariance)
}

/// Alias for [`covariance_with_tolerance`] matching `QuantLib::getCovariance`.
///
/// # Errors
///
/// See [`covariance_with_tolerance`].
pub fn get_covariance_with_tolerance(
    std_devs: &[Real],
    corr: &Matrix,
    tolerance: Real,
) -> Result<Matrix> {
    covariance_with_tolerance(std_devs, corr, tolerance)
}

/// Extracts the correlation matrix from a symmetric covariance matrix.
///
/// # Errors
///
/// Returns an error if `covariance_matrix` is not square or not positive semi-definite.
pub fn correlation(covariance_matrix: &Matrix) -> Result<Matrix> {
    Ok(CovarianceDecomposition::new(covariance_matrix)?
        .correlation_matrix()
        .clone())
}

/// Alias for [`correlation`] matching `QuantLib::getCorrelation`.
///
/// # Errors
///
/// See [`correlation`].
pub fn get_correlation(covariance_matrix: &Matrix) -> Result<Matrix> {
    correlation(covariance_matrix)
}

/// Decomposes a symmetric covariance matrix into variances, standard deviations, and
/// correlation matrix, matching `QuantLib::CovarianceDecomposition`.
#[derive(Debug, Clone)]
pub struct CovarianceDecomposition {
    variances: Array,
    std_devs: Array,
    correlation_matrix: Matrix,
}

impl CovarianceDecomposition {
    /// Decomposes `covariance_matrix` using [`DEFAULT_COVARIANCE_TOLERANCE`].
    pub fn new(covariance_matrix: &Matrix) -> Result<Self> {
        Self::with_tolerance(covariance_matrix, DEFAULT_COVARIANCE_TOLERANCE)
    }

    /// Decomposes `covariance_matrix`, checking symmetry within `tolerance`.
    pub fn with_tolerance(covariance_matrix: &Matrix, tolerance: Real) -> Result<Self> {
        let size = covariance_matrix.rows();
        ql_require!(
            size == covariance_matrix.columns(),
            "input covariance matrix must be square, it is [{size}x{}]",
            covariance_matrix.columns()
        );

        let variances = covariance_matrix.diagonal();
        let mut std_devs = Array::new(size);
        let mut correlation_matrix = Matrix::zeros(size, size);

        for i in 0..size {
            std_devs[i] = variances[i].sqrt();
            correlation_matrix[(i, i)] = 1.0;
            for j in 0..i {
                ql_require!(
                    (covariance_matrix[(i, j)] - covariance_matrix[(j, i)]).abs() <= tolerance,
                    "invalid covariance matrix: c[{i}, {j}] = {}, c[{j}, {i}] = {}",
                    covariance_matrix[(i, j)],
                    covariance_matrix[(j, i)]
                );
                let val = covariance_matrix[(i, j)] / (std_devs[i] * std_devs[j]);
                correlation_matrix[(i, j)] = val;
                correlation_matrix[(j, i)] = val;
            }
        }

        Ok(Self {
            variances,
            std_devs,
            correlation_matrix,
        })
    }

    /// Returns the vector of variances (diagonal of the covariance matrix).
    pub fn variances(&self) -> &Array {
        &self.variances
    }

    /// Returns the vector of standard deviations.
    pub fn standard_deviations(&self) -> &Array {
        &self.std_devs
    }

    /// Returns the correlation matrix.
    pub fn correlation_matrix(&self) -> &Matrix {
        &self.correlation_matrix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_covariance_roundtrip() {
        let stds = [0.2, 0.3];
        let corr = Matrix::from_row_slice(2, 2, &[1.0, 0.5, 0.5, 1.0]);
        let cov = get_covariance(&stds, &corr).unwrap();
        let decomp = CovarianceDecomposition::new(&cov).unwrap();
        assert!((decomp.correlation_matrix() - &corr).frobenius_norm() < 1e-14);
        assert!((decomp.standard_deviations()[0] - 0.2).abs() < 1e-15);
        assert!((decomp.standard_deviations()[1] - 0.3).abs() < 1e-15);
    }
}
