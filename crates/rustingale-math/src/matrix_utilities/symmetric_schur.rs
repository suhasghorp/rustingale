//! Symmetric threshold Jacobi eigendecomposition matching
//! `ql/math/matrixutilities/symmetricschurdecomposition.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{QlError, Real, Result, Size, ql_require};

/// Symmetric threshold Jacobi algorithm for eigenvalues and eigenvectors of a real
/// symmetric matrix $S = U D U^T$, matching `QuantLib::SymmetricSchurDecomposition`.
///
/// Eigenvalues are returned in descending order, and each eigenvector (column of
/// [`eigenvectors`](Self::eigenvectors)) is normalized so its first element is non-negative.
#[derive(Debug, Clone)]
pub struct SymmetricSchurDecomposition {
    diagonal: Array,
    eigenvectors: Matrix,
}

impl SymmetricSchurDecomposition {
    /// Computes the symmetric Schur decomposition of a real symmetric matrix `s`.
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    pub fn new(s: &Matrix) -> Result<Self> {
        ql_require!(s.rows() > 0 && s.columns() > 0, "null matrix given");
        ql_require!(s.rows() == s.columns(), "input matrix must be square");

        let size = s.rows();
        let mut diagonal = Array::new(size);
        let mut eigenvectors = Matrix::zeros(size, size);
        for q in 0..size {
            diagonal[q] = s[(q, q)];
            eigenvectors[(q, q)] = 1.0;
        }
        let mut ss = s.clone();

        let mut tmp_diag: Vec<Real> = diagonal.as_slice().to_vec();
        let mut tmp_accumulate = vec![0.0; size];
        let eps_prec = 1e-15;
        let max_iterations: Size = 100;
        let mut ite: Size = 1;
        let mut keep_looping = true;

        loop {
            let mut sum = 0.0;
            for a in 0..(size.saturating_sub(1)) {
                for b in (a + 1)..size {
                    sum += ss[(a, b)].abs();
                }
            }

            if sum == 0.0 {
                keep_looping = false;
            } else {
                let threshold = if ite < 5 {
                    0.2 * sum / ((size * size) as Real)
                } else {
                    0.0
                };

                for j in 0..(size - 1) {
                    for k in (j + 1)..size {
                        let smll = ss[(j, k)].abs();
                        if ite > 5
                            && smll < eps_prec * diagonal[j].abs()
                            && smll < eps_prec * diagonal[k].abs()
                        {
                            ss[(j, k)] = 0.0;
                        } else if ss[(j, k)].abs() > threshold {
                            let mut heig = diagonal[k] - diagonal[j];
                            let tang = if smll < eps_prec * heig.abs() {
                                ss[(j, k)] / heig
                            } else {
                                let beta = 0.5 * heig / ss[(j, k)];
                                let mut t = 1.0 / (beta.abs() + (1.0 + beta * beta).sqrt());
                                if beta < 0.0 {
                                    t = -t;
                                }
                                t
                            };
                            let cosin = 1.0 / (1.0 + tang * tang).sqrt();
                            let sine = tang * cosin;
                            let rho = sine / (1.0 + cosin);
                            heig = tang * ss[(j, k)];
                            tmp_accumulate[j] -= heig;
                            tmp_accumulate[k] += heig;
                            diagonal[j] -= heig;
                            diagonal[k] += heig;
                            ss[(j, k)] = 0.0;

                            for l in 0..j {
                                Self::jacobi_rotate(&mut ss, rho, sine, l, j, l, k);
                            }
                            for l in (j + 1)..k {
                                Self::jacobi_rotate(&mut ss, rho, sine, j, l, l, k);
                            }
                            for l in (k + 1)..size {
                                Self::jacobi_rotate(&mut ss, rho, sine, j, l, k, l);
                            }
                            for l in 0..size {
                                Self::jacobi_rotate(&mut eigenvectors, rho, sine, l, j, l, k);
                            }
                        }
                    }
                }
                for k in 0..size {
                    tmp_diag[k] += tmp_accumulate[k];
                    diagonal[k] = tmp_diag[k];
                    tmp_accumulate[k] = 0.0;
                }
            }

            ite += 1;
            if ite > max_iterations || !keep_looping {
                break;
            }
        }

        if ite > max_iterations {
            return Err(QlError::NotConverged(format!(
                "Too many iterations ({max_iterations}) reached in SymmetricSchurDecomposition"
            )));
        }

        // Sort (eigenvalue, eigenvector) pairs in descending order.
        let mut temp: Vec<(Real, Vec<Real>)> = (0..size)
            .map(|col| {
                let vec: Vec<Real> = (0..size).map(|row| eigenvectors[(row, col)]).collect();
                (diagonal[col], vec)
            })
            .collect();
        temp.sort_by(|a, b| b.0.total_cmp(&a.0));

        let max_ev = temp[0].0;
        for (col, (ev, evec)) in temp.iter().enumerate() {
            diagonal[col] = if max_ev == 0.0 || (ev / max_ev).abs() < 1e-16 {
                0.0
            } else {
                *ev
            };
            let sign = if evec[0] < 0.0 { -1.0 } else { 1.0 };
            for (row, &val) in evec.iter().enumerate() {
                eigenvectors[(row, col)] = sign * val;
            }
        }

        Ok(Self {
            diagonal,
            eigenvectors,
        })
    }

    /// Returns the eigenvalues in descending order.
    pub fn eigenvalues(&self) -> &Array {
        &self.diagonal
    }

    /// Returns the orthogonal matrix whose columns are the normalized eigenvectors.
    pub fn eigenvectors(&self) -> &Matrix {
        &self.eigenvectors
    }

    /// Performs a Jacobi (Givens) rotation on two entries of `m`.
    #[inline]
    fn jacobi_rotate(m: &mut Matrix, rot: Real, dil: Real, j1: Size, k1: Size, j2: Size, k2: Size) {
        let x1 = m[(j1, k1)];
        let x2 = m[(j2, k2)];
        m[(j1, k1)] = x1 - dil * (x2 + x1 * rot);
        m[(j2, k2)] = x2 + dil * (x1 - x2 * rot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetric_schur_basic() {
        let m = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.4, 0.7, 0.4, 1.0]);
        let dec = SymmetricSchurDecomposition::new(&m).unwrap();
        let ev = dec.eigenvalues();
        let vecs = dec.eigenvectors();
        for i in 0..3 {
            let v = vecs.column(i);
            let a = &m * &v;
            let b = &v * ev[i];
            assert!((a - b).norm2() < 1e-14);
        }
        assert!(ev[0] > ev[1] && ev[1] > ev[2]);
        let prod = vecs * vecs.transpose();
        assert!((&prod - &Matrix::identity(3)).frobenius_norm() < 1e-14);
    }
}
