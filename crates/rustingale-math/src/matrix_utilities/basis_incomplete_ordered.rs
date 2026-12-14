//! Incremental Gram-Schmidt basis builder and orthogonal projections matching
//! `ql/math/matrixutilities/basisincompleteordered.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Incrementally builds an ordered orthonormal basis in $\mathbb{R}^d$ via Gram-Schmidt,
/// matching `QuantLib::BasisIncompleteOrdered`.
#[derive(Debug, Clone)]
pub struct BasisIncompleteOrdered {
    current_basis: Vec<Array>,
    euclidean_dimension: Size,
}

impl BasisIncompleteOrdered {
    /// Creates an empty orthonormal basis builder in `euclidean_dimension`-dimensional space.
    pub fn new(euclidean_dimension: Size) -> Self {
        Self {
            current_basis: Vec::new(),
            euclidean_dimension,
        }
    }

    /// Attempts to add `new_vector` to the orthonormal basis.
    ///
    /// Returns `Ok(true)` if the vector was linearly independent (and added),
    /// or `Ok(false)` if it was linearly dependent or the basis is already complete.
    pub fn add_vector(&mut self, new_vector: &Array) -> Result<bool> {
        ql_require!(
            new_vector.len() == self.euclidean_dimension,
            "missized vector passed to BasisIncompleteOrdered::add_vector"
        );

        if self.current_basis.len() == self.euclidean_dimension {
            return Ok(false);
        }

        let mut v = new_vector.clone();
        for basis_vec in &self.current_basis {
            let inner_prod = dot_product(&v, basis_vec);
            for k in 0..self.euclidean_dimension {
                v[k] -= inner_prod * basis_vec[k];
            }
        }

        let norm = v.norm2();
        if norm < 1e-12 {
            return Ok(false);
        }

        v /= norm;
        self.current_basis.push(v);
        Ok(true)
    }

    /// Number of basis vectors currently stored.
    pub fn basis_size(&self) -> Size {
        self.current_basis.len()
    }

    /// Ambient Euclidean dimension.
    pub fn euclidean_dimension(&self) -> Size {
        self.euclidean_dimension
    }

    /// Returns the current orthonormal basis vectors as the rows of a matrix.
    pub fn get_basis_as_rows_in_matrix(&self) -> Matrix {
        let rows = self.current_basis.len();
        let cols = self.euclidean_dimension;
        Matrix::from_fn(rows, cols, |i, j| self.current_basis[i][j])
    }
}

fn row_norm_squared(v: &Matrix, row: Size) -> Real {
    let mut x = 0.0;
    for i in 0..v.columns() {
        x += v[(row, i)] * v[(row, i)];
    }
    x
}

fn row_norm(v: &Matrix, row: Size) -> Real {
    row_norm_squared(v, row).sqrt()
}

fn row_inner_product(v: &Matrix, row1: Size, w: &Matrix, row2: Size) -> Real {
    let mut x = 0.0;
    for i in 0..v.columns() {
        x += v[(row1, i)] * w[(row2, i)];
    }
    x
}

/// Given a collection of row vectors $w_i$, computes vectors $x_i$ such that
/// $x_i \perp w_j$ for $i \ne j$ and $\langle x_i, w_i \rangle = \langle w_i, w_i \rangle$,
/// matching `QuantLib::OrthogonalProjections`.
#[derive(Debug, Clone)]
#[expect(clippy::struct_field_names, reason = "mirrors QuantLib member names")]
pub struct OrthogonalProjections {
    valid_vectors: Vec<bool>,
    projected_vectors: Vec<Vec<Real>>,
    number_valid_vectors: Size,
}

impl OrthogonalProjections {
    /// Computes orthogonal projections for each row of `original_vectors`.
    pub fn new(original_vectors: &Matrix, multiplier_cutoff: Real, tolerance: Real) -> Self {
        let number_vectors = original_vectors.rows();
        let dimension = original_vectors.columns();

        let mut valid_vectors = vec![true; number_vectors];
        let mut projected_vectors = Vec::with_capacity(number_vectors);
        let mut ortho_normalized = Matrix::zeros(number_vectors, dimension);
        let mut current_vector = vec![0.0; dimension];

        for j in 0..number_vectors {
            if valid_vectors[j] {
                // Build an orthonormal basis for all valid vectors except j.
                for k in 0..number_vectors {
                    for m in 0..dimension {
                        ortho_normalized[(k, m)] = original_vectors[(k, m)];
                    }

                    if k != j && valid_vectors[k] {
                        for l in 0..k {
                            if valid_vectors[l] && l != j {
                                let dp =
                                    row_inner_product(&ortho_normalized, k, &ortho_normalized, l);
                                for n in 0..dimension {
                                    ortho_normalized[(k, n)] -= dp * ortho_normalized[(l, n)];
                                }
                            }
                        }

                        let norm_before = row_norm(&ortho_normalized, k);
                        if norm_before < tolerance {
                            valid_vectors[k] = false;
                        } else {
                            let recip = 1.0 / norm_before;
                            for m in 0..dimension {
                                ortho_normalized[(k, m)] *= recip;
                            }
                        }
                    }
                }

                let prev_norm_sq = row_norm_squared(original_vectors, j);

                for r in 0..number_vectors {
                    if valid_vectors[r] && r != j {
                        let dp = row_inner_product(&ortho_normalized, j, &ortho_normalized, r);
                        for s in 0..dimension {
                            ortho_normalized[(j, s)] -= dp * ortho_normalized[(r, s)];
                        }
                    }
                }

                let proj_on_orig = row_inner_product(original_vectors, j, &ortho_normalized, j);
                let size_multiplier = prev_norm_sq / proj_on_orig;

                if size_multiplier.abs() < multiplier_cutoff {
                    for (t, val) in current_vector.iter_mut().enumerate() {
                        *val = ortho_normalized[(j, t)] * size_multiplier;
                    }
                } else {
                    valid_vectors[j] = false;
                }
            }

            projected_vectors.push(current_vector.clone());
        }

        let number_valid_vectors = valid_vectors.iter().filter(|&&v| v).count();

        Self {
            valid_vectors,
            projected_vectors,
            number_valid_vectors,
        }
    }

    /// Flags indicating which input vectors produced a valid orthogonal projection.
    pub fn valid_vectors(&self) -> &[bool] {
        &self.valid_vectors
    }

    /// Returns the projected vector at `index`.
    pub fn get_vector(&self, index: Size) -> &[Real] {
        &self.projected_vectors[index]
    }

    /// Returns the number of valid projected vectors.
    pub fn number_valid_vectors(&self) -> Size {
        self.number_valid_vectors
    }
}

/// Convenience helper constructing an [`OrthogonalProjections`] object.
pub fn orthogonal_project(
    original_vectors: &Matrix,
    multiplier_cutoff: Real,
    tolerance: Real,
) -> OrthogonalProjections {
    OrthogonalProjections::new(original_vectors, multiplier_cutoff, tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basis_incomplete_ordered() {
        let mut basis = BasisIncompleteOrdered::new(3);
        assert!(
            basis
                .add_vector(&Array::from_slice(&[1.0, 1.0, 0.0]))
                .unwrap()
        );
        assert!(
            basis
                .add_vector(&Array::from_slice(&[0.0, 1.0, 1.0]))
                .unwrap()
        );
        assert!(
            !basis
                .add_vector(&Array::from_slice(&[1.0, 2.0, 1.0]))
                .unwrap()
        );
        assert_eq!(basis.basis_size(), 2);
        let mat = basis.get_basis_as_rows_in_matrix();
        let prod = &mat * mat.transpose();
        assert!((&prod - &Matrix::identity(2)).frobenius_norm() < 1e-12);
    }
}
