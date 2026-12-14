//! Triangular Angles Parametrized (TAP) correlation matrices matching
//! `ql/math/matrixutilities/tapcorrelations.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};
use std::f64::consts::FRAC_PI_2;

/// Returns the Triangular Angles Parametrized correlation matrix factor (Rapisarda, Brigo,
/// Mercurio, eq. 24), matching `QuantLib::triangularAnglesParametrization`.
pub fn triangular_angles_parametrization(
    angles: &Array,
    matrix_size: Size,
    rank: Size,
) -> Result<Matrix> {
    ql_require!(
        rank >= 1 && (rank - 1) * (2 * matrix_size - rank) == 2 * angles.len(),
        "(rank - 1) * (2 * matrix_size - rank) == 2 * angles.len() violated"
    );

    let mut m = Matrix::zeros(matrix_size, matrix_size);
    if matrix_size == 0 {
        return Ok(m);
    }

    m[(0, 0)] = 1.0;

    let mut k = 0;
    for i in 1..matrix_size {
        let mut sin_product = 1.0;
        let bound = i.min(rank - 1);
        for j in 0..bound {
            m[(i, j)] = angles[k].cos() * sin_product;
            sin_product *= angles[k].sin();
            k += 1;
        }
        m[(i, bound)] = sin_product;
    }
    Ok(m)
}

/// Returns the LMM Triangular Angles Parametrized correlation matrix factor,
/// matching `QuantLib::lmmTriangularAnglesParametrization`.
pub fn lmm_triangular_angles_parametrization(
    angles: &Array,
    matrix_size: Size,
    _rank: Size,
) -> Matrix {
    let mut m = Matrix::zeros(matrix_size, matrix_size);
    for i in 0..matrix_size {
        let (cos_phi, sin_phi) = if i > 0 {
            (angles[i - 1].cos(), angles[i - 1].sin())
        } else {
            (1.0, 0.0)
        };
        for j in 0..i {
            m[(i, j)] = sin_phi * m[(i - 1, j)];
        }
        m[(i, i)] = cos_phi;
    }
    m
}

/// Unconstrained version of [`triangular_angles_parametrization`] using
/// $\theta_i = \frac{\pi}{2} - \arctan(x_i)$.
pub fn triangular_angles_parametrization_unconstrained(
    x: &Array,
    matrix_size: Size,
    rank: Size,
) -> Result<Matrix> {
    let angles = x.map(|xi| FRAC_PI_2 - xi.atan());
    triangular_angles_parametrization(&angles, matrix_size, rank)
}

/// Unconstrained version of [`lmm_triangular_angles_parametrization`] using
/// $\theta_i = \frac{\pi}{2} - \arctan(x_i)$.
pub fn lmm_triangular_angles_parametrization_unconstrained(
    x: &Array,
    matrix_size: Size,
    rank: Size,
) -> Matrix {
    let angles = x.map(|xi| FRAC_PI_2 - xi.atan());
    lmm_triangular_angles_parametrization(&angles, matrix_size, rank)
}

/// Returns the rank-3 Triangular Angles Parametrized correlation matrix factor
/// (Rapisarda, Brigo, Mercurio, eq. 32).
pub fn triangular_angles_parametrization_rank_three(
    alpha: Real,
    t0: Real,
    epsilon: Real,
    matrix_size: Size,
) -> Matrix {
    let mut m = Matrix::zeros(matrix_size, 3);
    for i in 0..matrix_size {
        let t = t0 * (1.0 - (epsilon * (i as Real)).exp());
        let phi = (alpha * t).atan();
        m[(i, 0)] = t.cos() * phi.cos();
        m[(i, 1)] = t.sin() * phi.cos();
        m[(i, 2)] = -phi.sin();
    }
    m
}

/// Vectorial wrapper around [`triangular_angles_parametrization_rank_three`] taking a 3-element
/// parameter array `[alpha, t0, epsilon]`.
pub fn triangular_angles_parametrization_rank_three_vectorial(
    parameters: &Array,
    nb_rows: Size,
) -> Result<Matrix> {
    ql_require!(
        parameters.len() == 3,
        "the parameter array must contain exactly 3 values"
    );
    Ok(triangular_angles_parametrization_rank_three(
        parameters[0],
        parameters[1],
        parameters[2],
        nb_rows,
    ))
}

/// Frobenius-norm cost function matching `QuantLib::FrobeniusCostFunction`.
pub struct FrobeniusCostFunction<F> {
    target: Matrix,
    f: F,
    matrix_size: Size,
    rank: Size,
}

impl<F> std::fmt::Debug for FrobeniusCostFunction<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrobeniusCostFunction")
            .field("target", &self.target)
            .field("matrix_size", &self.matrix_size)
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

impl<F> FrobeniusCostFunction<F>
where
    F: Fn(&Array, Size, Size) -> Matrix,
{
    /// Creates a new `FrobeniusCostFunction` targeting correlation matrix `target`.
    pub fn new(target: Matrix, f: F, matrix_size: Size, rank: Size) -> Self {
        Self {
            target,
            f,
            matrix_size,
            rank,
        }
    }

    /// Evaluates the vector of strict lower-triangular element differences.
    pub fn values(&self, x: &Array) -> Array {
        let n_entries = (self.target.rows() * self.target.columns().saturating_sub(1)) / 2;
        let mut result = Array::new(n_entries);
        let pseudo_root = (self.f)(x, self.matrix_size, self.rank);
        let differences = (&pseudo_root * pseudo_root.transpose()) - &self.target;
        let mut k = 0;
        for i in 0..self.target.rows() {
            for j in 0..i {
                result[k] = differences[(i, j)];
                k += 1;
            }
        }
        result
    }

    /// Evaluates the squared Frobenius residual $\|S S^T - \text{target}\|_{\text{lower}}^2$.
    pub fn value(&self, x: &Array) -> Real {
        let temp = self.values(x);
        dot_product(&temp, &temp)
    }
}
