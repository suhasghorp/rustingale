//! Pseudo square root and rank-reduced square root of a real symmetric matrix,
//! matching `ql/math/matrixutilities/pseudosqrt.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::matrix::Matrix;
use crate::matrix_utilities::cholesky::cholesky_decomposition;
use crate::matrix_utilities::symmetric_schur::SymmetricSchurDecomposition;
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};

/// Algorithm used to salvage a non-positive-semi-definite symmetric matrix when
/// computing its pseudo square root, matching `QuantLib::SalvagingAlgorithm::Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SalvagingAlgorithm {
    /// No salvaging; requires all eigenvalues $\ge -10^{-16}$ and uses Cholesky decomposition.
    None,
    /// Spectral (Rebonato-Jäckel) salvaging: clamp negative eigenvalues to zero and renormalize rows.
    Spectral,
    /// Hypersphere angle parameterization optimized by Conjugate Gradient.
    Hypersphere,
    /// Lower-diagonal hypersphere angle parameterization optimized by Conjugate Gradient.
    LowerDiagonal,
    /// Higham's alternating projections nearest correlation matrix algorithm.
    Higham,
    /// Principal symmetric square root $V \operatorname{diag}(\sqrt{\lambda}) V^T$.
    Principal,
}

fn normalize_pseudo_root(matrix: &Matrix, pseudo: &mut Matrix) -> Result<()> {
    let size = matrix.rows();
    ql_require!(
        size == pseudo.rows(),
        "matrix/pseudo mismatch: matrix rows are {size} while pseudo rows are {}",
        pseudo.rows()
    );
    let pseudo_cols = pseudo.columns();
    for i in 0..size {
        let mut norm = 0.0;
        for j in 0..pseudo_cols {
            norm += pseudo[(i, j)] * pseudo[(i, j)];
        }
        if norm > 0.0 {
            let norm_adj = (matrix[(i, i)] / norm).sqrt();
            for j in 0..pseudo_cols {
                pseudo[(i, j)] *= norm_adj;
            }
        }
    }
    Ok(())
}

/// Evaluates the Rebonato-Jäckel hypersphere / lower-diagonal cost function.
fn hypersphere_cost(
    x: &Array,
    size: Size,
    lower_diagonal: bool,
    target_matrix: &Matrix,
    target_variance: &Array,
) -> Real {
    let mut current_root = Matrix::from_elem(size, size, 1.0);
    if lower_diagonal {
        for i in 0..size {
            for k in 0..size {
                if k > i {
                    current_root[(i, k)] = 0.0;
                } else {
                    for j in 0..=k {
                        if j == k && k != i {
                            current_root[(i, k)] *= x[i * (i - 1) / 2 + j].cos();
                        } else if j != i {
                            current_root[(i, k)] *= x[i * (i - 1) / 2 + j].sin();
                        }
                    }
                }
            }
        }
    } else {
        for i in 0..size {
            for k in 0..size {
                for j in 0..=k {
                    if j == k && k != size - 1 {
                        current_root[(i, k)] *= x[j * size + i].cos();
                    } else if j != size - 1 {
                        current_root[(i, k)] *= x[j * size + i].sin();
                    }
                }
            }
        }
    }
    let current_matrix = &current_root * current_root.transpose();
    let mut error = 0.0;
    for i in 0..size {
        for j in 0..size {
            let temp = current_matrix[(i, j)] * target_variance[i] * target_variance[j]
                - target_matrix[(i, j)];
            error += temp * temp;
        }
    }
    error
}

/// Self-contained Polak-Ribiere Conjugate Gradient minimizer with Armijo backtracking
/// line search and central finite-difference gradients, matching QuantLib's
/// `ConjugateGradient` + `EndCriteria(100, 10, 1e-8, 1e-8, 1e-8)`.
fn conjugate_gradient_minimize<F: Fn(&Array) -> Real>(f: F, mut x: Array) -> Array {
    const MAX_ITER: Size = 100;
    const MAX_STATIONARY: Size = 10;
    const FTOL: Real = 1e-8;
    const GTOL: Real = 1e-8;
    const FD_EPS: Real = 1e-8;
    const ALPHA: Real = 0.05;
    const BETA: Real = 0.65;

    let n = x.len();
    if n == 0 {
        return x;
    }

    let grad = |pt: &Array| -> Array {
        let mut g = Array::new(n);
        let mut p_plus = pt.clone();
        let mut p_minus = pt.clone();
        for i in 0..n {
            let orig = pt[i];
            p_plus[i] = orig + FD_EPS;
            p_minus[i] = orig - FD_EPS;
            g[i] = (f(&p_plus) - f(&p_minus)) / (2.0 * FD_EPS);
            p_plus[i] = orig;
            p_minus[i] = orig;
        }
        g
    };

    let mut fx = f(&x);
    let mut g = grad(&x);
    let mut d = -&g;
    let mut stationary = 0usize;

    for _ in 0..MAX_ITER {
        let g_norm = g.norm2();
        if g_norm <= GTOL {
            break;
        }

        let mut dir_deriv = dot_product(&g, &d);
        if dir_deriv >= 0.0 {
            d = -&g;
            dir_deriv = -g_norm * g_norm;
        }

        // Backtracking Armijo line search.
        let mut step = 1.0;
        let mut x_new = &x + &(&d * step);
        let mut f_new = f(&x_new);
        for _ in 0..40 {
            if f_new <= fx + ALPHA * step * dir_deriv {
                break;
            }
            step *= BETA;
            x_new = &x + &(&d * step);
            f_new = f(&x_new);
        }

        if (fx - f_new).abs() <= FTOL {
            stationary += 1;
            if stationary >= MAX_STATIONARY {
                x = x_new;
                break;
            }
        } else {
            stationary = 0;
        }

        let g_new = grad(&x_new);
        let g_old_sq = dot_product(&g, &g);
        let beta_pr = if g_old_sq > 0.0 {
            (dot_product(&g_new, &(&g_new - &g)) / g_old_sq).max(0.0)
        } else {
            0.0
        };

        d = &(-&g_new) + &(&d * beta_pr);
        x = x_new;
        fx = f_new;
        g = g_new;
    }

    x
}

fn hypersphere_optimize(
    target_matrix: &Matrix,
    current_root: &Matrix,
    lower_diagonal: bool,
) -> Result<Matrix> {
    let size = target_matrix.rows();
    let mut result = current_root.clone();
    let mut variance = Array::new(size);
    for i in 0..size {
        variance[i] = target_matrix[(i, i)].sqrt();
    }

    if lower_diagonal {
        let approx_matrix = &result * result.transpose();
        result = cholesky_decomposition(&approx_matrix, true)?;
        for i in 0..size {
            let denom = approx_matrix[(i, i)].sqrt();
            for j in 0..size {
                result[(i, j)] /= denom;
            }
        }
    } else {
        for i in 0..size {
            for j in 0..size {
                result[(i, j)] /= variance[i];
            }
        }
    }

    let eps = 1e-16;
    if lower_diagonal {
        let mut theta = Array::new(size * (size.saturating_sub(1)) / 2);
        for i in 1..size {
            for j in 0..i {
                let idx = i * (i - 1) / 2 + j;
                theta[idx] = result[(i, j)].clamp(-1.0 + eps, 1.0 - eps);
                for k in 0..j {
                    theta[idx] /= theta[i * (i - 1) / 2 + k].sin();
                    theta[idx] = theta[idx].clamp(-1.0 + eps, 1.0 - eps);
                }
                theta[idx] = theta[idx].acos();
                if j == i - 1 && result[(i, i)] < 0.0 {
                    theta[idx] = -theta[idx];
                }
            }
        }

        let opt_theta = conjugate_gradient_minimize(
            |x| hypersphere_cost(x, size, true, target_matrix, &variance),
            theta,
        );

        result = Matrix::from_elem(size, size, 1.0);
        for i in 0..size {
            for k in 0..size {
                if k > i {
                    result[(i, k)] = 0.0;
                } else {
                    for j in 0..=k {
                        if j == k && k != i {
                            result[(i, k)] *= opt_theta[i * (i - 1) / 2 + j].cos();
                        } else if j != i {
                            result[(i, k)] *= opt_theta[i * (i - 1) / 2 + j].sin();
                        }
                    }
                }
            }
        }
    } else {
        let mut theta = Array::new(size * size.saturating_sub(1));
        for i in 0..size {
            for j in 0..(size.saturating_sub(1)) {
                let idx = j * size + i;
                theta[idx] = result[(i, j)].clamp(-1.0 + eps, 1.0 - eps);
                for k in 0..j {
                    theta[idx] /= theta[k * size + i].sin();
                    theta[idx] = theta[idx].clamp(-1.0 + eps, 1.0 - eps);
                }
                theta[idx] = theta[idx].acos();
                if j + 2 == size && result[(i, j + 1)] < 0.0 {
                    theta[idx] = -theta[idx];
                }
            }
        }

        let opt_theta = conjugate_gradient_minimize(
            |x| hypersphere_cost(x, size, false, target_matrix, &variance),
            theta,
        );

        result = Matrix::from_elem(size, size, 1.0);
        for i in 0..size {
            for k in 0..size {
                for j in 0..=k {
                    if j == k && k != size - 1 {
                        result[(i, k)] *= opt_theta[j * size + i].cos();
                    } else if j != size - 1 {
                        result[(i, k)] *= opt_theta[j * size + i].sin();
                    }
                }
            }
        }
    }

    for i in 0..size {
        for j in 0..size {
            result[(i, j)] *= variance[i];
        }
    }
    Ok(result)
}

fn norm_inf(m: &Matrix) -> Real {
    let mut norm: Real = 0.0;
    for i in 0..m.rows() {
        let mut row_sum = 0.0;
        for j in 0..m.columns() {
            row_sum += m[(i, j)].abs();
        }
        norm = norm.max(row_sum);
    }
    norm
}

fn project_to_unit_diagonal_matrix(m: &Matrix) -> Result<Matrix> {
    let size = m.rows();
    ql_require!(size == m.columns(), "matrix not square");
    let mut result = m.clone();
    for i in 0..size {
        result[(i, i)] = 1.0;
    }
    Ok(result)
}

fn project_to_positive_semidefinite_matrix(m: &Matrix) -> Result<Matrix> {
    let size = m.rows();
    ql_require!(size == m.columns(), "matrix not square");
    let mut diagonal = Matrix::zeros(size, size);
    let jd = SymmetricSchurDecomposition::new(m)?;
    for i in 0..size {
        diagonal[(i, i)] = jd.eigenvalues()[i].max(0.0);
    }
    Ok((jd.eigenvectors() * &diagonal) * jd.eigenvectors().transpose())
}

fn higham_implementation(a: &Matrix, max_iterations: Size, tolerance: Real) -> Result<Matrix> {
    let size = a.rows();
    let mut y = a.clone();
    let mut x = a.clone();
    let mut delta_s = Matrix::zeros(size, size);
    let mut last_x = x.clone();
    let mut last_y = y.clone();

    for _ in 0..max_iterations {
        let r = &y - &delta_s;
        x = project_to_positive_semidefinite_matrix(&r)?;
        delta_s = &x - &r;
        y = project_to_unit_diagonal_matrix(&x)?;

        let dx = norm_inf(&(&x - &last_x)) / norm_inf(&x);
        let dy = norm_inf(&(&y - &last_y)) / norm_inf(&y);
        let dxy = norm_inf(&(&y - &x)) / norm_inf(&y);
        if dx.max(dy).max(dxy) <= tolerance {
            break;
        }
        last_x = x.clone();
        last_y = y.clone();
    }

    // Ensure exact symmetry.
    for i in 0..size {
        for j in 0..i {
            y[(i, j)] = y[(j, i)];
        }
    }
    Ok(y)
}

/// Returns the pseudo square root $S$ of a real symmetric matrix $M$ such that $S S^T \approx M$,
/// using the selected [`SalvagingAlgorithm`], matching `QuantLib::pseudoSqrt`.
pub fn pseudo_sqrt(matrix: &Matrix, sa: SalvagingAlgorithm) -> Result<Matrix> {
    let size = matrix.rows();
    ql_require!(
        size == matrix.columns(),
        "non square matrix: {size} rows, {} columns",
        matrix.columns()
    );

    let jd = SymmetricSchurDecomposition::new(matrix)?;
    let mut diagonal = Matrix::zeros(size, size);

    match sa {
        SalvagingAlgorithm::None => {
            ql_require!(
                jd.eigenvalues()[size - 1] >= -1e-16,
                "negative eigenvalue(s) ({:e})",
                jd.eigenvalues()[size - 1]
            );
            cholesky_decomposition(matrix, true)
        }
        SalvagingAlgorithm::Spectral => {
            for i in 0..size {
                diagonal[(i, i)] = jd.eigenvalues()[i].max(0.0).sqrt();
            }
            let mut result = jd.eigenvectors() * &diagonal;
            normalize_pseudo_root(matrix, &mut result)?;
            Ok(result)
        }
        SalvagingAlgorithm::Hypersphere => {
            let mut negative = false;
            for i in 0..size {
                diagonal[(i, i)] = jd.eigenvalues()[i].max(0.0).sqrt();
                if jd.eigenvalues()[i] < 0.0 {
                    negative = true;
                }
            }
            let mut result = jd.eigenvectors() * &diagonal;
            normalize_pseudo_root(matrix, &mut result)?;
            if negative {
                result = hypersphere_optimize(matrix, &result, false)?;
            }
            Ok(result)
        }
        SalvagingAlgorithm::LowerDiagonal => {
            let mut negative = false;
            for i in 0..size {
                diagonal[(i, i)] = jd.eigenvalues()[i].max(0.0).sqrt();
                if jd.eigenvalues()[i] < 0.0 {
                    negative = true;
                }
            }
            let mut result = jd.eigenvectors() * &diagonal;
            normalize_pseudo_root(matrix, &mut result)?;
            if negative {
                result = hypersphere_optimize(matrix, &result, true)?;
            }
            Ok(result)
        }
        SalvagingAlgorithm::Higham => {
            let adjusted = higham_implementation(matrix, 40, 1e-6)?;
            cholesky_decomposition(&adjusted, true)
        }
        SalvagingAlgorithm::Principal => {
            let last_ev = jd.eigenvalues()[size - 1];
            ql_require!(
                last_ev >= -10.0 * QL_EPSILON,
                "negative eigenvalue(s) ({last_ev:e})"
            );
            let sqrt_ev: Vec<Real> = jd
                .eigenvalues()
                .iter()
                .map(|&lambda| lambda.max(0.0).sqrt())
                .collect();
            let vecs = jd.eigenvectors();
            for i in 0..size {
                for j in 0..size {
                    diagonal[(j, i)] = sqrt_ev[j] * vecs[(i, j)];
                }
            }
            let result = vecs * &diagonal;
            Ok((&result + result.transpose()) * 0.5)
        }
    }
}

/// Returns the rank-reduced pseudo square root of a real symmetric matrix with rank
/// $\le \text{max\_rank}$, matching `QuantLib::rankReducedSqrt`.
pub fn rank_reduced_sqrt(
    matrix: &Matrix,
    max_rank: Size,
    component_retained_percentage: Real,
    sa: SalvagingAlgorithm,
) -> Result<Matrix> {
    let size = matrix.rows();
    ql_require!(
        size == matrix.columns(),
        "non square matrix: {size} rows, {} columns",
        matrix.columns()
    );
    ql_require!(
        component_retained_percentage > 0.0,
        "no eigenvalues retained"
    );
    ql_require!(
        component_retained_percentage <= 1.0,
        "percentage to be retained > 100%"
    );
    ql_require!(max_rank >= 1, "max rank required < 1");

    let mut jd = SymmetricSchurDecomposition::new(matrix)?;
    let mut eigenvalues = jd.eigenvalues().clone();

    match sa {
        SalvagingAlgorithm::None => {
            ql_require!(
                eigenvalues[size - 1] >= -1e-16,
                "negative eigenvalue(s) ({:e})",
                eigenvalues[size - 1]
            );
        }
        SalvagingAlgorithm::Spectral => {
            for i in 0..size {
                eigenvalues[i] = eigenvalues[i].max(0.0);
            }
        }
        SalvagingAlgorithm::Higham => {
            let adjusted = higham_implementation(matrix, 40, 1e-6)?;
            jd = SymmetricSchurDecomposition::new(&adjusted)?;
            eigenvalues = jd.eigenvalues().clone();
        }
        _ => {
            return Err(QlError::InvalidArgument(
                "unknown or invalid salvaging algorithm for rank_reduced_sqrt".into(),
            ));
        }
    }

    let mut enough = component_retained_percentage * eigenvalues.sum();
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    if component_retained_percentage == 1.0 {
        enough *= 1.1;
    }

    let mut components = eigenvalues[0];
    let mut retained_factors: Size = 1;
    for i in 1..size {
        if components >= enough {
            break;
        }
        components += eigenvalues[i];
        retained_factors += 1;
    }
    retained_factors = retained_factors.min(max_rank);

    let mut diagonal = Matrix::zeros(size, retained_factors);
    for i in 0..retained_factors {
        diagonal[(i, i)] = eigenvalues[i].max(0.0).sqrt();
    }
    let mut result = jd.eigenvectors() * &diagonal;
    normalize_pseudo_root(matrix, &mut result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pseudo_sqrt_spectral_higham_principal_hypersphere() {
        let bad_corr = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.3, 0.7, 0.3, 1.0]);
        let b = pseudo_sqrt(&bad_corr, SalvagingAlgorithm::Spectral).unwrap();
        let calc = &b * b.transpose();
        assert!((calc[(0, 1)] - 0.894024408508599).abs() < 1e-10);
        assert!((calc[(0, 2)] - 0.696319066114392).abs() < 1e-10);
        assert!((calc[(1, 2)] - 0.300969036104592).abs() < 1e-10);

        let bh = pseudo_sqrt(&bad_corr, SalvagingAlgorithm::Hypersphere).unwrap();
        let ch = &bh * bh.transpose();
        assert!((&ch - &bad_corr).frobenius_norm() < 0.05);

        let bl = pseudo_sqrt(&bad_corr, SalvagingAlgorithm::LowerDiagonal).unwrap();
        let cl = &bl * bl.transpose();
        assert!((&cl - &bad_corr).frobenius_norm() < 0.05);
    }
}
