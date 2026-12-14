//! QR decomposition and least-squares solver based on MINPACK,
//! matching `ql/math/matrixutilities/qrdecomposition.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};

/// Machine epsilon constant matching MINPACK's `MACHEP`.
const MACHEP: Real = 1.2e-16;

/// Overflow/underflow-safe Euclidean norm matching MINPACK's `enorm`.
fn enorm(x: &[Real]) -> Real {
    const RDWARF: Real = 3.834e-20;
    const RGIANT: Real = 1.304e19;

    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut x1max = 0.0;
    let mut x3max = 0.0;
    let floatn = x.len() as Real;
    let agiant = RGIANT / floatn;

    for &xi in x {
        let xabs = xi.abs();
        if xabs > RDWARF && xabs < agiant {
            s2 += xabs * xabs;
        } else if xabs > RDWARF {
            if xabs > x1max {
                let temp = x1max / xabs;
                s1 = 1.0 + s1 * temp * temp;
                x1max = xabs;
            } else {
                let temp = xabs / x1max;
                s1 += temp * temp;
            }
        } else if xabs > x3max {
            let temp = x3max / xabs;
            s3 = 1.0 + s3 * temp * temp;
            x3max = xabs;
        } else if xabs != 0.0 {
            let temp = xabs / x3max;
            s3 += temp * temp;
        }
    }

    if s1 != 0.0 {
        x1max * (s1 + (s2 / x1max) / x1max).sqrt()
    } else if s2 != 0.0 {
        let temp = if s2 >= x3max {
            s2 * (1.0 + (x3max / s2) * (x3max * s3))
        } else {
            x3max * ((s2 / x3max) + (x3max * s3))
        };
        temp.sqrt()
    } else {
        x3max * s3.sqrt()
    }
}

/// MINPACK `qrfac` operating on column-major flat storage `a` of dimensions `m x n`.
pub(crate) fn qrfac(
    m: Size,
    n: Size,
    a: &mut [Real],
    pivot: bool,
    ipvt: &mut [Size],
    rdiag: &mut [Real],
    wa: &mut [Real],
) {
    const P05: Real = 0.05;

    for j in 0..n {
        let norm = enorm(&a[(m * j)..(m * (j + 1))]);
        rdiag[j] = norm;
        wa[j] = norm;
        if pivot {
            ipvt[j] = j;
        }
    }

    let minmn = m.min(n);
    for j in 0..minmn {
        if pivot {
            let mut kmax = j;
            for k in j..n {
                if rdiag[k] > rdiag[kmax] {
                    kmax = k;
                }
            }
            if kmax != j {
                for i in 0..m {
                    a.swap(i + m * j, i + m * kmax);
                }
                rdiag[kmax] = rdiag[j];
                wa[kmax] = wa[j];
                ipvt.swap(j, kmax);
            }
        }

        // Compute Householder transformation for column j.
        let jj = j + m * j;
        let mut ajnorm = enorm(&a[jj..(m * (j + 1))]);
        if ajnorm != 0.0 {
            if a[jj] < 0.0 {
                ajnorm = -ajnorm;
            }
            for i in j..m {
                a[i + m * j] /= ajnorm;
            }
            a[jj] += 1.0;

            let jp1 = j + 1;
            if jp1 < n {
                for k in jp1..n {
                    let mut sum = 0.0;
                    for i in j..m {
                        sum += a[i + m * j] * a[i + m * k];
                    }
                    let temp = sum / a[jj];
                    for i in j..m {
                        a[i + m * k] -= temp * a[i + m * j];
                    }
                    if pivot && rdiag[k] != 0.0 {
                        let temp = a[j + m * k] / rdiag[k];
                        let temp = (1.0 - temp * temp).max(0.0);
                        rdiag[k] *= temp.sqrt();
                        let temp = rdiag[k] / wa[k];
                        if P05 * temp * temp <= MACHEP {
                            rdiag[k] = enorm(&a[(jp1 + m * k)..(m * (k + 1))]);
                            wa[k] = rdiag[k];
                        }
                    }
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
}

/// MINPACK `qrsolv` operating on column-major `r` of dimensions `n x n`.
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
fn qrsolv(
    n: Size,
    r: &mut [Real],
    ipvt: &[Size],
    diag: &[Real],
    qtb: &[Real],
    x: &mut [Real],
    sdiag: &mut [Real],
    wa: &mut [Real],
) {
    const P25: Real = 0.25;
    const P5: Real = 0.5;

    for j in 0..n {
        for i in j..n {
            r[i + n * j] = r[j + n * i];
        }
        x[j] = r[j + n * j];
        wa[j] = qtb[j];
    }

    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            for s in &mut sdiag[j..n] {
                *s = 0.0;
            }
            sdiag[j] = diag[l];

            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let kk = k + n * k;
                let (cos, sin) = if r[kk].abs() < sdiag[k].abs() {
                    let cotan = r[kk] / sdiag[k];
                    let sin = P5 / (P25 + P25 * cotan * cotan).sqrt();
                    (sin * cotan, sin)
                } else {
                    let tan = sdiag[k] / r[kk];
                    let cos = P5 / (P25 + P25 * tan * tan).sqrt();
                    (cos, cos * tan)
                };

                r[kk] = cos * r[kk] + sin * sdiag[k];
                let temp = cos * wa[k] + sin * qtbpj;
                qtbpj = -sin * wa[k] + cos * qtbpj;
                wa[k] = temp;

                for (i, sdiag_i) in sdiag.iter_mut().enumerate().skip(k + 1) {
                    let ik = i + n * k;
                    let temp = cos * r[ik] + sin * *sdiag_i;
                    *sdiag_i = -sin * r[ik] + cos * *sdiag_i;
                    r[ik] = temp;
                }
            }
        }

        let kk = j + n * j;
        sdiag[j] = r[kk];
        r[kk] = x[j];
    }

    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }

    for k in 0..nsing {
        let j = nsing - k - 1;
        let mut sum = 0.0;
        for i in (j + 1)..nsing {
            sum += r[i + n * j] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }

    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

/// Forms the explicit $m \times n$ factor $Q$ from the Householder vectors that
/// [`qrfac`] left in the column-major `factored` array.
///
/// `q` (length `m * n`) receives $Q$ in column-major order; `v` (length >= `m`) and `w`
/// (length >= `max(m, n)`) are scratch space. No allocation takes place, so callers that
/// factor repeatedly (such as `lmdif`) can reuse the buffers. The arithmetic is the same
/// as QuantLib's `qrDecomposition`.
pub(crate) fn form_q(
    m: Size,
    n: Size,
    factored: &[Real],
    q: &mut [Real],
    v: &mut [Real],
    w: &mut [Real],
) {
    let q = &mut q[..m * n];
    q.fill(0.0);
    let u = n.min(m);

    if m > n {
        for i in 0..u {
            q[i + m * i] = 1.0;
        }

        let v = &mut v[..m];
        let w = &mut w[..n];
        for i in (0..u).rev() {
            let diag = factored[i + m * i];
            if diag.abs() > QL_EPSILON {
                let tau = 1.0 / diag;
                v[..i].fill(0.0);
                v[i..m].copy_from_slice(&factored[(i + m * i)..(m * (i + 1))]);

                for (l, wl) in w.iter_mut().enumerate() {
                    let mut dot = 0.0;
                    for k in i..m {
                        dot += v[k] * q[k + m * l];
                    }
                    *wl = dot;
                }

                for k in i..m {
                    let factor = tau * v[k];
                    for (l, &wl) in w.iter().enumerate() {
                        q[k + m * l] -= factor * wl;
                    }
                }
            }
        }
    } else {
        let w = &mut w[..m];
        for k in 0..m {
            w.fill(0.0);
            w[k] = 1.0;

            for j in 0..u {
                let t3 = factored[j + m * j];
                if t3 != 0.0 {
                    let mut dot = 0.0;
                    for i in j..m {
                        dot += factored[i + m * j] * w[i];
                    }
                    let t = dot / t3;
                    for i in j..m {
                        w[i] -= factored[i + m * j] * t;
                    }
                }
                q[k + m * j] = w[j];
            }
        }
    }
}

/// Column pivoting strategy for QR decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pivot {
    /// Standard unpivoted QR decomposition.
    #[default]
    None,
    /// Column pivoting for rank-revealing / improved conditioning.
    Column,
}

/// Computes the QR decomposition of an $m \times n$ matrix $A$ using the given [`Pivot`] strategy.
///
/// Returns `(q, r, ipvt)` such that $A P = Q R$, where column $j$ of the permutation matrix $P$
/// is column `ipvt[j]` of the identity matrix, $Q$ is $m \times n$, and $R$ is $n \times n$
/// upper triangular.
pub fn qr_decomposition_with(a: &Matrix, pivot: Pivot) -> (Matrix, Matrix, Vec<Size>) {
    qr_decomposition(a, pivot == Pivot::Column)
}

/// Computes the QR decomposition of an $m \times n$ matrix $A$ with optional column pivoting.
///
/// Returns `(q, r, ipvt)` such that $A P = Q R$, where column $j$ of the permutation matrix $P$
/// is column `ipvt[j]` of the identity matrix, $Q$ is $m \times n$, and $R$ is $n \times n$
/// upper triangular.
pub fn qr_decomposition(a: &Matrix, pivot: bool) -> (Matrix, Matrix, Vec<Size>) {
    let m = a.rows();
    let n = a.columns();

    // Matrix is already stored column-major via nalgebra::DMatrix.
    let mut col_major = a.as_dmatrix().as_slice().to_vec();

    let mut lipvt = vec![0usize; n];
    let mut rdiag = vec![0.0; n];
    let mut wa = vec![0.0; n];

    qrfac(m, n, &mut col_major, pivot, &mut lipvt, &mut rdiag, &mut wa);

    let mut r = Matrix::zeros(n, n);
    for i in 0..n {
        r[(i, i)] = rdiag[i];
        if i < m {
            for j in (i + 1)..n {
                r[(i, j)] = col_major[i + m * j];
            }
        }
    }

    let mut q = vec![0.0; m * n];
    let mut v = vec![0.0; m];
    let mut w = vec![0.0; m.max(n)];
    form_q(m, n, &col_major, &mut q, &mut v, &mut w);
    let q = Matrix::from_column_slice(m, n, &q);

    let ipvt = if pivot { lipvt } else { (0..n).collect() };

    (q, r, ipvt)
}

/// Solves the system $A x = b$, $d \cdot x = 0$ in the least-squares sense using QR
/// decomposition with the given [`Pivot`] strategy and optional diagonal regularization `d`.
///
/// # Errors
///
/// Returns an error if matrix and vector dimensions do not match.
pub fn qr_solve_with(a: &Matrix, b: &Array, pivot: Pivot, d: Option<&Array>) -> Result<Array> {
    qr_solve(a, b, pivot == Pivot::Column, d)
}

/// Solves the system $A x = b$, $d \cdot x = 0$ in the least-squares sense using QR
/// decomposition with optional column pivoting and optional diagonal regularization `d`.
///
/// # Errors
///
/// Returns an error if matrix and vector dimensions do not match.
pub fn qr_solve(a: &Matrix, b: &Array, pivot: bool, d: Option<&Array>) -> Result<Array> {
    let m = a.rows();
    let n = a.columns();

    ql_require!(b.len() == m, "dimensions of A and b don't match");
    if let Some(diag) = d {
        ql_require!(
            diag.len() == n || diag.is_empty(),
            "dimensions of A and d don't match"
        );
    }

    let (q, r, ipvt) = qr_decomposition(a, pivot);

    // R is already stored column-major via nalgebra::DMatrix.
    let mut r_col = r.as_dmatrix().as_slice().to_vec();

    let mut ld = vec![0.0; n];
    if let Some(diag) = d {
        if !diag.is_empty() {
            ld.copy_from_slice(diag.as_slice());
        }
    }

    let qtb = q.transpose() * b;
    let mut x = vec![0.0; n];
    let mut sdiag = vec![0.0; n];
    let mut wa = vec![0.0; n];

    qrsolv(
        n,
        &mut r_col,
        &ipvt,
        &ld,
        qtb.as_slice(),
        &mut x,
        &mut sdiag,
        &mut wa,
    );

    Ok(Array::from_vec(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qr_decomposition_pivoted_and_unpivoted() {
        let a = Matrix::from_row_slice(
            4,
            3,
            &[
                1.0, 2.0, 400.0, 2.0, 0.0, 1.0, 30.0, 2.0, 0.0, 2.0, 0.0, 1.05,
            ],
        );
        let (q, r, ipvt) = qr_decomposition(&a, true);
        let mut p = Matrix::zeros(a.columns(), a.columns());
        for (i, &piv) in ipvt.iter().enumerate() {
            p[(piv, i)] = 1.0;
        }
        assert!((&(&q * &r) - &(&a * &p)).frobenius_norm() < 1e-12);

        let (q2, r2, _) = qr_decomposition(&a, false);
        assert!((&(&q2 * &r2) - &a).frobenius_norm() < 1e-12);
    }

    #[test]
    fn test_qr_solve_square_and_wide() {
        let a = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.4, 0.7, 0.4, 1.0]);
        let b = Array::from_slice(&[1.0, 2.0, 3.0]);
        let x = qr_solve(&a, &b, true, None).unwrap();
        assert!(((&a * &x) - &b).norm2() < 1e-12);

        let wide = Matrix::from_row_slice(
            3,
            4,
            &[1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        );
        let xw = qr_solve(&wide, &b, true, None).unwrap();
        assert!(((&wide * &xw) - &b).norm2() < 1e-12);
    }
}
