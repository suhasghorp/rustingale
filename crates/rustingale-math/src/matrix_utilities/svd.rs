//! Singular value decomposition matching `ql/math/matrixutilities/svd.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{QL_EPSILON, Real, Size};

/// Returns hypotenuse $\sqrt{a^2 + b^2}$ using QuantLib/TNT's formula for exact ULP parity.
#[inline]
fn hypot(a: Real, b: Real) -> Real {
    let absa = a.abs();
    let absb = b.abs();
    if absa > absb {
        let r = absb / absa;
        absa * (1.0 + r * r).sqrt()
    } else if absb == 0.0 {
        0.0
    } else {
        let r = absa / absb;
        absb * (1.0 + r * r).sqrt()
    }
}

/// Singular value decomposition ($M = U S V^T$) using the Golub-Reinsch / TNT algorithm,
/// matching `QuantLib::SVD`.
#[derive(Debug, Clone)]
pub struct Svd {
    u: Matrix,
    v: Matrix,
    s: Array,
    m: Size,
    n: Size,
    transpose: bool,
}

/// QuantLib-style alias for [`Svd`].
pub type SVD = Svd;

impl Svd {
    /// Computes the thin singular value decomposition of matrix `mat`.
    ///
    /// For an $m \times n$ matrix $M$:
    /// - If $m \ge n$: $U$ is $m \times n$, $S$ is $n \times n$, $V$ is $n \times n$.
    /// - If $m < n$: $U$ is $m \times m$, $S$ is $m \times m$, $V$ is $n \times m$.
    ///
    /// In both cases $M = U S V^T$ with $U^T U = I$ and $V^T V = I$ (when $m \ge n$) or
    /// $U^T U = I$ and $V^T V = I$ of size $\min(m, n)$.
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    pub fn new(mat: &Matrix) -> Self {
        if mat.rows() == 0 || mat.columns() == 0 {
            return Self {
                u: Matrix::zeros(mat.rows(), 0),
                v: Matrix::zeros(mat.columns(), 0),
                s: Array::new(0),
                m: mat.rows(),
                n: mat.columns(),
                transpose: false,
            };
        }

        let (mut a, transpose) = if mat.rows() >= mat.columns() {
            (mat.clone(), false)
        } else {
            (mat.transpose(), true)
        };

        let m = a.rows();
        let n = a.columns();

        // Guaranteed m >= n >= 1.
        let mut s = Array::new(n);
        let mut u = Matrix::zeros(m, n);
        let mut v = Matrix::zeros(n, n);
        let mut e = Array::new(n);
        let mut work = Array::new(m);

        // Reduce A to bidiagonal form, storing diagonal in s and super-diagonal in e.
        let nct = (m - 1).min(n);
        let nrt = n.saturating_sub(2);
        let max_k = nct.max(nrt);

        for k in 0..max_k {
            if k < nct {
                // Compute transformation for k-th column and place k-th diagonal in s[k].
                s[k] = 0.0;
                for i in k..m {
                    s[k] = hypot(s[k], a[(i, k)]);
                }
                if s[k] != 0.0 {
                    if a[(k, k)] < 0.0 {
                        s[k] = -s[k];
                    }
                    let sk = s[k];
                    for i in k..m {
                        a[(i, k)] /= sk;
                    }
                    a[(k, k)] += 1.0;
                }
                s[k] = -s[k];
            }
            for j in (k + 1)..n {
                if k < nct && s[k] != 0.0 {
                    let mut t = 0.0;
                    for i in k..m {
                        t += a[(i, k)] * a[(i, j)];
                    }
                    t = -t / a[(k, k)];
                    for i in k..m {
                        a[(i, j)] += t * a[(i, k)];
                    }
                }
                e[j] = a[(k, j)];
            }
            if k < nct {
                for i in k..m {
                    u[(i, k)] = a[(i, k)];
                }
            }
            if k < nrt {
                // Compute k-th row transformation and place k-th super-diagonal in e[k].
                e[k] = 0.0;
                for i in (k + 1)..n {
                    e[k] = hypot(e[k], e[i]);
                }
                if e[k] != 0.0 {
                    if e[k + 1] < 0.0 {
                        e[k] = -e[k];
                    }
                    let ek = e[k];
                    for i in (k + 1)..n {
                        e[i] /= ek;
                    }
                    e[k + 1] += 1.0;
                }
                e[k] = -e[k];
                if k + 1 < m && e[k] != 0.0 {
                    for i in (k + 1)..m {
                        work[i] = 0.0;
                    }
                    for j in (k + 1)..n {
                        let ej = e[j];
                        for i in (k + 1)..m {
                            work[i] += ej * a[(i, j)];
                        }
                    }
                    for j in (k + 1)..n {
                        let t = -e[j] / e[k + 1];
                        for i in (k + 1)..m {
                            a[(i, j)] += t * work[i];
                        }
                    }
                }
                for i in (k + 1)..n {
                    v[(i, k)] = e[i];
                }
            }
        }

        // Set up final bidiagonal matrix of order n.
        if nct < n {
            s[nct] = a[(nct, nct)];
        }
        if nrt + 1 < n {
            e[nrt] = a[(nrt, n - 1)];
        }
        e[n - 1] = 0.0;

        // Generate U.
        for j in nct..n {
            for i in 0..m {
                u[(i, j)] = 0.0;
            }
            u[(j, j)] = 1.0;
        }
        for k in (0..nct).rev() {
            if s[k] == 0.0 {
                for i in 0..m {
                    u[(i, k)] = 0.0;
                }
                u[(k, k)] = 1.0;
            } else {
                for j in (k + 1)..n {
                    let mut t = 0.0;
                    for i in k..m {
                        t += u[(i, k)] * u[(i, j)];
                    }
                    t = -t / u[(k, k)];
                    for i in k..m {
                        u[(i, j)] += t * u[(i, k)];
                    }
                }
                for i in k..m {
                    u[(i, k)] = -u[(i, k)];
                }
                u[(k, k)] += 1.0;
                if k > 1 {
                    for i in 0..(k - 1) {
                        u[(i, k)] = 0.0;
                    }
                }
            }
        }

        // Generate V.
        for k in (0..n).rev() {
            if k < nrt && e[k] != 0.0 {
                for j in (k + 1)..n {
                    let mut t = 0.0;
                    for i in (k + 1)..n {
                        t += v[(i, k)] * v[(i, j)];
                    }
                    t = -t / v[(k + 1, k)];
                    for i in (k + 1)..n {
                        v[(i, j)] += t * v[(i, k)];
                    }
                }
            }
            for i in 0..n {
                v[(i, k)] = 0.0;
            }
            v[(k, k)] = 1.0;
        }

        // Main iteration loop for singular values.
        let mut p = n;
        let pp = n - 1;
        let eps = 2.0_f64.powi(-52);

        while p > 0 {
            // Inspect for negligible elements in s and e.
            let mut k_signed: isize = (p as isize) - 2;
            while k_signed >= 0 {
                let ku = k_signed as usize;
                if e[ku].abs() <= eps * (s[ku].abs() + s[ku + 1].abs()) {
                    e[ku] = 0.0;
                    break;
                }
                k_signed -= 1;
            }

            let kase: u8;
            let mut k: usize;
            if k_signed == (p as isize) - 2 {
                kase = 4;
                k = (k_signed + 1) as usize;
            } else {
                let mut ks_signed: isize = (p as isize) - 1;
                while ks_signed > k_signed {
                    let ksu = ks_signed as usize;
                    let t = (if ksu == p { 0.0 } else { e[ksu].abs() })
                        + (if ks_signed == k_signed + 1 {
                            0.0
                        } else {
                            e[ksu - 1].abs()
                        });
                    if s[ksu].abs() <= eps * t {
                        s[ksu] = 0.0;
                        break;
                    }
                    ks_signed -= 1;
                }
                if ks_signed == k_signed {
                    kase = 3;
                    k = (k_signed + 1) as usize;
                } else if ks_signed == (p as isize) - 1 {
                    kase = 1;
                    k = (k_signed + 1) as usize;
                } else {
                    kase = 2;
                    k = (ks_signed + 1) as usize;
                }
            }

            match kase {
                // Deflate negligible s(p).
                1 => {
                    let mut f = e[p - 2];
                    e[p - 2] = 0.0;
                    for j in (k..=(p - 2)).rev() {
                        let t = hypot(s[j], f);
                        let cs = s[j] / t;
                        let sn = f / t;
                        s[j] = t;
                        if j != k {
                            f = -sn * e[j - 1];
                            e[j - 1] *= cs;
                        }
                        for i in 0..n {
                            let tmp = cs * v[(i, j)] + sn * v[(i, p - 1)];
                            v[(i, p - 1)] = -sn * v[(i, j)] + cs * v[(i, p - 1)];
                            v[(i, j)] = tmp;
                        }
                    }
                }
                // Split at negligible s(k).
                2 => {
                    let mut f = e[k - 1];
                    e[k - 1] = 0.0;
                    for j in k..p {
                        let t = hypot(s[j], f);
                        let cs = s[j] / t;
                        let sn = f / t;
                        s[j] = t;
                        f = -sn * e[j];
                        e[j] *= cs;
                        for i in 0..m {
                            let tmp = cs * u[(i, j)] + sn * u[(i, k - 1)];
                            u[(i, k - 1)] = -sn * u[(i, j)] + cs * u[(i, k - 1)];
                            u[(i, j)] = tmp;
                        }
                    }
                }
                // Perform one QR step.
                3 => {
                    let scale = s[p - 1]
                        .abs()
                        .max(s[p - 2].abs())
                        .max(e[p - 2].abs())
                        .max(s[k].abs())
                        .max(e[k].abs());
                    let sp = s[p - 1] / scale;
                    let spm1 = s[p - 2] / scale;
                    let epm1 = e[p - 2] / scale;
                    let sk = s[k] / scale;
                    let ek = e[k] / scale;
                    let b = f64::midpoint((spm1 + sp) * (spm1 - sp), epm1 * epm1);
                    let c = (sp * epm1) * (sp * epm1);
                    let mut shift = 0.0;
                    if b != 0.0 || c != 0.0 {
                        shift = (b * b + c).sqrt();
                        if b < 0.0 {
                            shift = -shift;
                        }
                        shift = c / (b + shift);
                    }
                    let mut f = (sk + sp) * (sk - sp) + shift;
                    let mut g = sk * ek;

                    // Chase zeros.
                    for j in k..(p - 1) {
                        let mut t = hypot(f, g);
                        let mut cs = f / t;
                        let mut sn = g / t;
                        if j != k {
                            e[j - 1] = t;
                        }
                        f = cs * s[j] + sn * e[j];
                        e[j] = cs * e[j] - sn * s[j];
                        g = sn * s[j + 1];
                        s[j + 1] *= cs;
                        for i in 0..n {
                            let tmp = cs * v[(i, j)] + sn * v[(i, j + 1)];
                            v[(i, j + 1)] = -sn * v[(i, j)] + cs * v[(i, j + 1)];
                            v[(i, j)] = tmp;
                        }
                        t = hypot(f, g);
                        cs = f / t;
                        sn = g / t;
                        s[j] = t;
                        f = cs * e[j] + sn * s[j + 1];
                        s[j + 1] = -sn * e[j] + cs * s[j + 1];
                        g = sn * e[j + 1];
                        e[j + 1] *= cs;
                        if j < m - 1 {
                            for i in 0..m {
                                let tmp = cs * u[(i, j)] + sn * u[(i, j + 1)];
                                u[(i, j + 1)] = -sn * u[(i, j)] + cs * u[(i, j + 1)];
                                u[(i, j)] = tmp;
                            }
                        }
                    }
                    e[p - 2] = f;
                }
                // Convergence.
                4 => {
                    if s[k] <= 0.0 {
                        s[k] = if s[k] < 0.0 { -s[k] } else { 0.0 };
                        for i in 0..=pp {
                            v[(i, k)] = -v[(i, k)];
                        }
                    }

                    // Order singular values in descending order.
                    while k < pp {
                        if s[k] >= s[k + 1] {
                            break;
                        }
                        let tmp_s = s[k];
                        s[k] = s[k + 1];
                        s[k + 1] = tmp_s;
                        if k < n - 1 {
                            for i in 0..n {
                                let tmp_v = v[(i, k)];
                                v[(i, k)] = v[(i, k + 1)];
                                v[(i, k + 1)] = tmp_v;
                            }
                        }
                        if k < m - 1 {
                            for i in 0..m {
                                let tmp_u = u[(i, k)];
                                u[(i, k)] = u[(i, k + 1)];
                                u[(i, k + 1)] = tmp_u;
                            }
                        }
                        k += 1;
                    }
                    p -= 1;
                }
                _ => unreachable!(),
            }
        }

        Self {
            u,
            v,
            s,
            m,
            n,
            transpose,
        }
    }

    /// Left singular vectors $U$.
    pub fn u(&self) -> &Matrix {
        if self.transpose { &self.v } else { &self.u }
    }

    /// Right singular vectors $V$.
    pub fn v(&self) -> &Matrix {
        if self.transpose { &self.u } else { &self.v }
    }

    /// Singular values in descending order.
    pub fn singular_values(&self) -> &Array {
        &self.s
    }

    /// Diagonal matrix $S$ of singular values.
    pub fn s(&self) -> Matrix {
        let mut mat = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            mat[(i, i)] = self.s[i];
        }
        mat
    }

    /// Spectral norm (largest singular value).
    pub fn norm2(&self) -> Real {
        self.s[0]
    }

    /// Condition number $s_0 / s_{n-1}$.
    pub fn cond(&self) -> Real {
        self.s[0] / self.s[self.n - 1]
    }

    /// Numerical rank of the matrix.
    pub fn rank(&self) -> Size {
        if self.s.is_empty() {
            return 0;
        }
        let tol = (self.m as Real) * self.s[0] * QL_EPSILON;
        self.s.iter().filter(|&&val| val > tol).count()
    }

    /// Solves the least-squares problem $A x = b$ using the SVD pseudoinverse.
    pub fn solve_for(&self, b: &Array) -> Array {
        let mut w = Matrix::zeros(self.n, self.n);
        let numerical_rank = self.rank();
        for i in 0..numerical_rank {
            w[(i, i)] = 1.0 / self.s[i];
        }
        let inv = (self.v() * &w) * self.u().transpose();
        inv * b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svd_tall_and_wide() {
        let m3 = Matrix::from_row_slice(
            3,
            4,
            &[1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        );
        let m4 = Matrix::from_row_slice(
            4,
            3,
            &[
                1.0, 2.0, 400.0, 2.0, 0.0, 1.0, 30.0, 2.0, 0.0, 2.0, 0.0, 1.05,
            ],
        );
        for a in [&m3, &m4] {
            let svd = Svd::new(a);
            let recon = (svd.u() * svd.s()) * svd.v().transpose();
            assert!((&recon - a).frobenius_norm() < 1e-12);
            let k = svd.singular_values().len();
            let id = Matrix::identity(k);
            assert!((&(svd.u().transpose() * svd.u()) - &id).frobenius_norm() < 1e-12);
            assert!((&(svd.v().transpose() * svd.v()) - &id).frobenius_norm() < 1e-12);
        }
    }
}
