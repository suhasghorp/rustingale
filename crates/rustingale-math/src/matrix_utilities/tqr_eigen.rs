//! Tridiagonal QR eigendecomposition with explicit Wilkinson shift,
//! matching `ql/math/matrixutilities/tqreigendecomposition.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Controls how many rows of the eigenvector matrix are accumulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EigenVectorCalculation {
    /// Compute all eigenvectors ($n \times n$ matrix).
    WithEigenVector,
    /// Do not compute eigenvectors ($0 \times n$ matrix).
    WithoutEigenVector,
    /// Compute only the first row of the eigenvector matrix ($1 \times n$ matrix).
    OnlyFirstRowEigenVector,
}

/// Alias for [`EigenVectorCalculation`].
pub type EigenvectorRetrieval = EigenVectorCalculation;

/// Shift strategy for the tridiagonal QR iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftStrategy {
    /// No shift ($q = d_l$).
    NoShift,
    /// Over-relaxed Wilkinson shift on the trailing $2 \times 2$ block.
    Overrelaxation,
    /// Standard Wilkinson shift closest to $d_k$.
    CloseEigenValue,
}

/// Tridiagonal QR eigendecomposition with implicit shift (Wilkinson/Reinsch),
/// matching `QuantLib::TqrEigenDecomposition`.
#[derive(Debug, Clone)]
pub struct TqrEigenDecomposition {
    iter: Size,
    d: Array,
    ev: Matrix,
}

impl TqrEigenDecomposition {
    /// Computes the eigendecomposition of a symmetric tridiagonal matrix with main diagonal
    /// `diag` (length $n$) and sub-diagonal `sub` (length $n - 1$).
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    pub fn new(
        diag: &Array,
        sub: &Array,
        calc: EigenVectorCalculation,
        strategy: ShiftStrategy,
    ) -> Result<Self> {
        let n = diag.len();
        ql_require!(
            n == sub.len() + 1,
            "wrong dimensions: diag has length {n}, sub has length {}",
            sub.len()
        );

        let ev_rows = match calc {
            EigenVectorCalculation::WithEigenVector => n,
            EigenVectorCalculation::WithoutEigenVector => 0,
            EigenVectorCalculation::OnlyFirstRowEigenVector => 1,
        };

        let mut d = diag.clone();
        let mut ev = Matrix::zeros(ev_rows, n);
        let mut e = Array::new(n);
        for i in 0..sub.len() {
            e[i + 1] = sub[i];
        }
        for i in 0..ev_rows {
            ev[(i, i)] = 1.0;
        }

        let mut iter: Size = 0;

        for k in (1..n).rev() {
            while !Self::off_diag_is_zero(&d, &e, k) {
                let mut l = k;
                while l > 0 {
                    l -= 1;
                    if l == 0 || Self::off_diag_is_zero(&d, &e, l) {
                        break;
                    }
                }
                iter += 1;

                let mut q = d[l];
                if strategy != ShiftStrategy::NoShift {
                    let t1 = (0.25 * (d[k] * d[k] + d[k - 1] * d[k - 1]) - 0.5 * d[k - 1] * d[k]
                        + e[k] * e[k])
                        .sqrt();
                    let t2 = f64::midpoint(d[k], d[k - 1]);

                    let lambda = if (t2 + t1 - d[k]).abs() < (t2 - t1 - d[k]).abs() {
                        t2 + t1
                    } else {
                        t2 - t1
                    };

                    if strategy == ShiftStrategy::CloseEigenValue {
                        q -= lambda;
                    } else {
                        q -= (if k == n - 1 { 1.25 } else { 1.0 }) * lambda;
                    }
                }

                // QR transformation
                let mut sine = 1.0;
                let mut cosine = 1.0;
                let mut u = 0.0;

                let mut recover_underflow = false;
                for i in (l + 1)..=k {
                    if recover_underflow {
                        break;
                    }
                    let h = cosine * e[i];
                    let p = sine * e[i];

                    e[i - 1] = (p * p + q * q).sqrt();
                    if e[i - 1] == 0.0 {
                        // recover from underflow
                        d[i - 1] -= u;
                        e[l] = 0.0;
                        recover_underflow = true;
                    } else {
                        sine = p / e[i - 1];
                        cosine = q / e[i - 1];

                        let g = d[i - 1] - u;
                        let t = (d[i] - g) * sine + 2.0 * cosine * h;

                        u = sine * t;
                        d[i - 1] = g + u;
                        q = cosine * t - h;

                        for j in 0..ev_rows {
                            let tmp = ev[(j, i - 1)];
                            ev[(j, i - 1)] = sine * ev[(j, i)] + cosine * tmp;
                            ev[(j, i)] = cosine * ev[(j, i)] - sine * tmp;
                        }
                    }
                }

                if !recover_underflow {
                    d[k] -= u;
                    e[k] = q;
                    e[l] = 0.0;
                }
            }
        }

        // Sort (eigenvalues, eigenvectors) in descending order.
        let mut temp: Vec<(Real, Vec<Real>)> = (0..n)
            .map(|i| {
                let col: Vec<Real> = (0..ev_rows).map(|j| ev[(j, i)]).collect();
                (d[i], col)
            })
            .collect();
        temp.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (i, (val, col)) in temp.iter().enumerate() {
            d[i] = *val;
            let sign = if ev_rows > 0 && col[0] < 0.0 {
                -1.0
            } else {
                1.0
            };
            for (j, &c) in col.iter().enumerate() {
                ev[(j, i)] = sign * c;
            }
        }

        Ok(Self { iter, d, ev })
    }

    /// Convenience constructor using QuantLib's defaults:
    /// [`EigenVectorCalculation::WithEigenVector`] and [`ShiftStrategy::CloseEigenValue`].
    pub fn with_defaults(diag: &Array, sub: &Array) -> Result<Self> {
        Self::new(
            diag,
            sub,
            EigenVectorCalculation::WithEigenVector,
            ShiftStrategy::CloseEigenValue,
        )
    }

    /// Returns the eigenvalues in descending order.
    pub fn eigenvalues(&self) -> &Array {
        &self.d
    }

    /// Returns the eigenvector matrix (columns are eigenvectors).
    pub fn eigenvectors(&self) -> &Matrix {
        &self.ev
    }

    /// Returns the total number of QR iterations performed.
    pub fn iterations(&self) -> Size {
        self.iter
    }

    #[inline]
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    fn off_diag_is_zero(d: &Array, e: &Array, k: Size) -> bool {
        let diag_sum = d[k - 1].abs() + d[k].abs();
        diag_sum == diag_sum + e[k].abs()
    }
}
