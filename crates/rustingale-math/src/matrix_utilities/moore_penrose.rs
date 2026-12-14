//! Moore-Penrose pseudoinverse matching `ql/experimental/math/moorepenroseinverse.hpp`.

use crate::matrix::Matrix;
use crate::matrix_utilities::svd::Svd;
use rustingale_core::{QL_EPSILON, Real};

/// Computes the Moore-Penrose pseudoinverse $A^+$ of a real matrix $A$ via SVD.
///
/// If `tol` is `None`, the default tolerance $\max(m, n) \cdot \varepsilon \cdot \sigma_0$
/// (matching MATLAB's `pinv` and QuantLib) is used.
pub fn moore_penrose_inverse(a: &Matrix, tol: Option<Real>) -> Matrix {
    let m = a.rows();
    let n = a.columns();
    if m == 0 || n == 0 {
        return Matrix::zeros(n, m);
    }

    let svd = Svd::new(a);
    let s = svd.singular_values();
    let k = s.len();

    let tol0 = tol.unwrap_or_else(|| (m.max(n) as Real) * QL_EPSILON * s[0].abs());

    let mut sp = Matrix::zeros(k, k);
    for i in 0..k {
        if s[i].abs() > tol0 {
            sp[(i, i)] = 1.0 / s[i];
        }
    }

    (svd.v() * &sp) * svd.u().transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Array;

    #[test]
    fn test_moore_penrose_matlab_pinv_example() {
        #[rustfmt::skip]
        let a = Matrix::from_row_slice(8, 6, &[
            64.0,  2.0,  3.0, 61.0, 60.0,  6.0,
             9.0, 55.0, 54.0, 12.0, 13.0, 51.0,
            17.0, 47.0, 46.0, 20.0, 21.0, 43.0,
            40.0, 26.0, 27.0, 37.0, 36.0, 30.0,
            32.0, 34.0, 35.0, 29.0, 28.0, 38.0,
            41.0, 23.0, 22.0, 44.0, 45.0, 19.0,
            49.0, 15.0, 14.0, 52.0, 53.0, 11.0,
             8.0, 58.0, 59.0,  5.0,  4.0, 62.0,
        ]);
        let p = moore_penrose_inverse(&a, None);
        let b = Array::from_elem(8, 260.0);
        let x = &p * &b;
        let cached = [
            1.153846153846152,
            1.461538461538463,
            1.384615384615384,
            1.384615384615385,
            1.461538461538462,
            1.153846153846152,
        ];
        for i in 0..6 {
            assert!((x[i] - cached[i]).abs() < 500.0 * QL_EPSILON);
        }
        let y = &a * &x;
        for i in 0..8 {
            assert!((y[i] - 260.0).abs() < 2000.0 * QL_EPSILON);
        }
    }
}
