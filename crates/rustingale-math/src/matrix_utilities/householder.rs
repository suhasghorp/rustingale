//! Householder transformation and reflection matching
//! `ql/math/matrixutilities/householder.{hpp,cpp}`.

use crate::array::{Array, dot_product, norm2};
use crate::matrix::Matrix;
use rustingale_core::{QL_EPSILON, Result, ql_require};

/// Householder transformation $H(v) x = x - 2 (v \cdot x) v$,
/// matching `QuantLib::HouseholderTransformation`.
#[derive(Debug, Clone)]
pub struct HouseholderTransformation {
    v: Array,
}

impl HouseholderTransformation {
    /// Creates a Householder transformation for vector `v`.
    pub fn new(v: Array) -> Self {
        Self { v }
    }

    /// Applies the Householder transformation to `x`: $x - 2 (v \cdot x) v$.
    pub fn apply(&self, x: &Array) -> Array {
        x - &(&self.v * (2.0 * dot_product(&self.v, x)))
    }

    /// Returns the explicit Householder reflection matrix $I - 2 y y^T$ where $y = v / \|v\|_2$.
    pub fn matrix(&self) -> Matrix {
        let y = &self.v / norm2(&self.v);
        let n = y.len();
        Matrix::from_fn(n, n, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * y[i] * y[j]
        })
    }

    /// Alias for [`Self::matrix`] matching `QuantLib::HouseholderTransformation::getMatrix`.
    pub fn get_matrix(&self) -> Matrix {
        self.matrix()
    }
}

/// Householder reflection mapping an arbitrary vector $a$ onto $\|a\|_2 e$,
/// matching `QuantLib::HouseholderReflection`.
#[derive(Debug, Clone)]
pub struct HouseholderReflection {
    e: Array,
}

impl HouseholderReflection {
    /// Creates a Householder reflection targeting unit direction `e`.
    pub fn new(e: Array) -> Self {
        Self { e }
    }

    /// Computes the unit reflection vector $v$ such that $(I - 2 v v^T) a = \|a\|_2 e$.
    pub fn reflection_vector(&self, a: &Array) -> Result<Array> {
        let na = norm2(a);
        ql_require!(na > 0.0, "vector of length zero given");

        let a_dot_e = dot_product(a, &self.e);
        let a1 = &self.e * a_dot_e;
        let a2 = a - &a1;

        if a_dot_e == 0.0 {
            let c = a - &(&self.e * na);
            return Ok(&c / norm2(&c));
        }

        let eps = dot_product(&a2, &a2) / (a_dot_e * a_dot_e);
        if eps < QL_EPSILON * QL_EPSILON {
            Ok(Array::new(a.len()))
        } else if eps < 1e-4 {
            let eps2 = eps * eps;
            let eps3 = eps * eps2;
            let eps4 = eps2 * eps2;
            let numer = &a2 - &(&a1 * (eps / 2.0 - eps2 / 8.0 + eps3 / 16.0 - 5.0 / 128.0 * eps4));
            let denom = a_dot_e * (eps + eps2 / 4.0 - eps3 / 8.0 + 5.0 / 64.0 * eps4).sqrt();
            Ok(numer / denom)
        } else {
            let c = a - &(&self.e * na);
            Ok(&c / norm2(&c))
        }
    }

    /// Applies the Householder reflection to `a`, returning $\|a\|_2 e$.
    pub fn apply(&self, a: &Array) -> Result<Array> {
        let v = self.reflection_vector(a)?;
        Ok(HouseholderTransformation::new(v).apply(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_householder_reflection_limits() {
        let e0 = Array::from_slice(&[1.0, 0.0, 0.0]);
        let refl = HouseholderReflection::new(e0.clone());
        let mut x = 10.0_f64;
        while x > 1e-50 {
            let a = Array::from_slice(&[10.0, x, 0.0]);
            let res = refl.apply(&a).unwrap();
            let expected = &e0 * (100.0 + x * x).sqrt();
            assert!((res - expected).norm2() < 1e4 * QL_EPSILON);
            x *= 0.1;
        }
    }
}
