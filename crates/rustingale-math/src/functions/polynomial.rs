//! Polynomial mathematical function matching `ql/math/polynomialmathfunction.{hpp,cpp}`.

use crate::functions::pascal_triangle::PascalTriangle;
use crate::{Array, Matrix, inverse};
use rustingale_core::{Real, Result, Size, Time, ql_require};

/// Polynomial function $f(t) = \sum_{i=0}^{n-1} c_i t^i$ (`QuantLib::PolynomialFunction`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PolynomialFunction {
    order: Size,
    c: Vec<Real>,
    der_c: Vec<Real>,
    pr_c: Vec<Real>,
    k: Real,
}

impl PolynomialFunction {
    /// Creates a new polynomial from coefficients `[c_0, c_1, ..., c_{n-1}]`.
    pub fn new(coeff: Vec<Real>) -> Result<Self> {
        ql_require!(!coeff.is_empty(), "empty coefficient vector");
        let order = coeff.len();
        let mut der_c = vec![0.0; order - 1];
        let mut pr_c = vec![0.0; order];

        for i in 0..order - 1 {
            pr_c[i] = coeff[i] / ((i + 1) as Real);
            der_c[i] = coeff[i + 1] * ((i + 1) as Real);
        }
        pr_c[order - 1] = coeff[order - 1] / (order as Real);

        Ok(Self {
            order,
            c: coeff,
            der_c,
            pr_c,
            k: 0.0,
        })
    }

    /// Evaluates $f(t) = \sum_{i=0}^{n-1} c_i t^i$.
    pub fn value(&self, t: Time) -> Real {
        let mut result = 0.0;
        let mut t_power = 1.0;
        for &ci in &self.c {
            result += ci * t_power;
            t_power *= t;
        }
        result
    }

    /// Evaluates the first derivative $f'(t) = \sum_{i=0}^{n-2} (i+1) c_{i+1} t^i$.
    pub fn derivative(&self, t: Time) -> Real {
        let mut result = 0.0;
        let mut t_power = 1.0;
        for &di in &self.der_c {
            result += di * t_power;
            t_power *= t;
        }
        result
    }

    /// Evaluates the indefinite integral $\int f(t)\,dt = \sum_{i=0}^{n-1} \frac{c_i}{i+1} t^{i+1} + K$.
    pub fn primitive(&self, t: Time) -> Real {
        let mut result = self.k;
        let mut t_power = t;
        for &pi in &self.pr_c {
            result += pi * t_power;
            t_power *= t;
        }
        result
    }

    /// Evaluates the definite integral $\int_{t_1}^{t_2} f(t)\,dt$.
    pub fn definite_integral(&self, t1: Time, t2: Time) -> Real {
        self.primitive(t2) - self.primitive(t1)
    }

    /// Returns the number of coefficients (order).
    pub const fn order(&self) -> Size {
        self.order
    }

    /// Returns the polynomial coefficients.
    pub fn coefficients(&self) -> &[Real] {
        &self.c
    }

    /// Returns the derivative polynomial coefficients.
    pub fn derivative_coefficients(&self) -> &[Real] {
        &self.der_c
    }

    /// Returns the primitive polynomial coefficients.
    pub fn primitive_coefficients(&self) -> &[Real] {
        &self.pr_c
    }

    fn build_eqs(&self, t: Time, t2: Time) -> Matrix {
        let dt = t2 - t;
        let mut eqs = Matrix::zeros(self.order, self.order);
        for i in 0..self.order {
            let mut tau = 1.0;
            for j in i..self.order {
                tau *= dt;
                let pascal = PascalTriangle::get(j + 1);
                eqs[(i, j)] = (tau * (pascal[i] as Real)) / ((j + 1) as Real);
            }
        }
        eqs
    }

    /// Coefficients of a `PolynomialFunction` defined as definite integral on a
    /// rolling window of length $\tau = t_2 - t$.
    pub fn definite_integral_coefficients(&self, t: Time, t2: Time) -> Vec<Real> {
        let k = Array::from_slice(&self.c);
        let eqs = self.build_eqs(t, t2);
        let coeff = &eqs * &k;
        coeff.as_slice().to_vec()
    }

    /// Coefficients of a `PolynomialFunction` defined as definite derivative on a
    /// rolling window of length $\tau = t_2 - t$.
    pub fn definite_derivative_coefficients(&self, t: Time, t2: Time) -> Result<Vec<Real>> {
        let k = Array::from_slice(&self.c);
        let eqs = self.build_eqs(t, t2);
        let inv_eqs = inverse(&eqs)?;
        let coeff = &inv_eqs * &k;
        Ok(coeff.as_slice().to_vec())
    }
}
