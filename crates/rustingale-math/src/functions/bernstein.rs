//! Bernstein polynomials matching `ql/math/bernsteinpolynomial.{hpp,cpp}`.

use crate::functions::factorial::Factorial;
use rustingale_core::{Natural, Real};

/// Bernstein polynomial evaluator (`QuantLib::BernsteinPolynomial`).
///
/// Computes $B_{i,n}(x) = \binom{n}{i} x^i (1 - x)^{n-i}$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BernsteinPolynomial;

impl BernsteinPolynomial {
    /// Evaluates the Bernstein basis polynomial $B_{i,n}(x)$.
    pub fn get(i: Natural, n: Natural, x: Real) -> Real {
        let coeff = Factorial::get(n) / (Factorial::get(n - i) * Factorial::get(i));
        coeff * x.powi(i as i32) * (1.0 - x).powi((n - i) as i32)
    }
}
