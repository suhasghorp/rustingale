//! Linear combinations of Student-t variables
//! (`ql/experimental/math/convolvedstudentt.{hpp,cpp}`).

use std::f64::consts::PI;

use rustingale_core::{Integer, Natural, Probability, QlError, Real, Result, ql_require};
use rustingale_math::functions::Factorial;
use rustingale_math::solvers1d::Brent;

/// Distribution of a linear combination of independent Student-t variables
/// of odd order (`QuantLib::CumulativeBehrensFisher` and
/// `InverseCumulativeBehrensFisher`).
///
/// The characteristic function of a t variable of odd order is a polynomial
/// times an exponential, so that of the combination is too, and inverting it
/// (Gil-Pelaez) gives the distribution in closed form. See V. Witkovsky,
/// Journal of Statistical Planning and Inference 94 (2001), 1-13.
#[derive(Debug, Clone, PartialEq)]
pub struct BehrensFisherDistribution {
    /// Coefficients of the characteristic function's polynomial, the `k`-th
    /// times `k!`.
    coefficients: Vec<Real>,
    /// Minus the rate of the characteristic function's exponential.
    decay: Real,
}

impl BehrensFisherDistribution {
    /// Distribution of the sum of t variables, given the order and the
    /// factor of each.
    ///
    /// # Errors
    /// Returns an error if there are no terms, an order is not positive and
    /// odd, or the factors are not finite or all zero.
    pub fn new(terms: &[(Integer, Real)]) -> Result<Self> {
        let mut polynomial = vec![1.0];
        let mut decay = 0.0;
        for &(order, factor) in terms {
            ql_require!(
                order > 0 && order % 2 == 1,
                "degrees of freedom ({order}) must be positive and odd"
            );
            let factor = factor.abs();
            let mut term = characteristic_polynomial(order);
            let mut power = 1.0;
            for c in &mut term {
                *c *= power;
                power *= factor;
            }
            polynomial = multiply(&polynomial, &term);
            decay += Real::from(order).sqrt() * factor;
        }
        ql_require!(
            decay > 0.0 && decay.is_finite(),
            "the factors must be finite and not all zero"
        );
        let coefficients = (0..)
            .zip(polynomial)
            .map(|(k, c): (Natural, Real)| c * Factorial::get(k))
            .collect();
        Ok(Self {
            coefficients,
            decay,
        })
    }

    /// The cumulative probability at `x`.
    pub fn cumulative(&self, x: Real) -> Probability {
        // the powers of 1 / (decay + i x)
        let mut power = (1.0, 0.0);
        let mut k = 0.0;
        let mut integral = self.coefficients[0] * (x / self.decay).atan();
        for c in &self.coefficients[1..] {
            k += 1.0;
            power = self.next_power(power, x);
            integral -= c / k * power.1;
        }
        0.5 + integral / PI
    }

    /// The probability density at `x`.
    pub fn density(&self, x: Real) -> Real {
        let mut power = (1.0, 0.0);
        let mut integral = 0.0;
        for c in &self.coefficients {
            power = self.next_power(power, x);
            integral += c * power.0;
        }
        integral / PI
    }

    /// The value with cumulative probability `p`.
    ///
    /// C++ solves between a bound that holds only for some factors and 10^6;
    /// here the bracket grows from zero until it contains the solution.
    ///
    /// # Errors
    /// Returns an error if `p` is not strictly between 0 and 1, or too close
    /// to them for the solution to be found.
    pub fn inverse_cumulative(&self, p: Probability) -> Result<Real> {
        ql_require!(
            p > 0.0 && p < 1.0,
            "probability ({p}) must be strictly between 0 and 1"
        );
        // the distribution is symmetric
        let (sign, target) = if p < 0.5 { (-1.0, 1.0 - p) } else { (1.0, p) };
        let excess = |x: Real| self.cumulative(x) - target;
        if excess(0.0) >= 0.0 {
            return Ok(0.0);
        }
        let (mut low, mut high) = (0.0, 1.0);
        while excess(high) < 0.0 {
            low = high;
            high *= 2.0;
            if high > 1.0e9 {
                return Err(QlError::InvalidArgument(format!(
                    "probability {p} is too extreme to invert"
                )));
            }
        }
        let root = Brent::new().solve_with_bracket(
            excess,
            1.0e-12 * high,
            Real::midpoint(low, high),
            low,
            high,
        )?;
        Ok(sign * root)
    }

    /// `power` divided by `decay + i x`.
    fn next_power(&self, power: (Real, Real), x: Real) -> (Real, Real) {
        let norm = self.decay * self.decay + x * x;
        let (re, im) = (self.decay / norm, -x / norm);
        (power.0 * re - power.1 * im, power.0 * im + power.1 * re)
    }
}

/// Coefficients of the polynomial in the characteristic function of the t
/// distribution of odd `order`, by recursion on the order.
fn characteristic_polynomial(order: Integer) -> Vec<Real> {
    let nu = Real::from(order);
    let mut low = vec![1.0];
    if order == 1 {
        return low;
    }
    let mut high = vec![1.0, nu.sqrt()];
    for k in 1..(order - 1) / 2 {
        let odd = 2.0 * Real::from(k);
        let mut next = multiply(&[0.0, 0.0, nu / ((odd + 1.0) * (odd - 1.0))], &low);
        for (n, h) in next.iter_mut().zip(&high) {
            *n += h;
        }
        low = std::mem::replace(&mut high, next);
    }
    high
}

/// The product of two polynomials.
fn multiply(a: &[Real], b: &[Real]) -> Vec<Real> {
    let mut product = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (p, y) in product[i..].iter_mut().zip(b) {
            *p += x * y;
        }
    }
    product
}
