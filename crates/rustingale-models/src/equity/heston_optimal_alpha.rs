//! The best contour shift for Fourier prices under the Heston model
//! (`OptimalAlpha` of `ql/pricingengines/vanilla/analytichestonengine.{hpp,cpp}`).

use num_complex::Complex64;
use rustingale_core::constants::M_PI;
use rustingale_core::{Integer, Real, Result, Size, Time, ql_require};
use rustingale_math::optimization::brent_minimum;
use rustingale_math::solvers1d::Brent;

use super::heston_control_variate::HestonParameters;

/// Half the bits of a double: what a minimum can be resolved to.
const BITS: i32 = 26;

/// `2^-26`, the solver's accuracy and the distance kept from the poles.
const EPSILON: Real = 1.490_116_119_384_765_6e-8;

const MAX_EVALUATIONS: Size = 1_000;

/// Finds the contour shift at which the integrand of a Heston price is the
/// smallest (`QuantLib::AnalyticHestonEngine::OptimalAlpha`), following
/// Andersen and Lake, *Robust High-Precision Option Pricing by Fourier
/// Transforms* (2018).
///
/// The shift lies between the poles at 0 and -1, or beyond them up to where
/// the moments of the spot explode.
#[derive(Debug, Clone)]
pub struct OptimalAlpha {
    t: Time,
    forward: Real,
    parameters: HestonParameters,
    /// Where the discriminant of the moments changes sign.
    k_minus: Real,
    k_plus: Real,
}

impl OptimalAlpha {
    /// For options maturing at `t` on an underlying with the given forward.
    #[must_use]
    pub fn new(t: Time, forward: Real, parameters: HestonParameters) -> Self {
        let mut result = Self {
            t,
            forward,
            parameters,
            k_minus: 0.0,
            k_plus: 0.0,
        };
        result.k_minus = result.k(0.0, -1);
        result.k_plus = result.k(0.0, 1);
        result
    }

    /// The best shift for `strike`: the better of those on the two sides,
    /// or -0.5 if they can't be found.
    #[must_use]
    pub fn optimal(&self, strike: Real) -> Real {
        match (self.smaller_minus_one(strike), self.greater_zero(strike)) {
            (Ok((below, size_below)), Ok((above, size_above))) => {
                if size_below < size_above {
                    below
                } else {
                    above
                }
            }
            _ => -0.5,
        }
    }

    /// The best shift above 0, and the logarithm of the integrand's size
    /// there (C++ `alphaGreaterZero`).
    ///
    /// # Errors
    /// Returns an error if [`Self::max`] fails.
    pub fn greater_zero(&self, strike: Real) -> Result<(Real, Real)> {
        let upper = (2.0 * EPSILON).max((1.0 - 1e-6) * self.max()?);
        Ok(self.minimum(EPSILON, upper, strike))
    }

    /// The best shift below -1, and the logarithm of the integrand's size
    /// there (C++ `alphaSmallerMinusOne`).
    ///
    /// # Errors
    /// Returns an error if [`Self::min`] fails.
    pub fn smaller_minus_one(&self, strike: Real) -> Result<(Real, Real)> {
        let lower = (-1.0 - 1e-6_f64).min(-1.0 + (1.0 - 1e-6) * (self.min()? + 1.0));
        Ok(self.minimum(lower, -1.0 - EPSILON, strike))
    }

    /// The largest shift for which the spot's moment exists (C++
    /// `alphaMax`).
    ///
    /// # Errors
    /// Returns an error if the moments' explosion time cannot be inverted.
    pub fn max(&self) -> Result<Real> {
        let HestonParameters {
            kappa, sigma, rho, ..
        } = self.parameters;
        let edge = 1e-8;
        let above = |x: Real| {
            let k = self.k(x, 1);
            (
                f64::midpoint(self.k_plus, k),
                (1.0 + edge) * self.k_plus,
                (1.0 - edge) * k,
            )
        };
        let slope = kappa - sigma * rho;
        let (guess, lower, upper) = if slope > 0.0 {
            above(2.0 * M_PI)
        } else if slope < 0.0 && self.t >= -2.0 / (kappa - sigma * rho * self.k_plus) {
            (
                f64::midpoint(1.0, self.k_plus),
                1.0 + edge,
                (1.0 - edge) * self.k_plus,
            )
        } else {
            above(M_PI)
        };
        let alpha = self.solve(guess, lower, upper)?;
        ql_require!(alpha >= 0.0, "alpha max must be larger than zero");
        Ok(alpha)
    }

    /// The smallest shift for which the spot's moment exists (C++
    /// `alphaMin`).
    ///
    /// # Errors
    /// Returns an error if the moments' explosion time cannot be inverted.
    pub fn min(&self) -> Result<Real> {
        let k = self.k(2.0 * M_PI, -1);
        let edge = 1e-8;
        let alpha = self.solve(
            f64::midpoint(k, self.k_minus),
            (1.0 - edge) * k,
            (1.0 + edge) * self.k_minus,
        )?;
        ql_require!(alpha <= -1.0, "alpha min must be smaller than minus one");
        Ok(alpha)
    }

    /// The shift whose moment explodes at the maturity.
    fn solve(&self, guess: Real, lower: Real, upper: Real) -> Result<Real> {
        let order = Brent::new().solve_with_bracket(
            |k| self.explosion_time(k) - self.t,
            EPSILON,
            guess,
            lower,
            upper,
        )?;
        Ok(order - 1.0)
    }

    fn minimum(&self, lower: Real, upper: Real, strike: Real) -> (Real, Real) {
        let frequency = (self.forward / strike).ln();
        brent_minimum(
            |alpha| {
                let z = Complex64::new(0.0, -(alpha + 1.0));
                self.parameters.ln_chf(z, self.t).re - (alpha * (alpha + 1.0)).ln()
                    + alpha * frequency
            },
            lower,
            upper,
            BITS,
            MAX_EVALUATIONS,
        )
    }

    /// The time at which the spot's moment of order `k` explodes (C++ `M`).
    #[must_use]
    pub fn explosion_time(&self, k: Real) -> Time {
        let HestonParameters {
            kappa, sigma, rho, ..
        } = self.parameters;
        let beta = kappa - sigma * rho * k;
        let discriminant = beta * beta - sigma * sigma * k * (k - 1.0);
        if k >= self.k_minus && k <= self.k_plus {
            let d = discriminant.sqrt();
            ((beta - d) / (beta + d)).ln() / d
        } else {
            let d = (-discriminant).sqrt();
            let turn = if beta > 0.0 { M_PI } else { 0.0 };
            2.0 / d * (turn - (d / beta).atan())
        }
    }

    /// The order of the moment whose discriminant is `-(x / t)^2`, on the
    /// side given by `sign` (C++ `k`).
    fn k(&self, x: Real, sign: Integer) -> Real {
        let HestonParameters {
            kappa, sigma, rho, ..
        } = self.parameters;
        let b = sigma - 2.0 * rho * kappa;
        let rho_bar2 = 1.0 - rho * rho;
        let root = (b * b + 4.0 * (kappa * kappa + x * x / (self.t * self.t)) * rho_bar2).sqrt();
        (b + Real::from(sign) * root) / (2.0 * sigma * rho_bar2)
    }
}
