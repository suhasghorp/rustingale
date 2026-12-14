//! Normal, cumulative normal, and inverse cumulative normal distributions
//! matching `ql/math/distributions/normaldistribution.{hpp,cpp}`.

use crate::error_function::ErrorFunction;
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, close_enough};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

const M_SQRT_2: Real = FRAC_1_SQRT_2;
const M_1_SQRTPI: Real = 0.5 * FRAC_2_SQRT_PI;

/// Normal probability density function (`QuantLib::NormalDistribution`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NormalDistribution {
    average: Real,
    sigma: Real,
    normalization_factor: Real,
    denominator: Real,
    der_normalization_factor: Real,
}

/// Alias matching `QuantLib::GaussianDistribution`.
pub type GaussianDistribution = NormalDistribution;

impl Default for NormalDistribution {
    fn default() -> Self {
        Self::standard()
    }
}

impl NormalDistribution {
    /// Creates a standard normal distribution ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
            normalization_factor: M_SQRT_2 * M_1_SQRTPI,
            denominator: 2.0,
            der_normalization_factor: 1.0,
        }
    }

    /// Creates a normal distribution with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be greater than 0.0 ({sigma} not allowed)"
            )));
        }
        let der_normalization_factor = sigma * sigma;
        Ok(Self {
            average,
            sigma,
            normalization_factor: M_SQRT_2 * M_1_SQRTPI / sigma,
            denominator: 2.0 * der_normalization_factor,
            der_normalization_factor,
        })
    }

    /// Mean $\mu$.
    #[must_use]
    pub const fn average(&self) -> Real {
        self.average
    }

    /// Standard deviation $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Evaluates the normal PDF at `x`.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        let deltax = x - self.average;
        let exponent = -(deltax * deltax) / self.denominator;
        if exponent <= -690.0 {
            0.0
        } else {
            self.normalization_factor * exponent.exp()
        }
    }

    /// Evaluates the first derivative of the normal PDF at `x`.
    #[must_use]
    pub fn derivative(&self, x: Real) -> Real {
        let density = self.value(x);
        if density == 0.0 {
            0.0
        } else {
            (density * (self.average - x)) / self.der_normalization_factor
        }
    }
}

/// Cumulative normal distribution (`QuantLib::CumulativeNormalDistribution`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativeNormalDistribution {
    average: Real,
    sigma: Real,
    gaussian: NormalDistribution,
    error_function: ErrorFunction,
}

impl Default for CumulativeNormalDistribution {
    fn default() -> Self {
        Self::standard()
    }
}

impl CumulativeNormalDistribution {
    /// Creates a standard cumulative normal distribution ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
            gaussian: NormalDistribution::standard(),
            error_function: ErrorFunction::new(),
        }
    }

    /// Creates a cumulative normal distribution with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be greater than 0.0 ({sigma} not allowed)"
            )));
        }
        Ok(Self {
            average,
            sigma,
            gaussian: NormalDistribution::standard(),
            error_function: ErrorFunction::new(),
        })
    }

    /// Evaluates the cumulative probability $F(z)$.
    #[must_use]
    pub fn value(&self, z: Real) -> Real {
        let z = (z - self.average) / self.sigma;
        let mut result = f64::midpoint(1.0, self.error_function.value(z * M_SQRT_2));
        if result <= 1e-8 {
            // Asymptotic expansion for very negative z (Abramowitz & Stegun 26.2.12).
            let mut sum = 1.0;
            let zsqr = z * z;
            let mut i = 1.0;
            let mut g = 1.0;
            let mut a = QL_MAX_REAL;
            loop {
                let lasta = a;
                let x = (4.0 * i - 3.0) / zsqr;
                let y = x * ((4.0 * i - 1.0) / zsqr);
                a = g * (x - y);
                sum -= a;
                g *= y;
                i += 1.0;
                a = a.abs();
                if !(lasta > a && a >= (sum * QL_EPSILON).abs()) {
                    break;
                }
            }
            result = -self.gaussian.value(z) / z * sum;
        }
        result
    }

    /// Evaluates the derivative $F'(x)$ (the normal density).
    #[must_use]
    pub fn derivative(&self, x: Real) -> Real {
        let xn = (x - self.average) / self.sigma;
        self.gaussian.value(xn) / self.sigma
    }
}

/// Inverse cumulative normal distribution using Acklam's approximation
/// (`QuantLib::InverseCumulativeNormal`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseCumulativeNormal {
    average: Real,
    sigma: Real,
}

/// Alias matching `QuantLib::InvCumulativeNormalDistribution`.
pub type InvCumulativeNormalDistribution = InverseCumulativeNormal;

const A1: Real = -3.969683028665376e+01;
const A2: Real = 2.209460984245205e+02;
const A3: Real = -2.759285104469687e+02;
const A4: Real = 1.383577518672690e+02;
const A5: Real = -3.066479806614716e+01;
const A6: Real = 2.506628277459239e+00;

const B1: Real = -5.447609879822406e+01;
const B2: Real = 1.615858368580409e+02;
const B3: Real = -1.556989798598866e+02;
const B4: Real = 6.680131188771972e+01;
const B5: Real = -1.328068155288572e+01;

const C1: Real = -7.784894002430293e-03;
const C2: Real = -3.223964580411365e-01;
const C3: Real = -2.400758277161838e+00;
const C4: Real = -2.549732539343734e+00;
const C5: Real = 4.374664141464968e+00;
const C6: Real = 2.938163982698783e+00;

const D1: Real = 7.784695709041462e-03;
const D2: Real = 3.224671290700398e-01;
const D3: Real = 2.445134137142996e+00;
const D4: Real = 3.754408661907416e+00;

const X_LOW: Real = 0.02425;
const X_HIGH: Real = 1.0 - X_LOW;

impl Default for InverseCumulativeNormal {
    fn default() -> Self {
        Self::standard()
    }
}

impl InverseCumulativeNormal {
    /// Creates a standard inverse cumulative normal ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
        }
    }

    /// Creates an inverse cumulative normal with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be greater than 0.0 ({sigma} not allowed)"
            )));
        }
        Ok(Self { average, sigma })
    }

    /// Evaluates $F^{-1}(x)$ for `0 < x < 1`.
    ///
    /// # Panics
    /// Panics if `x` is outside `(0, 1)` beyond floating-point tolerance (matching QuantLib's `QL_FAIL`).
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        self.average + self.sigma * Self::standard_value(x)
    }

    /// Evaluates the standard normal quantile $\Phi^{-1}(x)$ using Acklam's approximation.
    ///
    /// # Panics
    /// Panics if `x` is outside `(0, 1)` beyond floating-point tolerance.
    #[must_use]
    pub fn standard_value(x: Real) -> Real {
        if (X_LOW..=X_HIGH).contains(&x) {
            let z = x - 0.5;
            let r = z * z;
            (((((A1 * r + A2) * r + A3) * r + A4) * r + A5) * r + A6) * z
                / (((((B1 * r + B2) * r + B3) * r + B4) * r + B5) * r + 1.0)
        } else {
            Self::tail_value(x)
        }
    }

    /// Fallible version of [`Self::value`].
    pub fn try_value(&self, x: Real) -> Result<Real> {
        let z = Self::try_standard_value(x)?;
        Ok(self.average + self.sigma * z)
    }

    /// Fallible version of [`Self::standard_value`].
    pub fn try_standard_value(x: Real) -> Result<Real> {
        if !(x > 0.0 && x < 1.0) {
            if !x.is_finite() {
                return Err(QlError::InvalidArgument(format!(
                    "InverseCumulativeNormal({x}) undefined: must be 0 < x < 1"
                )));
            }
            if close_enough(x, 1.0) {
                return Ok(QL_MAX_REAL);
            }
            if x.abs() < QL_EPSILON {
                return Ok(QL_MIN_REAL);
            }
            return Err(QlError::InvalidArgument(format!(
                "InverseCumulativeNormal({x}) undefined: must be 0 < x < 1"
            )));
        }
        Ok(Self::standard_value(x))
    }

    #[cold]
    fn tail_value(x: Real) -> Real {
        if !(x > 0.0 && x < 1.0) {
            if x.is_finite() && close_enough(x, 1.0) {
                return QL_MAX_REAL;
            }
            if x.is_finite() && x.abs() < QL_EPSILON {
                return QL_MIN_REAL;
            }
            panic!("InverseCumulativeNormal({x}) undefined: must be 0 < x < 1");
        }
        if x < X_LOW {
            let z = (-2.0 * x.ln()).sqrt();
            (((((C1 * z + C2) * z + C3) * z + C4) * z + C5) * z + C6)
                / ((((D1 * z + D2) * z + D3) * z + D4) * z + 1.0)
        } else {
            let z = (-2.0 * (1.0 - x).ln()).sqrt();
            -(((((C1 * z + C2) * z + C3) * z + C4) * z + C5) * z + C6)
                / ((((D1 * z + D2) * z + D3) * z + D4) * z + 1.0)
        }
    }
}

/// Moro inverse cumulative normal distribution (`QuantLib::MoroInverseCumulativeNormal`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoroInverseCumulativeNormal {
    average: Real,
    sigma: Real,
}

const MA0: Real = 2.50662823884;
const MA1: Real = -18.61500062529;
const MA2: Real = 41.39119773534;
const MA3: Real = -25.44106049637;

const MB0: Real = -8.47351093090;
const MB1: Real = 23.08336743743;
const MB2: Real = -21.06224101826;
const MB3: Real = 3.13082909833;

const MC0: Real = 0.3374754822726147;
const MC1: Real = 0.9761690190917186;
const MC2: Real = 0.1607979714918209;
const MC3: Real = 0.0276438810333863;
const MC4: Real = 0.0038405729373609;
const MC5: Real = 0.0003951896511919;
const MC6: Real = 0.0000321767881768;
const MC7: Real = 0.0000002888167364;
const MC8: Real = 0.0000003960315187;

impl Default for MoroInverseCumulativeNormal {
    fn default() -> Self {
        Self::standard()
    }
}

impl MoroInverseCumulativeNormal {
    /// Creates a standard Moro inverse cumulative normal ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
        }
    }

    /// Creates a Moro inverse cumulative normal with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be finite and greater than 0.0 ({sigma} not allowed)"
            )));
        }
        Ok(Self { average, sigma })
    }

    /// Evaluates $F^{-1}(x)$ for `0 < x < 1`.
    ///
    /// # Panics
    /// Panics if `x <= 0.0` or `x >= 1.0` or `x` is `NaN`.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        assert!(
            x > 0.0 && x < 1.0,
            "MoroInverseCumulativeNormal({x}) undefined: must be 0<x<1"
        );
        self.eval_unchecked(x)
    }

    /// Fallible version of [`Self::value`].
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidArgument`] unless `0.0 < x < 1.0`.
    pub fn try_value(&self, x: Real) -> Result<Real> {
        if !(x > 0.0 && x < 1.0) {
            return Err(QlError::InvalidArgument(format!(
                "MoroInverseCumulativeNormal({x}) undefined: must be 0<x<1"
            )));
        }
        Ok(self.eval_unchecked(x))
    }

    fn eval_unchecked(&self, x: Real) -> Real {
        let temp = x - 0.5;
        let result = if temp.abs() < 0.42 {
            let r = temp * temp;
            temp * (((MA3 * r + MA2) * r + MA1) * r + MA0)
                / ((((MB3 * r + MB2) * r + MB1) * r + MB0) * r + 1.0)
        } else {
            let mut r = if x < 0.5 { x } else { 1.0 - x };
            r = (-r.ln()).ln();
            let val = MC0
                + r * (MC1
                    + r * (MC2
                        + r * (MC3 + r * (MC4 + r * (MC5 + r * (MC6 + r * (MC7 + r * MC8)))))));
            if x < 0.5 { -val } else { val }
        };
        self.average + result * self.sigma
    }
}

/// High-precision inverse cumulative normal distribution (`QuantLib::MaddockInverseCumulativeNormal`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaddockInverseCumulativeNormal {
    average: Real,
    sigma: Real,
}

impl Default for MaddockInverseCumulativeNormal {
    fn default() -> Self {
        Self::standard()
    }
}

impl MaddockInverseCumulativeNormal {
    /// Creates a standard Maddock inverse cumulative normal ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
        }
    }

    /// Creates a Maddock inverse cumulative normal with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be greater than 0.0 ({sigma} not allowed)"
            )));
        }
        Ok(Self { average, sigma })
    }

    /// Evaluates $F^{-1}(x)$ to full `f64` machine precision.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        // Start from Acklam's ~1e-9 approximation and refine with Halley's method
        // using full-precision libm::erfc for machine-epsilon accuracy across the entire domain.
        if x <= 0.0 {
            return Real::NEG_INFINITY;
        }
        if x >= 1.0 {
            return Real::INFINITY;
        }
        let mut z = InverseCumulativeNormal::standard_value(x);
        // Two Halley steps guarantee full 53-bit precision even in extreme tails.
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        for _ in 0..2 {
            let cdf = if z < 0.0 {
                0.5 * libm::erfc(-z * FRAC_1_SQRT_2)
            } else {
                1.0 - 0.5 * libm::erfc(z * FRAC_1_SQRT_2)
            };
            let err = cdf - x;
            let pdf_inv = sqrt_2pi * (0.5 * z * z).exp();
            let u = err * pdf_inv;
            let denom = 1.0 + 0.5 * z * u;
            if denom.is_finite() && denom != 0.0 {
                let step = u / denom;
                if step.is_finite() {
                    z -= step;
                }
            }
        }
        self.average + self.sigma * z
    }
}

/// High-precision cumulative normal distribution (`QuantLib::MaddockCumulativeNormal`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaddockCumulativeNormal {
    average: Real,
    sigma: Real,
}

impl Default for MaddockCumulativeNormal {
    fn default() -> Self {
        Self::standard()
    }
}

impl MaddockCumulativeNormal {
    /// Creates a standard Maddock cumulative normal ($\mu = 0, \sigma = 1$).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            average: 0.0,
            sigma: 1.0,
        }
    }

    /// Creates a Maddock cumulative normal with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "sigma must be greater than 0.0 ({sigma} not allowed)"
            )));
        }
        Ok(Self { average, sigma })
    }

    /// Evaluates $F(x)$ to full `f64` machine precision.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        let z = (x - self.average) / self.sigma;
        if z < 0.0 {
            0.5 * libm::erfc(-z * FRAC_1_SQRT_2)
        } else {
            1.0 - 0.5 * libm::erfc(z * FRAC_1_SQRT_2)
        }
    }
}
