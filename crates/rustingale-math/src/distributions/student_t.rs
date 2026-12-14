//! Student's t-distribution, cumulative distribution, and inverse cumulative distribution
//! matching `ql/math/distributions/studenttdistribution.{hpp,cpp}`.

use crate::functions::beta::incomplete_beta_default;
use crate::functions::gamma::GammaFunction;
use crate::randomnumbers::InverseCumulative;
use rustingale_core::constants::M_PI;
use rustingale_core::{
    Integer, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, close_enough, ql_require,
};
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Student's t probability density function (`QuantLib::StudentDistribution`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentDistribution {
    n: Integer,
}

impl StudentDistribution {
    /// Creates a Student's t-distribution with `n > 0` degrees of freedom.
    pub fn new(n: Integer) -> Result<Self> {
        ql_require!(n > 0, "invalid parameter for t-distribution");
        Ok(Self { n })
    }

    /// Degrees of freedom $n$.
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> Integer {
        self.n
    }

    /// Evaluates the Student's t probability density function at `x`.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        let nf = Real::from(self.n);
        let g1 = GammaFunction
            .log_value(f64::midpoint(nf, 1.0))
            .unwrap_or(0.0)
            .exp();
        let g2 = GammaFunction.log_value(0.5 * nf).unwrap_or(0.0).exp();
        let power = (1.0 + x * x / nf).powf(f64::midpoint(nf, 1.0));
        g1 / (g2 * power * (M_PI * nf).sqrt())
    }
}

/// Cumulative Student's t-distribution (`QuantLib::CumulativeStudentDistribution`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativeStudentDistribution {
    n: Integer,
}

impl CumulativeStudentDistribution {
    /// Creates a cumulative Student's t-distribution with `n > 0` degrees of freedom.
    pub fn new(n: Integer) -> Result<Self> {
        ql_require!(n > 0, "invalid parameter for t-distribution");
        Ok(Self { n })
    }

    /// Degrees of freedom $n$.
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> Integer {
        self.n
    }

    /// Evaluates the cumulative Student's t-distribution at `x`.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        let nf = Real::from(self.n);
        let xx = nf / (x * x + nf);
        let sig = if x > 0.0 { 1.0 } else { -1.0 };
        let i1 = incomplete_beta_default(0.5 * nf, 0.5, 1.0).unwrap_or(1.0);
        let i2 = incomplete_beta_default(0.5 * nf, 0.5, xx).unwrap_or(Real::NAN);
        0.5 + 0.5 * sig * (i1 - i2)
    }
}

/// Inverse cumulative Student's t-distribution (`QuantLib::InverseCumulativeStudent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseCumulativeStudent {
    n: Integer,
}

impl InverseCumulativeStudent {
    /// Creates an inverse cumulative Student's t-distribution with `n > 0` degrees of freedom.
    pub fn new(n: Integer) -> Result<Self> {
        ql_require!(n > 0, "invalid parameter for t-distribution");
        Ok(Self { n })
    }

    /// Degrees of freedom $n$.
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> Integer {
        self.n
    }

    /// Fallible version of [`Self::value`].
    pub fn try_value(&self, y: Real) -> Result<Real> {
        if y <= 0.0 || y >= 1.0 {
            if close_enough(y, 1.0) {
                return Ok(QL_MAX_REAL);
            }
            if y.abs() < QL_EPSILON {
                return Ok(QL_MIN_REAL);
            }
            return Err(QlError::InvalidArgument(format!(
                "InverseCumulativeStudent({y}) undefined: must be 0 < x < 1"
            )));
        }

        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if y == 0.5 {
            return Ok(0.0);
        }

        // Exact closed-form solutions for n = 1 (Cauchy) and n = 2.
        if self.n == 1 {
            return Ok(if y < 0.5 {
                -1.0 / (M_PI * y).tan()
            } else {
                1.0 / (M_PI * (1.0 - y)).tan()
            });
        }
        if self.n == 2 {
            return Ok((2.0 * y - 1.0) / (2.0 * y * (1.0 - y)).sqrt());
        }

        let dist = StudentsT::new(0.0, 1.0, Real::from(self.n))
            .map_err(|e| QlError::InvalidArgument(e.to_string()))?;
        Ok(dist.inverse_cdf(y))
    }

    /// Evaluates the inverse cumulative Student's t-distribution at probability `y`.
    ///
    /// # Panics
    /// Panics if `y` is outside `(0, 1)` beyond floating-point tolerance.
    #[must_use]
    pub fn value(&self, y: Real) -> Real {
        self.try_value(y).unwrap_or_else(|e| panic!("{e}"))
    }
}

impl InverseCumulative for InverseCumulativeStudent {
    #[inline]
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}
