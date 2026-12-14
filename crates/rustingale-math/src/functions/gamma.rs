//! Gamma function and cumulative gamma distribution matching
//! `ql/math/distributions/gammadistribution.{hpp,cpp}`.

use rustingale_core::constants::M_PI;
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, QlError, Real, Result, Size, ql_require};

/// Gamma function $\Gamma(z) = \int_0^{\infty} t^{z-1} e^{-t} \, dt$ (`QuantLib::GammaFunction`).
///
/// Uses Paul Godfrey's 9-term `g = 7` Lanczos approximation for full IEEE-754 double precision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GammaFunction;

const HALF_LN_2PI: Real = 0.918_938_533_204_672_7;
const LANCZOS_G: Real = 7.0;
const LANCZOS_COEFFS: [Real; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

fn log_gamma_positive(x: Real) -> Result<Real> {
    if x < 0.5 {
        // Shift into [1.0, 1.5) for full precision near x -> 0+.
        return Ok(log_gamma_positive(x + 1.0)? - x.ln());
    }
    let zm1 = x - 1.0;
    let mut ser = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        ser += c / (zm1 + (i as Real));
    }
    let t = zm1 + LANCZOS_G + 0.5;
    Ok(HALF_LN_2PI + (zm1 + 0.5) * t.ln() - t + ser.ln())
}

impl GammaFunction {
    /// Creates a new `GammaFunction` evaluator.
    pub const fn new() -> Self {
        Self
    }

    /// Evaluates $\ln \Gamma(x)$ for $x > 0$.
    pub fn log_value(&self, x: Real) -> Result<Real> {
        ql_require!(x > 0.0, "positive argument required");
        log_gamma_positive(x)
    }

    /// Evaluates $\Gamma(x)$ for any real $x$ (extended to $x < 1$ via recurrence and
    /// Euler's reflection formula).
    pub fn value(&self, x: Real) -> Real {
        if x >= 1.0 {
            // `x >= 1.0 > 0.0` so `log_value` cannot fail.
            self.log_value(x).map_or(Real::NAN, Real::exp)
        } else if x > -20.0 {
            // \Gamma(x) = \Gamma(x + 1) / x
            self.value(x + 1.0) / x
        } else {
            // \Gamma(-x) = -\pi / (\Gamma(x) * sin(\pi x) * x)
            -M_PI / (self.value(-x) * x * (M_PI * x).sin())
        }
    }
}

/// Cumulative gamma distribution (`QuantLib::CumulativeGammaDistribution`).
///
/// Evaluates the regularized lower incomplete gamma function $P(a, x)$ for shape $a > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativeGammaDistribution {
    a: Real,
}

impl CumulativeGammaDistribution {
    /// Creates a cumulative gamma distribution with shape parameter `a > 0`.
    pub fn new(a: Real) -> Result<Self> {
        ql_require!(a > 0.0, "invalid parameter for gamma distribution");
        Ok(Self { a })
    }

    /// Returns the shape parameter `a`.
    pub const fn shape(&self) -> Real {
        self.a
    }

    /// Evaluates the cumulative gamma distribution at `x`.
    pub fn value(&self, x: Real) -> Result<Real> {
        if x <= 0.0 {
            return Ok(0.0);
        }

        let gln = GammaFunction.log_value(self.a)?;

        if x < self.a + 1.0 {
            let mut ap = self.a;
            let mut del = 1.0 / self.a;
            let mut sum = del;
            for _ in 1..=100_usize {
                ap += 1.0;
                del *= x / ap;
                sum += del;
                if del.abs() < sum.abs() * 3.0e-7 {
                    return Ok(sum * (-x + self.a * x.ln() - gln).exp());
                }
            }
        } else {
            let mut b = x + 1.0 - self.a;
            let mut c = QL_MAX_REAL;
            let mut d = 1.0 / b;
            let mut h = d;
            for n in 1..=100_usize {
                let nf = n as Real;
                let an = -nf * (nf - self.a);
                b += 2.0;
                d = an * d + b;
                if d.abs() < QL_EPSILON {
                    d = QL_EPSILON;
                }
                c = b + an / c;
                if c.abs() < QL_EPSILON {
                    c = QL_EPSILON;
                }
                d = 1.0 / d;
                let del = d * c;
                h *= del;
                if (del - 1.0).abs() < QL_EPSILON {
                    return Ok(1.0 - h * (-x + self.a * x.ln() - gln).exp());
                }
            }
        }
        Err(QlError::NotConverged("too few iterations".to_string()))
    }
}

/// Evaluates $\Gamma(x)$ via [`GammaFunction`].
pub fn gamma(x: Real) -> Real {
    GammaFunction.value(x)
}

/// Evaluates $\ln \Gamma(x)$ for $x > 0$ via [`GammaFunction`].
pub fn ln_gamma(x: Real) -> Result<Real> {
    GammaFunction.log_value(x)
}

const _SIZE_CHECK: Size = 0;
