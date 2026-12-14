//! Mathematical constants matching `ql/mathconstants.hpp`.

use crate::types::Real;

/// Euler's number $e$.
pub const M_E: Real = std::f64::consts::E;

/// $\log_2(e)$.
pub const M_LOG2E: Real = std::f64::consts::LOG2_E;

/// $\log_{10}(e)$.
pub const M_LOG10E: Real = std::f64::consts::LOG10_E;

/// $1 / \ln(10) = \log_{10}(e)$.
pub const M_IVLN10: Real = std::f64::consts::LOG10_E;

/// $\ln(2)$.
pub const M_LN2: Real = std::f64::consts::LN_2;

/// $\ln(2)$ alias (`M_LOG2_E` in `ql/mathconstants.hpp`).
pub const M_LOG2_E: Real = std::f64::consts::LN_2;

/// $\ln(10)$.
pub const M_LN10: Real = std::f64::consts::LN_10;

/// $\pi$.
pub const M_PI: Real = std::f64::consts::PI;

/// $2\pi$.
pub const M_TWOPI: Real = std::f64::consts::TAU;

/// $\pi / 2$.
pub const M_PI_2: Real = std::f64::consts::FRAC_PI_2;

/// $\pi / 4$.
pub const M_PI_4: Real = std::f64::consts::FRAC_PI_4;

/// $3\pi / 4$.
pub const M_3PI_4: Real = 2.356_194_490_192_345;

/// $\sqrt{\pi}$.
pub const M_SQRTPI: Real = 1.772_453_850_905_516;

/// $1 / \pi$.
pub const M_1_PI: Real = std::f64::consts::FRAC_1_PI;

/// $2 / \pi$.
pub const M_2_PI: Real = std::f64::consts::FRAC_2_PI;

/// $1 / \sqrt{\pi}$.
pub const M_1_SQRTPI: Real = 0.564_189_583_547_756_3;

/// $2 / \sqrt{\pi}$.
pub const M_2_SQRTPI: Real = std::f64::consts::FRAC_2_SQRT_PI;

/// $\sqrt{2}$.
pub const M_SQRT2: Real = std::f64::consts::SQRT_2;

/// $1 / \sqrt{2}$.
pub const M_SQRT_2: Real = std::f64::consts::FRAC_1_SQRT_2;

/// $1 / \sqrt{2}$ (`M_SQRT1_2`).
pub const M_SQRT1_2: Real = std::f64::consts::FRAC_1_SQRT_2;

/// Low part of $\ln(2)$ split (`M_LN2LO`).
pub const M_LN2LO: Real = 1.908_214_929_270_587_7e-10;

/// High part of $\ln(2)$ split (`M_LN2HI`).
pub const M_LN2HI: Real = 6.931_471_803_691_238e-1;

/// $\sqrt{3}$.
pub const M_SQRT3: Real = 1.732_050_807_568_877_2;

/// $1 / \ln(2)$.
pub const M_INVLN2: Real = std::f64::consts::LOG2_E;
