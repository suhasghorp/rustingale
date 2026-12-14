//! Decimal rounding conventions matching `ql/math/rounding.hpp` and `ql/math/rounding.cpp`.

use crate::types::{Decimal, Integer, Real};
use std::fmt;

/// Rounding method following the OMG specification used by QuantLib.
///
/// Note that, as in QuantLib C++, `Floor` rounds positive numbers up (away from zero)
/// and negative numbers down (towards zero), whereas `Ceiling` rounds positive numbers
/// down (towards zero) and negative numbers up (away from zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RoundingType {
    /// Do not round; return the number unmodified.
    #[default]
    None,
    /// Round up away from zero whenever any fractional part remains past `precision`.
    Up,
    /// Truncate all decimal places past `precision`.
    Down,
    /// Round away from zero if the first dropped digit is `>= digit` (OMG round-up).
    Closest,
    /// Round positive numbers using the OMG round-up rule and truncate negative numbers.
    Floor,
    /// Truncate positive numbers and round negative numbers using the OMG round-up rule.
    Ceiling,
}

impl fmt::Display for RoundingType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::None => "None",
            Self::Up => "Up",
            Self::Down => "Down",
            Self::Closest => "Closest",
            Self::Floor => "Floor",
            Self::Ceiling => "Ceiling",
        };
        f.write_str(name)
    }
}

/// Basic decimal rounding supporting up to 16 decimal places via a fast lookup table
/// (and falling back to `10.0_f64.powi(precision)` outside `[0, 16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rounding {
    precision: Integer,
    method: RoundingType,
    digit: Integer,
}

impl Default for Rounding {
    /// Returns a no-op rounding rule (`RoundingType::None`).
    fn default() -> Self {
        Self::none()
    }
}

impl Rounding {
    /// Creates a rounding rule with explicit precision, method, and threshold digit.
    pub const fn new(precision: Integer, rounding_type: RoundingType, digit: Integer) -> Self {
        Self {
            precision,
            method: rounding_type,
            digit,
        }
    }

    /// Creates a no-op rounding rule.
    pub const fn none() -> Self {
        Self {
            precision: 0,
            method: RoundingType::None,
            digit: 5,
        }
    }

    /// Creates a closest-rounding rule with default rounding digit 5 (`ClosestRounding`).
    pub const fn closest(precision: Integer) -> Self {
        Self::new(precision, RoundingType::Closest, 5)
    }

    /// Creates a closest-rounding rule with a custom threshold digit.
    pub const fn closest_with_digit(precision: Integer, digit: Integer) -> Self {
        Self::new(precision, RoundingType::Closest, digit)
    }

    /// Creates an upward-rounding rule (`UpRounding`).
    pub const fn up(precision: Integer) -> Self {
        Self::new(precision, RoundingType::Up, 5)
    }

    /// Creates an upward-rounding rule with a custom digit field.
    pub const fn up_with_digit(precision: Integer, digit: Integer) -> Self {
        Self::new(precision, RoundingType::Up, digit)
    }

    /// Creates a downward/truncating rounding rule (`DownRounding`).
    pub const fn down(precision: Integer) -> Self {
        Self::new(precision, RoundingType::Down, 5)
    }

    /// Creates a downward rounding rule with a custom digit field.
    pub const fn down_with_digit(precision: Integer, digit: Integer) -> Self {
        Self::new(precision, RoundingType::Down, digit)
    }

    /// Creates a floor truncation rule (`FloorTruncation`) with default digit 5.
    pub const fn floor(precision: Integer) -> Self {
        Self::new(precision, RoundingType::Floor, 5)
    }

    /// Creates a floor truncation rule with a custom threshold digit.
    pub const fn floor_with_digit(precision: Integer, digit: Integer) -> Self {
        Self::new(precision, RoundingType::Floor, digit)
    }

    /// Creates a ceiling truncation rule (`CeilingTruncation`) with default digit 5.
    pub const fn ceiling(precision: Integer) -> Self {
        Self::new(precision, RoundingType::Ceiling, 5)
    }

    /// Creates a ceiling truncation rule with a custom threshold digit.
    pub const fn ceiling_with_digit(precision: Integer, digit: Integer) -> Self {
        Self::new(precision, RoundingType::Ceiling, digit)
    }

    /// Returns the number of decimal places.
    pub const fn precision(&self) -> Integer {
        self.precision
    }

    /// Returns the rounding method.
    pub const fn rounding_type(&self) -> RoundingType {
        self.method
    }

    /// Returns the rounding threshold digit.
    pub const fn rounding_digit(&self) -> Integer {
        self.digit
    }

    /// Applies this rounding rule to `value`, matching QuantLib's `Rounding::operator()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustingale_core::Rounding;
    ///
    /// let rule = Rounding::closest(2);
    /// assert_eq!(rule.round(1.236), 1.24);
    /// ```
    #[must_use]
    pub fn round(&self, value: Decimal) -> Decimal {
        if self.method == RoundingType::None || !value.is_finite() {
            return value;
        }

        let mult = fast_pow10(self.precision);
        let scaled = value.abs() * mult;
        if !mult.is_finite() || mult == 0.0 || !scaled.is_finite() {
            return value;
        }
        let neg = value < 0.0;
        let mod_val = scaled.fract();
        let mut lvalue = scaled.trunc();

        match self.method {
            RoundingType::None => unreachable!(),
            RoundingType::Down => {}
            RoundingType::Up => {
                if mod_val != 0.0 {
                    lvalue += 1.0;
                }
            }
            RoundingType::Closest => {
                if mod_val >= (f64::from(self.digit) / 10.0) {
                    lvalue += 1.0;
                }
            }
            RoundingType::Floor => {
                if !neg && mod_val >= (f64::from(self.digit) / 10.0) {
                    lvalue += 1.0;
                }
            }
            RoundingType::Ceiling => {
                if neg && mod_val >= (f64::from(self.digit) / 10.0) {
                    lvalue += 1.0;
                }
            }
        }

        let result = lvalue / mult;
        if neg { -result } else { result }
    }
}

#[inline]
fn fast_pow10(precision: Integer) -> Real {
    const POW10_LUT: [Real; 17] = [
        1.0e0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11,
        1.0e12, 1.0e13, 1.0e14, 1.0e15, 1.0e16,
    ];
    if let Ok(idx) = usize::try_from(precision)
        && idx < POW10_LUT.len()
    {
        return POW10_LUT[idx];
    }
    10.0_f64.powi(precision)
}
