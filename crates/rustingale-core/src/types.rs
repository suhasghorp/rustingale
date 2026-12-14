//! Core numeric type aliases and limits mirroring `ql/types.hpp` and `ql/qldefines.hpp`.

/// Signed integer number (`QL_INTEGER`).
pub type Integer = i32;

/// Large signed integer number (`QL_BIG_INTEGER`).
pub type BigInteger = i64;

/// Unsigned integer number (`Natural`).
pub type Natural = u32;

/// Large unsigned integer number (`BigNatural`).
pub type BigNatural = u64;

/// Real floating-point number (`QL_REAL`).
pub type Real = f64;

/// Decimal number.
pub type Decimal = Real;

/// Size of a container (`Size`).
pub type Size = usize;

/// Continuous quantity with 1-year units (`Time`).
pub type Time = Real;

/// Discount factor between dates (`DiscountFactor`).
pub type DiscountFactor = Real;

/// Interest rate (`Rate`).
pub type Rate = Real;

/// Spread on interest rates (`Spread`).
pub type Spread = Real;

/// Volatility (`Volatility`).
pub type Volatility = Real;

/// Probability (`Probability`).
pub type Probability = Real;

/// Largest representable negative `Integer` (`QL_MIN_INTEGER`).
pub const QL_MIN_INTEGER: Integer = Integer::MIN;

/// Largest representable positive `Integer` (`QL_MAX_INTEGER`).
pub const QL_MAX_INTEGER: Integer = Integer::MAX;

/// Largest representable negative `Real` (`QL_MIN_REAL`).
pub const QL_MIN_REAL: Real = -Real::MAX;

/// Largest representable positive `Real` (`QL_MAX_REAL`).
pub const QL_MAX_REAL: Real = Real::MAX;

/// Smallest representable positive normal `Real` (`QL_MIN_POSITIVE_REAL`).
pub const QL_MIN_POSITIVE_REAL: Real = Real::MIN_POSITIVE;

/// Machine epsilon for `Real` (`QL_EPSILON`).
pub const QL_EPSILON: Real = Real::EPSILON;
