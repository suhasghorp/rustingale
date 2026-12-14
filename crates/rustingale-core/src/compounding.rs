//! Interest rate compounding rules matching `ql/compounding.hpp`.

use std::fmt;

/// Interest rate compounding convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Compounding {
    /// Simple interest: $1 + r t$.
    Simple = 0,
    /// Periodic compounding: $(1 + r)^t$.
    Compounded = 1,
    /// Continuous compounding: $e^{r t}$.
    Continuous = 2,
    /// Simple up to the first period, then compounded.
    SimpleThenCompounded = 3,
    /// Compounded up to the first period, then simple.
    CompoundedThenSimple = 4,
}

impl fmt::Display for Compounding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Simple => f.write_str("Simple"),
            Self::Compounded => f.write_str("Compounded"),
            Self::Continuous => f.write_str("Continuous"),
            Self::SimpleThenCompounded => f.write_str("SimpleThenCompounded"),
            Self::CompoundedThenSimple => f.write_str("CompoundedThenSimple"),
        }
    }
}
