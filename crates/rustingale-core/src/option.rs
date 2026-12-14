//! Option type enumeration matching `Option::Type` in `ql/option.hpp`.

use crate::types::Real;
use std::fmt;

/// Option exercise direction (`Call` or `Put`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OptionType {
    /// Put option (`-1`).
    Put = -1,
    /// Call option (`+1`).
    Call = 1,
}

impl OptionType {
    /// Returns `+1.0` for [`OptionType::Call`] and `-1.0` for [`OptionType::Put`].
    #[must_use]
    #[inline]
    pub const fn sign(self) -> Real {
        match self {
            Self::Call => 1.0,
            Self::Put => -1.0,
        }
    }
}

impl fmt::Display for OptionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Call => f.write_str("Call"),
            Self::Put => f.write_str("Put"),
        }
    }
}
