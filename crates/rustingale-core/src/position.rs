//! Long/short position enumeration matching `ql/position.hpp`.

use crate::types::Real;
use std::fmt;

/// Long or short market position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Position {
    /// Long position (`+1.0`).
    Long,
    /// Short position (`-1.0`).
    Short,
}

impl Position {
    /// Returns `+1.0` for [`Position::Long`] and `-1.0` for [`Position::Short`].
    #[must_use]
    #[inline]
    pub const fn sign(self) -> Real {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Long => f.write_str("Long"),
            Self::Short => f.write_str("Short"),
        }
    }
}
