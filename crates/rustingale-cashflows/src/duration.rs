//! Duration convention enum matching `ql/cashflows/duration.{hpp,cpp}`.

use std::fmt;

/// Duration calculation convention (`QuantLib::Duration::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DurationType {
    /// Simple cash-flow weighted average time to maturity.
    Simple,
    /// Macaulay duration (`(1 + y / N) * Modified`), valid for compounded yields.
    Macaulay,
    /// Modified duration (`-(1 / P) * dP/dy`).
    Modified,
}

impl fmt::Display for DurationType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Simple => f.write_str("Simple"),
            Self::Macaulay => f.write_str("Macaulay"),
            Self::Modified => f.write_str("Modified"),
        }
    }
}
