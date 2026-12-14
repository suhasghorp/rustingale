//! Digital option payoff replication strategies matching `ql/cashflows/replication.{hpp,cpp}`.

use rustingale_core::Real;
use std::fmt;

/// Digital option replication strategy (`QuantLib::Replication::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ReplicationType {
    /// Sub-replication (under-approximates the digital payoff).
    Sub,
    /// Central call/put spread replication.
    #[default]
    Central,
    /// Super-replication (over-approximates the digital payoff).
    Super,
}

impl fmt::Display for ReplicationType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sub => f.write_str("Sub"),
            Self::Central => f.write_str("Central"),
            Self::Super => f.write_str("Super"),
        }
    }
}

/// Configuration for replicating embedded digital options via call/put spreads
/// (`QuantLib::DigitalReplication`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DigitalReplication {
    replication_type: ReplicationType,
    gap: Real,
}

impl Default for DigitalReplication {
    fn default() -> Self {
        Self {
            replication_type: ReplicationType::Central,
            gap: 1.0e-4,
        }
    }
}

impl DigitalReplication {
    /// Creates a `DigitalReplication` with the given strategy and strike `gap`.
    pub const fn new(replication_type: ReplicationType, gap: Real) -> Self {
        Self {
            replication_type,
            gap,
        }
    }

    /// Returns the replication strategy.
    #[inline]
    pub const fn replication_type(&self) -> ReplicationType {
        self.replication_type
    }

    /// Returns the strike gap used in call/put spread replication.
    #[inline]
    pub const fn gap(&self) -> Real {
        self.gap
    }
}
