//! Schedule date-generation rules matching `ql/time/dategenerationrule.hpp`.

use std::fmt;

/// Rule governing how intermediate dates are generated in a [`Schedule`](crate::Schedule)
/// (`QuantLib::DateGeneration::Rule`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DateGenerationRule {
    /// Backward from termination date to effective date.
    Backward,
    /// Forward from effective date to termination date.
    Forward,
    /// No intermediate dates between effective date and termination date.
    Zero,
    /// All dates except effective and termination dates fall on the third Wednesday of their month.
    ThirdWednesday,
    /// All dates including effective and termination dates fall on the third Wednesday of their month.
    ThirdWednesdayInclusive,
    /// All dates except effective date fall on the 20th of their month.
    Twentieth,
    /// All dates except effective date fall on the 20th of an IMM month.
    TwentiethIMM,
    /// Pre-2009 CDS schedule convention.
    OldCDS,
    /// Post-'Big Bang' (2009) CDS standard rule.
    CDS,
    /// Post-December 20th, 2015 CDS standard rule.
    CDS2015,
}

impl fmt::Display for DateGenerationRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Backward => "Backward",
            Self::Forward => "Forward",
            Self::Zero => "Zero",
            Self::ThirdWednesday => "ThirdWednesday",
            Self::ThirdWednesdayInclusive => "ThirdWednesdayInclusive",
            Self::Twentieth => "Twentieth",
            Self::TwentiethIMM => "TwentiethIMM",
            Self::OldCDS => "OldCDS",
            Self::CDS => "CDS",
            Self::CDS2015 => "CDS2015",
        };
        f.write_str(s)
    }
}
