//! Business day adjustment conventions matching `ql/time/businessdayconvention.hpp`.

use std::fmt;

/// Conventions used to adjust a date when it falls on a holiday (`QuantLib::BusinessDayConvention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BusinessDayConvention {
    /// Choose the first business day after the given holiday.
    Following,
    /// Choose the first business day after the holiday unless it falls in a different
    /// month, in which case choose the first business day before.
    ModifiedFollowing,
    /// Choose the first business day before the given holiday.
    Preceding,
    /// Choose the first business day before the holiday unless it falls in a different
    /// month, in which case choose the first business day after.
    ModifiedPreceding,
    /// Do not adjust.
    Unadjusted,
    /// Choose the first business day after the holiday unless it crosses the mid-month
    /// (15th) or end of month, in which case choose the first business day before.
    HalfMonthModifiedFollowing,
    /// Choose the nearest business day (breaking ties in favor of the following business day).
    Nearest,
}

impl fmt::Display for BusinessDayConvention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Following => "Following",
            Self::ModifiedFollowing => "Modified Following",
            Self::Preceding => "Preceding",
            Self::ModifiedPreceding => "Modified Preceding",
            Self::Unadjusted => "Unadjusted",
            Self::HalfMonthModifiedFollowing => "Half-Month Modified Following",
            Self::Nearest => "Nearest",
        };
        f.write_str(s)
    }
}
