//! Event frequency enumeration matching `ql/time/frequency.hpp`.

use rustingale_core::{Integer, QlError, Result};
use std::fmt;

/// Frequency of cash flows or schedule events (`QuantLib::Frequency`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
#[repr(i32)]
pub enum Frequency {
    /// Null frequency (`-1`).
    NoFrequency = -1,
    /// Only once, e.g. zero-coupon (`0`).
    Once = 0,
    /// Once a year (`1`).
    Annual = 1,
    /// Twice a year (`2`).
    Semiannual = 2,
    /// Every fourth month (`3`).
    EveryFourthMonth = 3,
    /// Every third month (`4`).
    Quarterly = 4,
    /// Every second month (`6`).
    Bimonthly = 6,
    /// Once a month (`12`).
    Monthly = 12,
    /// Every fourth week (`13`).
    EveryFourthWeek = 13,
    /// Every second week (`26`).
    Biweekly = 26,
    /// Once a week (`52`).
    Weekly = 52,
    /// Once a day (`365`).
    Daily = 365,
    /// Other/unknown frequency (`999`).
    OtherFrequency = 999,
}

impl Frequency {
    /// Converts an integer frequency count into a [`Frequency`] variant.
    pub fn from_i32(n: Integer) -> Result<Self> {
        match n {
            -1 => Ok(Self::NoFrequency),
            0 => Ok(Self::Once),
            1 => Ok(Self::Annual),
            2 => Ok(Self::Semiannual),
            3 => Ok(Self::EveryFourthMonth),
            4 => Ok(Self::Quarterly),
            6 => Ok(Self::Bimonthly),
            12 => Ok(Self::Monthly),
            13 => Ok(Self::EveryFourthWeek),
            26 => Ok(Self::Biweekly),
            52 => Ok(Self::Weekly),
            365 => Ok(Self::Daily),
            999 => Ok(Self::OtherFrequency),
            _ => Err(QlError::InvalidArgument(format!("unknown frequency ({n})"))),
        }
    }

    /// Returns the numeric integer value of the frequency.
    #[inline]
    pub const fn as_i32(self) -> Integer {
        self as Integer
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::NoFrequency => "No-Frequency",
            Self::Once => "Once",
            Self::Annual => "Annual",
            Self::Semiannual => "Semiannual",
            Self::EveryFourthMonth => "Every-Fourth-Month",
            Self::Quarterly => "Quarterly",
            Self::Bimonthly => "Bimonthly",
            Self::Monthly => "Monthly",
            Self::EveryFourthWeek => "Every-Fourth-Week",
            Self::Biweekly => "Biweekly",
            Self::Weekly => "Weekly",
            Self::Daily => "Daily",
            Self::OtherFrequency => "Unknown frequency",
        };
        f.write_str(s)
    }
}
