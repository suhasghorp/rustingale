//! Actual/365 (Fixed) day-count convention matching `ql/time/daycounters/actual365fixed.hpp`
//! and `ql/time/daycounters/actual365fixed.cpp`.

use crate::date::{Date, Month, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::{Integer, QlError, Result, Time};
use std::borrow::Cow;

/// Variant of the Actual/365 (Fixed) day-count convention (`Actual365Fixed::Convention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Actual365FixedConvention {
    /// Standard Actual/365 (Fixed).
    #[default]
    Standard,
    /// Canadian bond convention (`Actual/365 (Fixed) Canadian Bond`).
    Canadian,
    /// Actual/365 (No Leap), ignoring February 29th.
    NoLeap,
}

/// Actual/365 (Fixed) day-count convention (`QuantLib::Actual365Fixed`), also known as
/// "Act/365 (Fixed)", "A/365 (Fixed)", or "A/365F".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Actual365Fixed {
    convention: Actual365FixedConvention,
}

impl Actual365Fixed {
    /// Creates an `Actual/365 (Fixed)` day counter using the `Standard` convention.
    pub const fn new() -> Self {
        Self {
            convention: Actual365FixedConvention::Standard,
        }
    }

    /// Creates an `Actual/365 (Fixed)` day counter with the specified convention.
    pub const fn with_convention(convention: Actual365FixedConvention) -> Self {
        Self { convention }
    }

    /// Creates a `Standard` Actual/365 (Fixed) day counter.
    pub const fn standard() -> Self {
        Self::with_convention(Actual365FixedConvention::Standard)
    }

    /// Creates a `Canadian` bond Actual/365 (Fixed) day counter.
    pub const fn canadian() -> Self {
        Self::with_convention(Actual365FixedConvention::Canadian)
    }

    /// Creates a `NoLeap` Actual/365 day counter.
    pub const fn no_leap() -> Self {
        Self::with_convention(Actual365FixedConvention::NoLeap)
    }

    /// Returns the convention variant of this day counter.
    pub const fn convention(self) -> Actual365FixedConvention {
        self.convention
    }
}

fn no_leap_day_count(d1: Date, d2: Date) -> SerialNumber {
    const MONTH_OFFSET: [SerialNumber; 12] = [
        0, 31, 59, 90, 120, 151, // Jan - Jun
        181, 212, 243, 273, 304, 334, // Jul - Dec
    ];

    let mut s1 =
        d1.day_of_month() + MONTH_OFFSET[(d1.month().number() - 1) as usize] + (d1.year() * 365);
    let mut s2 =
        d2.day_of_month() + MONTH_OFFSET[(d2.month().number() - 1) as usize] + (d2.year() * 365);

    if d1.month() == Month::February && d1.day_of_month() == 29 {
        s1 -= 1;
    }

    if d2.month() == Month::February && d2.day_of_month() == 29 {
        s2 -= 1;
    }

    s2 - s1
}

fn try_canadian_year_fraction(
    d1: Date,
    d2: Date,
    ref_period_start: Option<Date>,
    ref_period_end: Option<Date>,
) -> Result<Time> {
    if d1 == d2 {
        return Ok(0.0);
    }

    let ref_start = ref_period_start.ok_or_else(|| {
        QlError::InvalidArgument("invalid refPeriodStart for Act/365 Canadian".into())
    })?;
    let ref_end = ref_period_end.ok_or_else(|| {
        QlError::InvalidArgument("invalid refPeriodEnd for Act/365 Canadian".into())
    })?;

    let dcs = Date::days_between(d1, d2);
    let dcc = Date::days_between(ref_start, ref_end);
    let months = (12.0 * dcc / 365.0).round() as Integer;
    if months == 0 {
        return Err(QlError::InvalidArgument(
            "invalid reference period for Act/365 Canadian; must be longer than a month".into(),
        ));
    }
    let frequency = 12 / months;
    if frequency == 0 {
        return Err(QlError::InvalidArgument(
            "invalid reference period for Act/365 Canadian; must not be longer than a year".into(),
        ));
    }

    if dcs < f64::from(365 / frequency) {
        return Ok(dcs / 365.0);
    }

    Ok(1.0 / f64::from(frequency) - (dcc - dcs) / 365.0)
}

fn canadian_year_fraction(
    d1: Date,
    d2: Date,
    ref_period_start: Option<Date>,
    ref_period_end: Option<Date>,
) -> Time {
    try_canadian_year_fraction(d1, d2, ref_period_start, ref_period_end)
        .unwrap_or_else(|e| panic!("{e}"))
}

impl DayCounterImpl for Actual365Fixed {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.convention {
            Actual365FixedConvention::Standard => "Actual/365 (Fixed)",
            Actual365FixedConvention::Canadian => "Actual/365 (Fixed) Canadian Bond",
            Actual365FixedConvention::NoLeap => "Actual/365 (No Leap)",
        })
    }

    #[inline]
    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        match self.convention {
            Actual365FixedConvention::NoLeap => no_leap_day_count(d1, d2),
            Actual365FixedConvention::Standard | Actual365FixedConvention::Canadian => d2 - d1,
        }
    }

    #[inline]
    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Time {
        match self.convention {
            Actual365FixedConvention::Standard => Date::days_between(d1, d2) / 365.0,
            Actual365FixedConvention::Canadian => {
                canadian_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            Actual365FixedConvention::NoLeap => f64::from(no_leap_day_count(d1, d2)) / 365.0,
        }
    }

    fn try_year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Result<Time> {
        match self.convention {
            Actual365FixedConvention::Standard => Ok(Date::days_between(d1, d2) / 365.0),
            Actual365FixedConvention::Canadian => {
                try_canadian_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            Actual365FixedConvention::NoLeap => Ok(f64::from(no_leap_day_count(d1, d2)) / 365.0),
        }
    }
}

impl From<Actual365Fixed> for DayCounter {
    fn from(dc: Actual365Fixed) -> Self {
        Self::from_repr(DayCounterRepr::Actual365Fixed(dc))
    }
}
