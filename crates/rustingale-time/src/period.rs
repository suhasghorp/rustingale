//! Time period representation and algebra matching `ql/time/period.hpp` and `ql/time/period.cpp`.

use crate::frequency::Frequency;
use crate::timeunit::TimeUnit;
use rustingale_core::{Integer, QlError, Real, Result};
use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A signed time span expressed as `(length, units)` (`QuantLib::Period`).
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Period {
    length: Integer,
    units: TimeUnit,
}

impl Default for Period {
    fn default() -> Self {
        Self {
            length: 0,
            units: TimeUnit::Days,
        }
    }
}

impl Period {
    /// Creates a new `Period` with the given length and time unit.
    pub const fn new(length: Integer, units: TimeUnit) -> Self {
        Self { length, units }
    }

    /// Constructs a `Period` corresponding to a [`Frequency`].
    pub fn from_frequency(f: Frequency) -> Result<Self> {
        match f {
            Frequency::NoFrequency => Ok(Self::new(0, TimeUnit::Days)),
            Frequency::Once => Ok(Self::new(0, TimeUnit::Years)),
            Frequency::Annual => Ok(Self::new(1, TimeUnit::Years)),
            Frequency::Semiannual
            | Frequency::EveryFourthMonth
            | Frequency::Quarterly
            | Frequency::Bimonthly
            | Frequency::Monthly => Ok(Self::new(12 / f.as_i32(), TimeUnit::Months)),
            Frequency::EveryFourthWeek | Frequency::Biweekly | Frequency::Weekly => {
                Ok(Self::new(52 / f.as_i32(), TimeUnit::Weeks))
            }
            Frequency::Daily => Ok(Self::new(1, TimeUnit::Days)),
            Frequency::OtherFrequency => Err(QlError::InvalidArgument("unknown frequency".into())),
        }
    }

    /// Returns the signed length.
    #[must_use]
    #[inline]
    pub const fn length(self) -> Integer {
        self.length
    }

    /// Returns the time unit.
    #[must_use]
    #[inline]
    pub const fn units(self) -> TimeUnit {
        self.units
    }

    /// Computes the [`Frequency`] corresponding to this period.
    pub fn frequency(self) -> Result<Frequency> {
        let len = self.length.unsigned_abs();
        if len == 0 {
            return Ok(if self.units == TimeUnit::Years {
                Frequency::Once
            } else {
                Frequency::NoFrequency
            });
        }

        match self.units {
            TimeUnit::Years => Ok(if len == 1 {
                Frequency::Annual
            } else {
                Frequency::OtherFrequency
            }),
            TimeUnit::Months => {
                if len <= 12 && 12 % len == 0 {
                    Frequency::from_i32((12 / len) as Integer)
                } else {
                    Ok(Frequency::OtherFrequency)
                }
            }
            TimeUnit::Weeks => Ok(match len {
                1 => Frequency::Weekly,
                2 => Frequency::Biweekly,
                4 => Frequency::EveryFourthWeek,
                _ => Frequency::OtherFrequency,
            }),
            TimeUnit::Days => Ok(if len == 1 {
                Frequency::Daily
            } else {
                Frequency::OtherFrequency
            }),
            other => Err(QlError::InvalidArgument(format!(
                "unknown time unit ({other})"
            ))),
        }
    }

    /// Normalizes this period in-place (e.g. `12M -> 1Y`, `7D -> 1W`, `0* -> 0D`).
    pub fn normalize(&mut self) {
        if self.length == 0 {
            self.units = TimeUnit::Days;
            return;
        }
        match self.units {
            TimeUnit::Months => {
                if self.length % 12 == 0 {
                    self.length /= 12;
                    self.units = TimeUnit::Years;
                }
            }
            TimeUnit::Days => {
                if self.length % 7 == 0 {
                    self.length /= 7;
                    self.units = TimeUnit::Weeks;
                }
            }
            TimeUnit::Weeks
            | TimeUnit::Years
            | TimeUnit::Hours
            | TimeUnit::Minutes
            | TimeUnit::Seconds
            | TimeUnit::Milliseconds
            | TimeUnit::Microseconds => {}
        }
    }

    /// Returns a normalized copy of this period.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.normalize();
        self
    }

    /// Converts this period to fractional years (valid for `Years`, `Months`, or zero length).
    pub fn years(self) -> Result<Real> {
        if self.length == 0 {
            return Ok(0.0);
        }
        match self.units {
            TimeUnit::Years => Ok(f64::from(self.length)),
            TimeUnit::Months => Ok(f64::from(self.length) / 12.0),
            TimeUnit::Days => Err(QlError::InvalidOperation(
                "cannot convert Days into Years".into(),
            )),
            TimeUnit::Weeks => Err(QlError::InvalidOperation(
                "cannot convert Weeks into Years".into(),
            )),
            other => Err(QlError::InvalidArgument(format!(
                "unknown time unit ({other})"
            ))),
        }
    }

    /// Converts this period to fractional months (valid for `Years`, `Months`, or zero length).
    pub fn months(self) -> Result<Real> {
        if self.length == 0 {
            return Ok(0.0);
        }
        match self.units {
            TimeUnit::Months => Ok(f64::from(self.length)),
            TimeUnit::Years => Ok(f64::from(self.length) * 12.0),
            TimeUnit::Days => Err(QlError::InvalidOperation(
                "cannot convert Days into Months".into(),
            )),
            TimeUnit::Weeks => Err(QlError::InvalidOperation(
                "cannot convert Weeks into Months".into(),
            )),
            other => Err(QlError::InvalidArgument(format!(
                "unknown time unit ({other})"
            ))),
        }
    }

    /// Converts this period to fractional weeks (valid for `Weeks`, `Days`, or zero length).
    pub fn weeks(self) -> Result<Real> {
        if self.length == 0 {
            return Ok(0.0);
        }
        match self.units {
            TimeUnit::Weeks => Ok(f64::from(self.length)),
            TimeUnit::Days => Ok(f64::from(self.length) / 7.0),
            TimeUnit::Months => Err(QlError::InvalidOperation(
                "cannot convert Months into Weeks".into(),
            )),
            TimeUnit::Years => Err(QlError::InvalidOperation(
                "cannot convert Years into Weeks".into(),
            )),
            other => Err(QlError::InvalidArgument(format!(
                "unknown time unit ({other})"
            ))),
        }
    }

    /// Converts this period to days (valid for `Weeks`, `Days`, or zero length).
    pub fn days(self) -> Result<Real> {
        if self.length == 0 {
            return Ok(0.0);
        }
        match self.units {
            TimeUnit::Days => Ok(f64::from(self.length)),
            TimeUnit::Weeks => Ok(f64::from(self.length) * 7.0),
            TimeUnit::Months => Err(QlError::InvalidOperation(
                "cannot convert Months into Days".into(),
            )),
            TimeUnit::Years => Err(QlError::InvalidOperation(
                "cannot convert Years into Days".into(),
            )),
            other => Err(QlError::InvalidArgument(format!(
                "unknown time unit ({other})"
            ))),
        }
    }

    /// Checked addition of two periods.
    pub fn checked_add(self, rhs: Self) -> Result<Self> {
        if self.length == 0 {
            return Ok(rhs);
        }
        if self.units == rhs.units {
            let sum = self.length.checked_add(rhs.length).ok_or_else(|| {
                QlError::OutOfRange(format!("period length overflow adding {self} and {rhs}"))
            })?;
            return Ok(Self::new(sum, self.units));
        }
        let overflow = || QlError::OutOfRange(format!("period overflow adding {self} and {rhs}"));
        match (self.units, rhs.units) {
            (TimeUnit::Years, TimeUnit::Months) => {
                let len = self
                    .length
                    .checked_mul(12)
                    .and_then(|v| v.checked_add(rhs.length))
                    .ok_or_else(overflow)?;
                Ok(Self::new(len, TimeUnit::Months))
            }
            (TimeUnit::Months, TimeUnit::Years) => {
                let len = rhs
                    .length
                    .checked_mul(12)
                    .and_then(|v| self.length.checked_add(v))
                    .ok_or_else(overflow)?;
                Ok(Self::new(len, TimeUnit::Months))
            }
            (TimeUnit::Weeks, TimeUnit::Days) => {
                let len = self
                    .length
                    .checked_mul(7)
                    .and_then(|v| v.checked_add(rhs.length))
                    .ok_or_else(overflow)?;
                Ok(Self::new(len, TimeUnit::Days))
            }
            (TimeUnit::Days, TimeUnit::Weeks) => {
                let len = rhs
                    .length
                    .checked_mul(7)
                    .and_then(|v| self.length.checked_add(v))
                    .ok_or_else(overflow)?;
                Ok(Self::new(len, TimeUnit::Days))
            }
            (TimeUnit::Years | TimeUnit::Months, TimeUnit::Weeks | TimeUnit::Days)
            | (TimeUnit::Weeks | TimeUnit::Days, TimeUnit::Years | TimeUnit::Months) => {
                if rhs.length == 0 {
                    Ok(self)
                } else {
                    Err(QlError::InvalidOperation(format!(
                        "impossible addition between {self} and {rhs}"
                    )))
                }
            }
            _ => Err(QlError::InvalidArgument(format!(
                "unsupported time unit addition between {self} and {rhs}"
            ))),
        }
    }

    /// Checked subtraction of two periods.
    pub fn checked_sub(self, rhs: Self) -> Result<Self> {
        let neg_len = rhs
            .length
            .checked_neg()
            .ok_or_else(|| QlError::OutOfRange(format!("period overflow negating {rhs}")))?;
        self.checked_add(Self::new(neg_len, rhs.units))
    }

    /// Checked integer division of a period.
    pub fn checked_div(self, n: Integer) -> Result<Self> {
        if n == 0 {
            return Err(QlError::InvalidArgument("cannot be divided by zero".into()));
        }
        if let Some(q) = self.length.checked_div(n)
            && self.length.checked_rem(n) == Some(0)
        {
            return Ok(Self::new(q, self.units));
        }
        let scale = |factor: i64| -> Result<i64> { Ok(i64::from(self.length) * factor) };
        let (length, units) = match self.units {
            TimeUnit::Years => (scale(12)?, TimeUnit::Months),
            TimeUnit::Weeks => (scale(7)?, TimeUnit::Days),
            _ => (i64::from(self.length), self.units),
        };
        let n64 = i64::from(n);
        if length % n64 == 0 {
            let q = Integer::try_from(length / n64).map_err(|_| {
                QlError::OutOfRange(format!("period division overflow: {self} / {n}"))
            })?;
            Ok(Self::new(q, units))
        } else {
            Err(QlError::InvalidOperation(format!(
                "{self} cannot be divided by {n}"
            )))
        }
    }

    /// Compares two periods, returning `Err` when the comparison is undecidable
    /// (e.g. `30 Days` vs `1 Month`).
    pub fn try_cmp(&self, other: &Self) -> Result<Ordering> {
        if self.length == 0 {
            return Ok(0.cmp(&other.length));
        }
        if other.length == 0 {
            return Ok(self.length.cmp(&0));
        }

        if self.units == other.units {
            return Ok(self.length.cmp(&other.length));
        }
        match (self.units, other.units) {
            (TimeUnit::Months, TimeUnit::Years) => {
                Ok(i64::from(self.length).cmp(&(12 * i64::from(other.length))))
            }
            (TimeUnit::Years, TimeUnit::Months) => {
                Ok((12 * i64::from(self.length)).cmp(&i64::from(other.length)))
            }
            (TimeUnit::Days, TimeUnit::Weeks) => {
                Ok(i64::from(self.length).cmp(&(7 * i64::from(other.length))))
            }
            (TimeUnit::Weeks, TimeUnit::Days) => {
                Ok((7 * i64::from(self.length)).cmp(&i64::from(other.length)))
            }
            _ => {
                let (min1, max1) = days_min_max(*self)?;
                let (min2, max2) = days_min_max(*other)?;
                if max1 < min2 {
                    Ok(Ordering::Less)
                } else if min1 > max2 {
                    Ok(Ordering::Greater)
                } else {
                    Err(QlError::InvalidOperation(format!(
                        "undecidable comparison between {self} and {other}"
                    )))
                }
            }
        }
    }

    /// Formats the period in long form (e.g. `"2 weeks"`, `"1 year"`).
    pub fn long_format(self) -> String {
        let n = self.length;
        let singular = n == 1;
        let unit = match self.units {
            TimeUnit::Days => {
                if singular {
                    "day"
                } else {
                    "days"
                }
            }
            TimeUnit::Weeks => {
                if singular {
                    "week"
                } else {
                    "weeks"
                }
            }
            TimeUnit::Months => {
                if singular {
                    "month"
                } else {
                    "months"
                }
            }
            TimeUnit::Years => {
                if singular {
                    "year"
                } else {
                    "years"
                }
            }
            TimeUnit::Hours => {
                if singular {
                    "hour"
                } else {
                    "hours"
                }
            }
            TimeUnit::Minutes => {
                if singular {
                    "minute"
                } else {
                    "minutes"
                }
            }
            TimeUnit::Seconds => {
                if singular {
                    "second"
                } else {
                    "seconds"
                }
            }
            TimeUnit::Milliseconds => {
                if singular {
                    "millisecond"
                } else {
                    "milliseconds"
                }
            }
            TimeUnit::Microseconds => {
                if singular {
                    "microsecond"
                } else {
                    "microseconds"
                }
            }
        };
        format!("{n} {unit}")
    }
}

fn days_min_max(p: Period) -> Result<(i64, i64)> {
    let len = i64::from(p.length);
    match p.units {
        TimeUnit::Days => Ok((len, len)),
        TimeUnit::Weeks => Ok((7 * len, 7 * len)),
        TimeUnit::Months => Ok(if len >= 0 {
            (28 * len, 31 * len)
        } else {
            (31 * len, 28 * len)
        }),
        TimeUnit::Years => Ok(if len >= 0 {
            (365 * len, 366 * len)
        } else {
            (366 * len, 365 * len)
        }),
        other => Err(QlError::InvalidArgument(format!(
            "unknown time unit ({other})"
        ))),
    }
}

impl PartialOrd for Period {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.try_cmp(other).ok()
    }
}

impl PartialEq for Period {
    fn eq(&self, other: &Self) -> bool {
        self.try_cmp(other) == Ok(Ordering::Equal)
    }
}

impl std::hash::Hash for Period {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let norm = self.normalized();
        norm.length.hash(state);
        norm.units.hash(state);
    }
}

impl Neg for Period {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.length, self.units)
    }
}

impl Mul<Integer> for Period {
    type Output = Self;

    fn mul(self, rhs: Integer) -> Self::Output {
        Self::new(self.length * rhs, self.units)
    }
}

impl Mul<Period> for Integer {
    type Output = Period;

    fn mul(self, rhs: Period) -> Self::Output {
        Period::new(self * rhs.length, rhs.units)
    }
}

impl MulAssign<Integer> for Period {
    fn mul_assign(&mut self, rhs: Integer) {
        self.length *= rhs;
    }
}

impl Mul<TimeUnit> for Integer {
    type Output = Period;

    fn mul(self, rhs: TimeUnit) -> Self::Output {
        Period::new(self, rhs)
    }
}

impl Mul<Integer> for TimeUnit {
    type Output = Period;

    fn mul(self, rhs: Integer) -> Self::Output {
        Period::new(rhs, self)
    }
}

impl Add for Period {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.checked_add(rhs)
            .unwrap_or_else(|e| panic!("Period addition failed: {e}"))
    }
}

impl AddAssign for Period {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Period {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self.checked_sub(rhs)
            .unwrap_or_else(|e| panic!("Period subtraction failed: {e}"))
    }
}

impl SubAssign for Period {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Div<Integer> for Period {
    type Output = Self;

    fn div(self, rhs: Integer) -> Self::Output {
        self.checked_div(rhs)
            .unwrap_or_else(|e| panic!("Period division failed: {e}"))
    }
}

impl DivAssign<Integer> for Period {
    fn div_assign(&mut self, rhs: Integer) {
        *self = *self / rhs;
    }
}

/// Reads a period such as `3M`, or a sum of periods such as `1Y6M`
/// (`QuantLib::PeriodParser`). Units are `D`, `W`, `M` and `Y`, in either
/// case: `m` is months, though minutes print that way.
///
/// Anything but a whole number before a unit is an error. (C++ ignores text
/// before a number, and between it and the unit.)
impl std::str::FromStr for Period {
    type Err = QlError;

    fn from_str(text: &str) -> Result<Self> {
        let invalid = || QlError::InvalidArgument(format!("cannot read '{text}' as a period"));
        let mut total: Option<Self> = None;
        let mut rest = text.trim();
        while !rest.is_empty() {
            let end = rest
                .find(|c: char| c.is_ascii_alphabetic())
                .ok_or_else(invalid)?;
            let (number, tail) = rest.split_at(end);
            let units = match tail.as_bytes()[0].to_ascii_uppercase() {
                b'D' => TimeUnit::Days,
                b'W' => TimeUnit::Weeks,
                b'M' => TimeUnit::Months,
                b'Y' => TimeUnit::Years,
                _ => return Err(invalid()),
            };
            let part = Self::new(number.trim().parse().map_err(|_| invalid())?, units);
            total = Some(match total {
                Some(sum) => sum.checked_add(part)?,
                None => part,
            });
            rest = tail[1..].trim_start();
        }
        total.ok_or_else(invalid)
    }
}

impl fmt::Display for Period {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let suffix = match self.units {
            TimeUnit::Days => "D",
            TimeUnit::Weeks => "W",
            TimeUnit::Months => "M",
            TimeUnit::Years => "Y",
            TimeUnit::Hours => "h",
            TimeUnit::Minutes => "m",
            TimeUnit::Seconds => "s",
            TimeUnit::Milliseconds => "ms",
            TimeUnit::Microseconds => "us",
        };
        write!(f, "{}{suffix}", self.length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periods_are_read_like_cpp() {
        for (text, length, units) in [
            ("3M", 3, TimeUnit::Months),
            ("1Y6M", 18, TimeUnit::Months),
            ("2w3d", 17, TimeUnit::Days),
            ("-1Y", -1, TimeUnit::Years),
            ("+10D", 10, TimeUnit::Days),
            ("6 m", 6, TimeUnit::Months),
        ] {
            let period: Period = text.parse().unwrap();
            assert_eq!((period.length(), period.units()), (length, units), "{text}");
        }
        for text in ["", "M", "3", "3Q", "1Y10D", "1Y6", "x3M", "1.5Y", "3é"] {
            assert!(text.parse::<Period>().is_err(), "{text}");
        }
    }
}
