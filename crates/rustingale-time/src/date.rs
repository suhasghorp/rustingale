//! Calendar date type and algebra matching `ql/time/date.hpp` and `ql/time/date.cpp`.

use crate::period::Period;
use crate::timeunit::TimeUnit;
use crate::weekday::Weekday;
use chrono::{Datelike, Local, NaiveDate};
use rustingale_core::{Integer, QlError, Result, Size, Time};
use std::fmt;
use std::ops::{Add, AddAssign, Sub, SubAssign};

/// Day of month (`1..=31`) or day of year (`1..=366`).
pub type Day = Integer;

/// Calendar year (`1901..=2199` for valid [`Date`] instances).
pub type Year = Integer;

/// Serial number representation matching Excel / QuantLib (`367..=109_574`).
pub type SerialNumber = i32;

/// Minimum allowed QuantLib (Excel-1900) serial number (`1901-01-01`).
pub const MIN_SERIAL_NUMBER: SerialNumber = 367;

/// Maximum allowed QuantLib (Excel-1900) serial number (`2199-12-31`).
pub const MAX_SERIAL_NUMBER: SerialNumber = 109_574;

/// Minimum allowed true-Gregorian serial number (`1901-01-01`, counting from `1900-01-01 = 1`).
pub const GREGORIAN_MIN_SERIAL_NUMBER: SerialNumber = 366;

/// Maximum allowed true-Gregorian serial number (`2199-12-31`, counting from `1900-01-01 = 1`).
pub const GREGORIAN_MAX_SERIAL_NUMBER: SerialNumber = 109_573;

/// Serial-number and leap-year convention for [`Date`].
///
/// QuantLib C++ and Excel 1900 treat 1900 as a leap year (matching Lotus 1-2-3 compatibility),
/// which shifts all serial numbers from `1901-01-01` onward by `+1` relative to a true
/// proleptic Gregorian calendar anchored at `1900-01-01 = 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DateSerialSystem {
    /// QuantLib / Excel 1900 system (treats 1900 as a leap year; `1901-01-01` = 367).
    #[default]
    Excel1900,
    /// True proleptic Gregorian system from `1900-01-01 = 1` (1900 is not a leap year; `1901-01-01` = 366).
    Gregorian1900,
}

impl DateSerialSystem {
    /// Returns the minimum valid serial number for `[1901-01-01, 2199-12-31]` under this system.
    #[inline]
    pub const fn min_serial(self) -> SerialNumber {
        match self {
            Self::Excel1900 => MIN_SERIAL_NUMBER,
            Self::Gregorian1900 => GREGORIAN_MIN_SERIAL_NUMBER,
        }
    }

    /// Returns the maximum valid serial number for `[1901-01-01, 2199-12-31]` under this system.
    #[inline]
    pub const fn max_serial(self) -> SerialNumber {
        match self {
            Self::Excel1900 => MAX_SERIAL_NUMBER,
            Self::Gregorian1900 => GREGORIAN_MAX_SERIAL_NUMBER,
        }
    }
}

impl fmt::Display for DateSerialSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Excel1900 => f.write_str("Excel1900"),
            Self::Gregorian1900 => f.write_str("Gregorian1900"),
        }
    }
}

/// Calendar month (`January = 1` through `December = 12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(i32)]
pub enum Month {
    /// January (1).
    January = 1,
    /// February (2).
    February = 2,
    /// March (3).
    March = 3,
    /// April (4).
    April = 4,
    /// May (5).
    May = 5,
    /// June (6).
    June = 6,
    /// July (7).
    July = 7,
    /// August (8).
    August = 8,
    /// September (9).
    September = 9,
    /// October (10).
    October = 10,
    /// November (11).
    November = 11,
    /// December (12).
    December = 12,
}

impl Month {
    /// Converts a 1-based month integer (`1..=12`) into a [`Month`].
    pub fn from_number(m: Integer) -> Result<Self> {
        match m {
            1 => Ok(Self::January),
            2 => Ok(Self::February),
            3 => Ok(Self::March),
            4 => Ok(Self::April),
            5 => Ok(Self::May),
            6 => Ok(Self::June),
            7 => Ok(Self::July),
            8 => Ok(Self::August),
            9 => Ok(Self::September),
            10 => Ok(Self::October),
            11 => Ok(Self::November),
            12 => Ok(Self::December),
            _ => Err(QlError::OutOfRange(format!(
                "month {m} outside January-December range [1, 12]"
            ))),
        }
    }

    /// Returns the 1-based month number (`1..=12`).
    #[inline]
    pub const fn number(self) -> Integer {
        self as Integer
    }

    /// Returns the three-letter uppercase month code (`"JAN"`, `"FEB"`, ...).
    pub const fn short_upper(self) -> &'static str {
        match self {
            Self::January => "JAN",
            Self::February => "FEB",
            Self::March => "MAR",
            Self::April => "APR",
            Self::May => "MAY",
            Self::June => "JUN",
            Self::July => "JUL",
            Self::August => "AUG",
            Self::September => "SEP",
            Self::October => "OCT",
            Self::November => "NOV",
            Self::December => "DEC",
        }
    }
}

impl fmt::Display for Month {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::January => "January",
            Self::February => "February",
            Self::March => "March",
            Self::April => "April",
            Self::May => "May",
            Self::June => "June",
            Self::July => "July",
            Self::August => "August",
            Self::September => "September",
            Self::October => "October",
            Self::November => "November",
            Self::December => "December",
        };
        f.write_str(s)
    }
}

/// Concrete calendar date backed by QuantLib's Excel serial number (`1901-01-01` to `2199-12-31`).
///
/// Every `Date` instance is guaranteed to be valid; nullable dates are represented
/// idiomatically with `Option<Date>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Date {
    serial: SerialNumber,
}

impl Date {
    /// Constructs a `Date` from `(day, month, year)` matching QuantLib's `Date(d, m, y)`.
    pub fn new(d: Day, m: Month, y: Year) -> Result<Self> {
        if !(1901..=2199).contains(&y) {
            return Err(QlError::OutOfRange(format!(
                "year {y} out of bound. It must be in [1901, 2199]"
            )));
        }
        let leap = Self::is_leap(y)?;
        let len = month_length(m, leap);
        if d < 1 || d > len {
            return Err(QlError::OutOfRange(format!(
                "day {d} outside month ({m}) day-range [1, {len}]"
            )));
        }
        let serial = d + month_offset(m, leap) + year_offset(y);
        Ok(Self { serial })
    }

    /// Constructs a `Date` from `(year, month, day)`.
    pub fn from_ymd(y: Year, m: Month, d: Day) -> Result<Self> {
        Self::new(d, m, y)
    }

    /// Constructs a `Date` from an Excel / QuantLib serial number in `[367, 109574]`.
    pub fn from_serial(serial: SerialNumber) -> Result<Self> {
        Self::from_serial_in(serial, DateSerialSystem::Excel1900)
    }

    /// Constructs a `Date` from a serial number interpreted under `system` (`[1901-01-01, 2199-12-31]`).
    pub fn from_serial_in(serial: SerialNumber, system: DateSerialSystem) -> Result<Self> {
        let min = system.min_serial();
        let max = system.max_serial();
        if !(min..=max).contains(&serial) {
            return Err(QlError::OutOfRange(format!(
                "Date serial number ({serial}) outside allowed range [{min}-{max}] for {system}"
            )));
        }
        let excel_serial = match system {
            DateSerialSystem::Excel1900 => serial,
            DateSerialSystem::Gregorian1900 => serial
                .checked_add(1)
                .expect("Gregorian serial bounded by GREGORIAN_MAX_SERIAL_NUMBER"),
        };
        Ok(Self {
            serial: excel_serial,
        })
    }

    /// Earliest allowed date (`January 1st, 1901`, serial `367`).
    #[inline]
    pub const fn min_date() -> Self {
        Self {
            serial: MIN_SERIAL_NUMBER,
        }
    }

    /// Latest allowed date (`December 31st, 2199`, serial `109574`).
    #[inline]
    pub const fn max_date() -> Self {
        Self {
            serial: MAX_SERIAL_NUMBER,
        }
    }

    /// Returns today's local date.
    pub fn todays_date() -> Self {
        let today = Local::now().date_naive();
        Self::try_from(today).unwrap_or_else(|_| Self::min_date())
    }

    /// Parses an ISO-8601 date string (`"YYYY-MM-DD"`), matching `DateParser::parseISO`.
    pub fn parse_iso(s: &str) -> Result<Self> {
        Self::parse_formatted(s, "%Y-%m-%d")
    }

    /// Parses a date string using a `strftime` format string, matching `DateParser::parseFormatted`.
    pub fn parse_formatted(s: &str, fmt: &str) -> Result<Self> {
        let naive = NaiveDate::parse_from_str(s, fmt).map_err(|e| {
            QlError::InvalidArgument(format!(
                "failed to parse date '{s}' with format '{fmt}': {e}"
            ))
        })?;
        Self::try_from(naive)
    }

    /// Returns whether `y` is a leap year (for `y` in `[1900, 2200]`, matching QuantLib's
    /// `Date::isLeap`, including Excel's 1900 convention).
    pub fn is_leap(y: Year) -> Result<bool> {
        Self::is_leap_in(y, DateSerialSystem::Excel1900)
    }

    /// Returns whether `y` is a leap year in `[1900, 2200]` under `system`.
    ///
    /// Returns `true` for `1900` under [`DateSerialSystem::Excel1900`] and `false` under
    /// [`DateSerialSystem::Gregorian1900`].
    pub fn is_leap_in(y: Year, system: DateSerialSystem) -> Result<bool> {
        if !(1900..=2200).contains(&y) {
            return Err(QlError::OutOfRange(format!(
                "year {y} outside valid range [1900, 2200]"
            )));
        }
        Ok(match system {
            DateSerialSystem::Excel1900 => is_leap_unchecked(y),
            DateSerialSystem::Gregorian1900 => is_gregorian_leap(y),
        })
    }

    /// Returns the QuantLib / Excel serial number.
    #[inline]
    pub const fn serial_number(self) -> SerialNumber {
        self.serial_number_in(DateSerialSystem::Excel1900)
    }

    /// Returns the serial number under `system`.
    #[inline]
    pub const fn serial_number_in(self, system: DateSerialSystem) -> SerialNumber {
        match system {
            DateSerialSystem::Excel1900 => self.serial,
            DateSerialSystem::Gregorian1900 => self.serial - 1,
        }
    }

    /// Returns the day of the week (`Sunday = 1 .. Saturday = 7`).
    #[inline]
    pub const fn weekday(self) -> Weekday {
        match self.serial % 7 {
            1 => Weekday::Sunday,
            2 => Weekday::Monday,
            3 => Weekday::Tuesday,
            4 => Weekday::Wednesday,
            5 => Weekday::Thursday,
            6 => Weekday::Friday,
            _ => Weekday::Saturday,
        }
    }

    /// Returns the calendar year (`1901..=2199`).
    #[inline]
    pub const fn year(self) -> Year {
        let mut y = (self.serial / 365) + 1900;
        if self.serial <= year_offset(y) {
            y -= 1;
        }
        y
    }

    /// Returns the 1-based day of the year (`1..=366`).
    #[inline]
    pub const fn day_of_year(self) -> Day {
        self.serial - year_offset(self.year())
    }

    /// Returns `(year, month, day_of_month, day_of_year)` in a single pass.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustingale_time::{Date, Month};
    ///
    /// let d = Date::new(15, Month::March, 2024)?;
    /// assert_eq!(d.ymd_doy(), (2024, Month::March, 15, 75));
    /// # Ok::<(), rustingale_core::QlError>(())
    /// ```
    #[must_use]
    #[inline]
    pub const fn ymd_doy(self) -> (Year, Month, Day, Day) {
        let y = self.year();
        let doy = self.serial - year_offset(y);
        let leap = is_leap_unchecked(y);
        let mut m = doy / 30 + 1;
        if m > 12 {
            m = 12;
        }
        while doy <= month_offset_idx(m, leap) {
            m -= 1;
        }
        while doy > month_offset_idx(m + 1, leap) {
            m += 1;
        }
        let dom = doy - month_offset_idx(m, leap);
        (y, month_from_idx(m), dom, doy)
    }

    /// Returns `(year, month, day_of_month)` in a single pass.
    #[must_use]
    #[inline]
    pub const fn ymd(self) -> (Year, Month, Day) {
        let (y, m, d, _) = self.ymd_doy();
        (y, m, d)
    }

    /// Returns the calendar month (`January..=December`).
    #[must_use]
    #[inline]
    pub const fn month(self) -> Month {
        let (_, m, _, _) = self.ymd_doy();
        m
    }

    /// Returns the 1-based day of the month (`1..=31`).
    #[must_use]
    #[inline]
    pub const fn day_of_month(self) -> Day {
        let (_, _, d, _) = self.ymd_doy();
        d
    }

    /// Returns the first day of this date's month.
    #[inline]
    pub fn start_of_month(self) -> Self {
        Self::new(1, self.month(), self.year()).expect("start of month is always valid")
    }

    /// Returns `true` if this date is the 1st of its month.
    #[inline]
    pub const fn is_start_of_month(self) -> bool {
        self.day_of_month() == 1
    }

    /// Returns the last day of this date's month.
    #[inline]
    pub fn end_of_month(self) -> Self {
        let m = self.month();
        let y = self.year();
        let len = month_length(m, is_leap_unchecked(y));
        Self::new(len, m, y).expect("end of month is always valid")
    }

    /// Returns `true` if this date is the last day of its month.
    #[inline]
    pub const fn is_end_of_month(self) -> bool {
        self.day_of_month() == month_length(self.month(), is_leap_unchecked(self.year()))
    }

    /// Returns the next occurrence of `weekday` on or after `self`.
    pub fn next_weekday(self, weekday: Weekday) -> Result<Self> {
        let wd = self.weekday().number();
        let target = weekday.number();
        let delta = if wd > target { 7 } else { 0 } - wd + target;
        self.checked_add_days(delta)
    }

    /// Returns the `nth` occurrence (`1..=5`) of `weekday` in `(month, year)`.
    pub fn nth_weekday(nth: Size, weekday: Weekday, month: Month, year: Year) -> Result<Self> {
        if nth == 0 {
            return Err(QlError::InvalidArgument(
                "zeroth day of week in a given (month, year) is undefined".into(),
            ));
        }
        if nth >= 6 {
            return Err(QlError::InvalidArgument(
                "no more than 5 weekdays in a given (month, year)".into(),
            ));
        }
        let first = Self::new(1, month, year)?.weekday().number();
        let target = weekday.number();
        let skip = (nth as Integer) - i32::from(target >= first);
        let day = (1 + target + skip * 7) - first;
        Self::new(day, month, year)
    }

    /// Returns `self` shifted by `days` calendar days, checking valid serial bounds.
    pub fn checked_add_days(self, days: SerialNumber) -> Result<Self> {
        let serial = self.serial.checked_add(days).ok_or_else(|| {
            QlError::OutOfRange(format!(
                "Date serial overflow when adding {days} days to {}",
                self.serial
            ))
        })?;
        Self::from_serial(serial)
    }

    /// Returns `self` shifted by `period`, matching QuantLib's `Date::advance`.
    pub fn checked_add_period(self, period: Period) -> Result<Self> {
        advance_date(self, period.length(), period.units())
    }

    /// Returns `self` shifted backwards by `period`.
    pub fn checked_sub_period(self, period: Period) -> Result<Self> {
        let neg_len = period
            .length()
            .checked_neg()
            .ok_or_else(|| QlError::OutOfRange("period length overflow on negation".into()))?;
        advance_date(self, neg_len, period.units())
    }

    /// Difference in days as `Time` (`d2 - d1`), matching `daysBetween(d1, d2)`.
    #[inline]
    pub fn days_between(d1: Self, d2: Self) -> Time {
        f64::from(d2.serial - d1.serial)
    }

    /// Formats this date in ISO-8601 format (`YYYY-MM-DD`).
    pub fn to_iso_string(self) -> String {
        format!(
            "{:04}-{:02}-{:02}",
            self.year(),
            self.month().number(),
            self.day_of_month()
        )
    }

    /// Formats this date in QuantLib short format (`MM/DD/YYYY`).
    pub fn to_short_string(self) -> String {
        format!(
            "{:02}/{:02}/{:04}",
            self.month().number(),
            self.day_of_month(),
            self.year()
        )
    }

    /// Formats this date in QuantLib long format (`Month ddth, yyyy`).
    pub fn to_long_string(self) -> String {
        let d = self.day_of_month();
        let suffix = match (d % 100, d % 10) {
            (11..=13, _) => "th",
            (_, 1) => "st",
            (_, 2) => "nd",
            (_, 3) => "rd",
            _ => "th",
        };
        format!("{} {d}{suffix}, {}", self.month(), self.year())
    }
}

impl From<Date> for NaiveDate {
    fn from(d: Date) -> Self {
        Self::from_ymd_opt(d.year(), d.month().number() as u32, d.day_of_month() as u32)
            .expect("QuantLib Date is always a valid Gregorian NaiveDate")
    }
}

impl TryFrom<NaiveDate> for Date {
    type Error = QlError;

    fn try_from(d: NaiveDate) -> Result<Self> {
        let m = Month::from_number(d.month() as Integer)?;
        Self::new(d.day() as Day, m, d.year())
    }
}

impl Add<SerialNumber> for Date {
    type Output = Self;

    fn add(self, days: SerialNumber) -> Self::Output {
        self.checked_add_days(days)
            .unwrap_or_else(|e| panic!("Date + days out of range: {e}"))
    }
}

impl AddAssign<SerialNumber> for Date {
    fn add_assign(&mut self, days: SerialNumber) {
        *self = *self + days;
    }
}

impl Sub<SerialNumber> for Date {
    type Output = Self;

    fn sub(self, days: SerialNumber) -> Self::Output {
        let neg = days
            .checked_neg()
            .unwrap_or_else(|| panic!("Date - days overflow for {days}"));
        self.checked_add_days(neg)
            .unwrap_or_else(|e| panic!("Date - days out of range: {e}"))
    }
}

impl SubAssign<SerialNumber> for Date {
    fn sub_assign(&mut self, days: SerialNumber) {
        *self = *self - days;
    }
}

impl Sub<Self> for Date {
    type Output = SerialNumber;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self.serial - rhs.serial
    }
}

impl Add<Period> for Date {
    type Output = Self;

    fn add(self, period: Period) -> Self::Output {
        self.checked_add_period(period)
            .unwrap_or_else(|e| panic!("Date + Period out of range: {e}"))
    }
}

impl AddAssign<Period> for Date {
    fn add_assign(&mut self, period: Period) {
        *self = *self + period;
    }
}

impl Sub<Period> for Date {
    type Output = Self;

    fn sub(self, period: Period) -> Self::Output {
        self.checked_sub_period(period)
            .unwrap_or_else(|e| panic!("Date - Period out of range: {e}"))
    }
}

impl SubAssign<Period> for Date {
    fn sub_assign(&mut self, period: Period) {
        *self = *self - period;
    }
}

impl std::str::FromStr for Date {
    type Err = QlError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_iso(s)
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_long_string())
    }
}

fn advance_date(date: Date, n: Integer, units: TimeUnit) -> Result<Date> {
    match units {
        TimeUnit::Days => date.checked_add_days(n),
        TimeUnit::Weeks => {
            let days = n
                .checked_mul(7)
                .ok_or_else(|| QlError::OutOfRange(format!("week advance overflow for {n}")))?;
            date.checked_add_days(days)
        }
        TimeUnit::Months => {
            let (base_y, base_m, mut d) = date.ymd();
            let total_months =
                i64::from(base_y) * 12 + i64::from(base_m.number() - 1) + i64::from(n);
            let y_i64 = total_months.div_euclid(12);
            let m = (total_months.rem_euclid(12) + 1) as Integer;
            if !(1901..=2199).contains(&y_i64) {
                return Err(QlError::OutOfRange(format!(
                    "year {y_i64} out of bounds. It must be in [1901, 2199]"
                )));
            }
            let y = y_i64 as Year;
            let month = Month::from_number(m)?;
            let len = month_length(month, is_leap_unchecked(y));
            if d > len {
                d = len;
            }
            Date::new(d, month, y)
        }
        TimeUnit::Years => {
            let (base_y, m, mut d) = date.ymd();
            let y_i64 = i64::from(base_y) + i64::from(n);
            if !(1901..=2199).contains(&y_i64) {
                return Err(QlError::OutOfRange(format!(
                    "year {y_i64} out of bounds. It must be in [1901, 2199]"
                )));
            }
            let y = y_i64 as Year;
            if d == 29 && m == Month::February && !is_leap_unchecked(y) {
                d = 28;
            }
            Date::new(d, m, y)
        }
        other => Err(QlError::InvalidArgument(format!(
            "undefined time units for date advance: {other}"
        ))),
    }
}

#[inline]
const fn is_gregorian_leap(y: Year) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
const fn is_leap_unchecked(y: Year) -> bool {
    if y == 1900 {
        // Matches Excel's 1900 leap-year bug (1900 is outside [1901, 2199] anyway)
        true
    } else {
        is_gregorian_leap(y)
    }
}

#[inline]
const fn month_length(m: Month, leap: bool) -> Day {
    const LENGTHS: [Day; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    const LEAP_LENGTHS: [Day; 12] = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let idx = (m.number() - 1) as usize;
    if leap {
        LEAP_LENGTHS[idx]
    } else {
        LENGTHS[idx]
    }
}

#[inline]
const fn month_offset(m: Month, leap: bool) -> Day {
    month_offset_idx(m.number(), leap)
}

#[inline]
const fn month_offset_idx(m: Integer, leap: bool) -> Day {
    const OFFSETS: [Day; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
    const LEAP_OFFSETS: [Day; 13] = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366];
    let idx = (m - 1) as usize;
    if leap {
        LEAP_OFFSETS[idx]
    } else {
        OFFSETS[idx]
    }
}

#[inline]
const fn month_from_idx(m: Integer) -> Month {
    match m {
        1 => Month::January,
        2 => Month::February,
        3 => Month::March,
        4 => Month::April,
        5 => Month::May,
        6 => Month::June,
        7 => Month::July,
        8 => Month::August,
        9 => Month::September,
        10 => Month::October,
        11 => Month::November,
        _ => Month::December,
    }
}

/// Serial number of December 31st of `y - 1` (for `y` in `1900..=2200`).
///
/// Matches QuantLib's `Date::yearOffset` lookup table identically.
#[inline]
const fn year_offset(y: Year) -> SerialNumber {
    if y <= 1900 {
        return 0;
    }
    // 1900 has 366 Excel days; years 1901..y follow standard Gregorian leap-year counts.
    let prev = y - 1;
    let years_since_1900 = prev - 1900;
    // Leap years in [1901, prev] = count divisible by 4 - count divisible by 100 + count divisible by 400
    let leaps = (prev / 4 - 1900 / 4) - (prev / 100 - 1900 / 100) + (prev / 400 - 1900 / 400);
    366 + years_since_1900 * 365 + leaps
}
