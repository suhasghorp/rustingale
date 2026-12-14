//! Australian Securities Exchange (ASX) date and code helpers matching `ql/time/asx.hpp`
//! and `ql/time/asx.cpp`.

use crate::date::{Date, Month, Year};
use crate::weekday::Weekday;
use rustingale_core::{QlError, Result};

const ALL_MONTH_CODES: &[u8; 12] = b"FGHJKMNQUVXZ";

/// Returns `true` if `date` is an ASX date (2nd Friday of the month; if `main_cycle` is
/// `true`, restricted to March, June, September, December).
pub fn is_asx_date(date: Date, main_cycle: bool) -> bool {
    if date.weekday() != Weekday::Friday {
        return false;
    }
    let (_, m, d, _) = date.ymd_doy();
    if !(8..=14).contains(&d) {
        return false;
    }
    if !main_cycle {
        return true;
    }
    matches!(
        m,
        Month::March | Month::June | Month::September | Month::December
    )
}

/// Returns `true` if `code` is a valid 2-character ASX code.
pub fn is_asx_code(code: &str, main_cycle: bool) -> bool {
    let bytes = code.as_bytes();
    if bytes.len() != 2 || !bytes[1].is_ascii_digit() {
        return false;
    }
    let first = bytes[0].to_ascii_uppercase();
    if main_cycle {
        matches!(first, b'H' | b'M' | b'U' | b'Z')
    } else {
        ALL_MONTH_CODES.contains(&first)
    }
}

/// Returns the 2-character ASX code for an ASX date.
pub fn code(date: Date) -> Result<String> {
    if !is_asx_date(date, false) {
        return Err(QlError::InvalidArgument(format!(
            "{date} is not an ASX date"
        )));
    }
    let month_char = ALL_MONTH_CODES[(date.month().number() - 1) as usize] as char;
    let year_digit = (date.year() % 10) as u32;
    Ok(format!("{month_char}{year_digit}"))
}

/// Returns the ASX date corresponding to `asx_code` on or after `reference_date`.
pub fn date(asx_code: &str, reference_date: Date) -> Result<Date> {
    if !is_asx_code(asx_code, false) {
        return Err(QlError::InvalidArgument(format!(
            "{asx_code} is not a valid ASX code"
        )));
    }
    let bytes = asx_code.as_bytes();
    let first = bytes[0].to_ascii_uppercase();
    let idx = ALL_MONTH_CODES
        .iter()
        .position(|&c| c == first)
        .ok_or_else(|| QlError::InvalidArgument(format!("invalid ASX month letter: {asx_code}")))?;
    let month = Month::from_number((idx + 1) as i32)?;

    let mut y: Year = i32::from(bytes[1] - b'0');
    if y == 0 && reference_date.year() <= 1909 {
        y += 10;
    }
    let ref_year_digit = reference_date.year() % 10;
    y += reference_date.year() - ref_year_digit;

    let result = next_date(Date::new(1, month, y)?, false)?;
    if result >= reference_date {
        Ok(result)
    } else {
        next_date(Date::new(1, month, y + 10)?, false)
    }
}

/// Returns the next ASX date strictly following `ref_date`.
pub fn next_date(ref_date: Date, main_cycle: bool) -> Result<Date> {
    let (mut y, month_enum, dom) = ref_date.ymd();
    let mut m = month_enum.number();

    let offset = if main_cycle { 3 } else { 1 };
    let mut skip_months = offset - (m % offset);
    if skip_months != offset || dom > 14 {
        skip_months += m;
        if skip_months <= 12 {
            m = skip_months;
        } else {
            m = skip_months - 12;
            y += 1;
        }
    }

    let month = Month::from_number(m)?;
    let result = Date::nth_weekday(2, Weekday::Friday, month, y)?;
    if result <= ref_date {
        next_date(Date::new(15, month, y)?, main_cycle)
    } else {
        Ok(result)
    }
}

/// Returns the next ASX date strictly following `asx_code`.
pub fn next_date_from_code(asx_code: &str, main_cycle: bool, reference_date: Date) -> Result<Date> {
    let asx_date = date(asx_code, reference_date)?;
    next_date(asx_date.checked_add_days(1)?, main_cycle)
}

/// Returns the ASX code of the next ASX date strictly following `ref_date`.
pub fn next_code(ref_date: Date, main_cycle: bool) -> Result<String> {
    code(next_date(ref_date, main_cycle)?)
}

/// Returns the ASX code of the next ASX date strictly following `asx_code`.
pub fn next_code_from_code(
    asx_code: &str,
    main_cycle: bool,
    reference_date: Date,
) -> Result<String> {
    code(next_date_from_code(asx_code, main_cycle, reference_date)?)
}

/// ASX futures expiry dates (2nd Friday of the month) and codes.
#[derive(Debug, Clone, Copy)]
pub struct Asx;

impl Asx {
    /// Returns `true` if `date` is an ASX date (2nd Friday of the month; if `main_cycle` is
    /// `true`, restricted to March, June, September, December).
    pub fn is_asx_date(date: Date, main_cycle: bool) -> bool {
        is_asx_date(date, main_cycle)
    }

    /// Returns `true` if `code` is a valid 2-character ASX code.
    pub fn is_asx_code(code: &str, main_cycle: bool) -> bool {
        is_asx_code(code, main_cycle)
    }

    /// Returns the 2-character ASX code for an ASX date.
    pub fn code(date: Date) -> Result<String> {
        code(date)
    }

    /// Returns the ASX date corresponding to `asx_code` on or after `reference_date`.
    pub fn date(asx_code: &str, reference_date: Date) -> Result<Date> {
        date(asx_code, reference_date)
    }

    /// Returns the next ASX date strictly following `ref_date`.
    pub fn next_date(ref_date: Date, main_cycle: bool) -> Result<Date> {
        next_date(ref_date, main_cycle)
    }

    /// Returns the next ASX date strictly following `asx_code`.
    pub fn next_date_from_code(
        asx_code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<Date> {
        next_date_from_code(asx_code, main_cycle, reference_date)
    }

    /// Returns the ASX code of the next ASX date strictly following `ref_date`.
    pub fn next_code(ref_date: Date, main_cycle: bool) -> Result<String> {
        next_code(ref_date, main_cycle)
    }

    /// Returns the ASX code of the next ASX date strictly following `asx_code`.
    pub fn next_code_from_code(
        asx_code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<String> {
        next_code_from_code(asx_code, main_cycle, reference_date)
    }
}
