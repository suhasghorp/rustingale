//! Input and numerical validation helpers for MCP tool parameters and outputs.

use chrono::{Datelike, NaiveDate};
use rustingale::{Date, Month, Period, TimeUnit};

/// Verifies that all provided floating-point values are finite (`!NaN && !Inf`).
///
/// `serde_json` serializes `NaN` and `Infinity` as `null`, which violates
/// `"type": "number"` in `outputSchema`.
pub fn ensure_finite(values: &[(&str, f64)]) -> Result<(), String> {
    for &(name, value) in values {
        if !value.is_finite() {
            return Err(format!(
                "Numerical output '{name}' is non-finite ({value}); check market inputs."
            ));
        }
    }
    Ok(())
}

/// Parses a tenor string like `"1D"`, `"2W"`, `"6M"`, or `"10Y"` into a Rustingale [`Period`].
pub fn parse_tenor(tenor: &str) -> Result<Period, String> {
    if tenor.len() < 2 {
        return Err(format!(
            "Invalid tenor '{tenor}'. Expected positive integer followed by D, W, M, or Y (e.g. '3M', '5Y')."
        ));
    }
    let (num_str, unit_str) = tenor.split_at(tenor.len() - 1);
    if !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "Invalid tenor '{tenor}'. Expected digits followed by D, W, M, or Y (e.g. '3M', '5Y')."
        ));
    }
    let length: i32 = num_str
        .parse()
        .map_err(|_| format!("Tenor length out of range in '{tenor}'."))?;
    if length <= 0 {
        return Err(format!("Tenor length must be positive in '{tenor}'."));
    }
    let unit = match unit_str {
        "D" => TimeUnit::Days,
        "W" => TimeUnit::Weeks,
        "M" => TimeUnit::Months,
        "Y" => TimeUnit::Years,
        _ => {
            return Err(format!(
                "Invalid tenor unit in '{tenor}'. Expected D, W, M, or Y."
            ));
        }
    };
    Ok(Period::new(length, unit))
}

/// Converts a [`chrono::NaiveDate`] to a Rustingale [`Date`].
pub fn to_ql_date(date: NaiveDate) -> Result<Date, String> {
    let month = match date.month() {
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
        12 => Month::December,
        m => return Err(format!("Invalid month number: {m}")),
    };
    let day = i32::try_from(date.day()).map_err(|e| e.to_string())?;
    Date::new(day, month, date.year()).map_err(|e| format!("Invalid date {date}: {e}"))
}

/// Converts a Rustingale [`Date`] back to a [`chrono::NaiveDate`].
pub fn from_ql_date(date: Date) -> Result<NaiveDate, String> {
    let month = match date.month() {
        Month::January => 1,
        Month::February => 2,
        Month::March => 3,
        Month::April => 4,
        Month::May => 5,
        Month::June => 6,
        Month::July => 7,
        Month::August => 8,
        Month::September => 9,
        Month::October => 10,
        Month::November => 11,
        Month::December => 12,
    };
    let day = u32::try_from(date.day_of_month()).map_err(|e| e.to_string())?;
    NaiveDate::from_ymd_opt(date.year(), month, day)
        .ok_or_else(|| format!("Failed to convert Rustingale date {date} to NaiveDate"))
}
