//! European Central Bank (ECB) reserve maintenance period dates and codes
//! matching `ql/time/ecb.hpp` and `ql/time/ecb.cpp`.

use crate::date::{Date, Month, SerialNumber, Year};
use rustingale_core::{QlError, Result};
use std::collections::BTreeSet;

/// Built-in QuantLib v1.44 ECB maintenance period start dates (2005–2024).
const BUILTIN_ECB_SERIALS: &[SerialNumber] = &[
    // 2005
    38371, 38391, 38420, 38455, 38483, 38511, 38546, 38574, 38602, 38637, 38665, 38692,
    // 2006
    38735, 38756, 38784, 38819, 38847, 38883, 38910, 38938, 38966, 39001, 39029, 39064,
    // 2007
    39099, 39127, 39155, 39190, 39217, 39246, 39274, 39302, 39337, 39365, 39400, 39428,
    // 2008
    39463, 39491, 39519, 39554, 39582, 39610, 39638, 39673, 39701, 39729, 39764, 39792,
    // 2009
    39834, 39855, 39883, 39911, 39946, 39974, 40002, 40037, 40065, 40100, 40128, 40155,
    // 2010
    40198, 40219, 40247, 40282, 40310, 40345, 40373, 40401, 40429, 40464, 40492, 40520,
    // 2011
    40562, 40583, 40611, 40646, 40674, 40709, 40737, 40765, 40800, 40828, 40856, 40891,
    // 2012
    40926, 40954, 40982, 41010, 41038, 41073, 41101, 41129, 41164, 41192, 41227, 41255,
    // 2013
    41290, 41318, 41346, 41374, 41402, 41437, 41465, 41493, 41528, 41556, 41591, 41619,
    // 2014
    41654, 41682, 41710, 41738, 41773, 41801, 41829, 41864, 41892, 41920, 41955, 41983,
    // 2015
    42032, 42074, 42116, 42165, 42207, 42256, 42305, 42347, // 2016
    42396, 42445, 42487, 42529, 42578, 42627, 42669, 42718, // 2017
    42760, 42809, 42858, 42900, 42942, 42991, 43040, 43089, // 2018
    43131, 43167, 43216, 43265, 43307, 43356, 43398, 43447, // 2019
    43495, 43537, 43572, 43628, 43677, 43726, 43768, 43817, // 2020
    43859, 43908, 43957, 43992, 44034, 44090, 44139, 44181, // 2021
    44223, 44272, 44314, 44363, 44405, 44454, 44503, 44552, // 2022
    44601, 44636, 44671, 44727, 44769, 44818, 44867, 44916, // 2023
    44965, 45007, 45056, 45098, 45140, 45189, 45231, 45280, // 2024
    45322, 45364, 45399, 45455, 45497, 45553, 45588, 45644,
];

/// Thread-safe, value-semantic ECB reserve maintenance date schedule.
///
/// Replaces QuantLib C++'s global mutable `ecbKnownDateSet` singleton while
/// preserving all `ECB::*` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ecb {
    dates: BTreeSet<Date>,
}

impl Default for Ecb {
    /// Returns an [`Ecb`] schedule populated with QuantLib's built-in 2005–2024 dates.
    fn default() -> Self {
        let dates = BUILTIN_ECB_SERIALS
            .iter()
            .map(|&s| Date::from_serial(s).expect("built-in ECB serial is valid"))
            .collect();
        Self { dates }
    }
}

impl Ecb {
    /// Returns a reference to the ordered set of known ECB dates.
    pub fn known_dates(&self) -> &BTreeSet<Date> {
        &self.dates
    }

    /// Inserts a date into this ECB date set.
    pub fn add_date(&mut self, d: Date) {
        self.dates.insert(d);
    }

    /// Removes a date from this ECB date set.
    pub fn remove_date(&mut self, d: Date) {
        self.dates.remove(&d);
    }

    /// Returns `true` if `d` is in this ECB date set.
    pub fn is_ecb_date(&self, d: Date) -> bool {
        self.dates.contains(&d)
    }

    /// Returns `true` if `code` is a valid 5-character ECB code (e.g. `"JAN06"`, `"mar58"`).
    pub fn is_ecb_code(code: &str) -> bool {
        let bytes = code.as_bytes();
        if bytes.len() != 5 {
            return false;
        }
        parse_month_code(&code[..3]).is_some()
            && bytes[3].is_ascii_digit()
            && bytes[4].is_ascii_digit()
    }

    /// Returns the ECB code (e.g. `"JAN06"`) for a known ECB date.
    pub fn code(&self, ecb_date: Date) -> Result<String> {
        if !self.is_ecb_date(ecb_date) {
            return Err(QlError::InvalidArgument(format!(
                "{ecb_date} is not a valid ECB date"
            )));
        }
        let month = ecb_date.month().short_upper();
        let y = (ecb_date.year() % 100) as u32;
        Ok(format!("{month}{y:02}"))
    }

    /// Returns the next ECB date strictly after `date`.
    pub fn next_date(&self, date: Date) -> Result<Date> {
        use std::ops::Bound;
        self.dates
            .range((Bound::Excluded(date), Bound::Unbounded))
            .next()
            .copied()
            .ok_or_else(|| {
                let last = self
                    .dates
                    .iter()
                    .next_back()
                    .map_or_else(|| "none".to_string(), ToString::to_string);
                QlError::OutOfRange(format!("ECB dates after {last} are unknown"))
            })
    }

    /// Returns all known ECB dates strictly after `date`.
    pub fn next_dates(&self, date: Date) -> Result<Vec<Date>> {
        use std::ops::Bound;
        let result: Vec<Date> = self
            .dates
            .range((Bound::Excluded(date), Bound::Unbounded))
            .copied()
            .collect();
        if result.is_empty() {
            let last = self
                .dates
                .iter()
                .next_back()
                .map_or_else(|| "none".to_string(), ToString::to_string);
            return Err(QlError::OutOfRange(format!(
                "ECB dates after {last} are unknown"
            )));
        }
        Ok(result)
    }

    /// Converts an ECB code (e.g. `"JAN05"`) to the corresponding ECB maintenance date
    /// relative to `reference_date`'s century.
    pub fn date(&self, ecb_code: &str, reference_date: Date) -> Result<Date> {
        if !Self::is_ecb_code(ecb_code) {
            return Err(QlError::InvalidArgument(format!(
                "{ecb_code} is not a valid ECB code"
            )));
        }
        let m = parse_month_code(&ecb_code[..3])
            .ok_or_else(|| QlError::InvalidArgument(format!("invalid ECB month: {ecb_code}")))?;
        let bytes = ecb_code.as_bytes();
        let mut y: Year = i32::from(bytes[3] - b'0') * 10 + i32::from(bytes[4] - b'0');
        let ref_year_two = reference_date.year() % 100;
        y += reference_date.year() - ref_year_two;
        if y < Date::min_date().year() {
            return self.next_date(Date::min_date());
        }
        let prev = Date::new(1, m, y)?.checked_add_days(-1)?;
        self.next_date(prev)
    }

    /// Returns the next monthly ECB code following `ecb_code` (e.g. `"DEC99"` -> `"JAN00"`).
    pub fn next_code(ecb_code: &str) -> Result<String> {
        if !Self::is_ecb_code(ecb_code) {
            return Err(QlError::InvalidArgument(format!(
                "{ecb_code} is not a valid ECB code"
            )));
        }
        let m = parse_month_code(&ecb_code[..3])
            .ok_or_else(|| QlError::InvalidArgument(format!("invalid ECB month: {ecb_code}")))?;
        let bytes = ecb_code.as_bytes();
        let y = (i32::from(bytes[3] - b'0') * 10 + i32::from(bytes[4] - b'0')) as u32;
        if m == Month::December {
            let next_y = (y + 1) % 100;
            Ok(format!("JAN{next_y:02}"))
        } else {
            let next_m = Month::from_number(m.number() + 1)?;
            Ok(format!("{}{y:02}", next_m.short_upper()))
        }
    }
}

fn parse_month_code(s: &str) -> Option<Month> {
    if s.len() != 3 || !s.is_ascii() {
        return None;
    }
    let upper = s.to_ascii_uppercase();
    match upper.as_str() {
        "JAN" => Some(Month::January),
        "FEB" => Some(Month::February),
        "MAR" => Some(Month::March),
        "APR" => Some(Month::April),
        "MAY" => Some(Month::May),
        "JUN" => Some(Month::June),
        "JUL" => Some(Month::July),
        "AUG" => Some(Month::August),
        "SEP" => Some(Month::September),
        "OCT" => Some(Month::October),
        "NOV" => Some(Month::November),
        "DEC" => Some(Month::December),
        _ => None,
    }
}
