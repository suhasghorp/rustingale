//! Base [`InterestRateIndex`] trait and shared helpers matching
//! `ql/indexes/interestrateindex.{hpp,cpp}` and `ql/cashflows/rateaveraging.hpp`.

use crate::index::Index;
use rustingale_core::{Integer, Natural, QlError, Rate, Result};
use rustingale_currencies::Currency;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};

/// Rate-averaging convention for multi-fixing coupons and OIS indexes
/// (`QuantLib::RateAveraging::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RateAveragingType {
    /// Compounded daily rate averaging.
    #[default]
    Compound,
    /// Simple (arithmetic) daily rate averaging.
    Simple,
}

/// Base trait for interest-rate indexes (`QuantLib::InterestRateIndex`).
pub trait InterestRateIndex: Index {
    /// Returns the index family name (e.g., `"Euribor"`, `"USDLibor"`, `"SOFR"`).
    fn family_name(&self) -> &str;

    /// Returns the index tenor (normalized from multiples of 12 months to years).
    fn tenor(&self) -> Period;

    /// Returns the number of fixing (settlement) days.
    fn fixing_days(&self) -> Natural;

    /// Returns the index currency.
    fn currency(&self) -> &Currency;

    /// Returns the day-count convention of the index.
    fn day_counter(&self) -> &DayCounter;

    /// Computes the fixing date corresponding to `value_date`.
    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.fixing_calendar().advance(
            value_date,
            -(self.fixing_days() as Integer),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    }

    /// Computes the value date corresponding to `fixing_date`.
    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(QlError::InvalidArgument(format!(
                "Fixing date {fixing_date} is not valid"
            )));
        }
        self.fixing_calendar().advance(
            fixing_date,
            self.fixing_days() as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    }

    /// Computes the maturity date corresponding to `value_date`.
    fn maturity_date(&self, value_date: Date) -> Result<Date>;

    /// Forecasts the fixing rate for `fixing_date` from the attached term structure.
    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate>;
}

/// Shared metadata header for concrete [`InterestRateIndex`] implementations.
#[derive(Debug, Clone)]
pub(crate) struct InterestRateIndexHeader {
    pub(crate) family_name: String,
    pub(crate) tenor: Period,
    pub(crate) fixing_days: Natural,
    pub(crate) currency: Currency,
    pub(crate) day_counter: DayCounter,
    pub(crate) fixing_calendar: Calendar,
    pub(crate) name: String,
}

impl InterestRateIndexHeader {
    /// Constructs a header, normalizing multiples of 12 months to years while leaving
    /// days untouched (matching `InterestRateIndex::InterestRateIndex`).
    pub(crate) fn new(
        family_name: impl Into<String>,
        tenor: Period,
        fixing_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        day_counter: DayCounter,
    ) -> Self {
        let family_name = family_name.into();
        let normalized_tenor = normalize_index_tenor(tenor);
        let name = format_index_name(&family_name, normalized_tenor, fixing_days, &day_counter);
        Self {
            family_name,
            tenor: normalized_tenor,
            fixing_days,
            currency,
            day_counter,
            fixing_calendar,
            name,
        }
    }
}

/// Normalizes multiples of 12 months to years while leaving `Days` and `Weeks` untouched,
/// matching `InterestRateIndex` constructor behavior in QuantLib C++.
#[inline]
pub(crate) fn normalize_index_tenor(tenor: Period) -> Period {
    if tenor.units() == TimeUnit::Months && tenor.length() % 12 == 0 {
        Period::new(tenor.length() / 12, TimeUnit::Years)
    } else {
        tenor
    }
}

/// Formats the canonical QuantLib index name, e.g. `"Euribor6M Actual/360"` or `"SOFRON Actual/360"`.
pub(crate) fn format_index_name(
    family_name: &str,
    tenor: Period,
    fixing_days: Natural,
    day_counter: &DayCounter,
) -> String {
    let tenor_str = if tenor == Period::new(1, TimeUnit::Days) {
        match fixing_days {
            0 => "ON".to_string(),
            1 => "TN".to_string(),
            2 => "SN".to_string(),
            _ => tenor.to_string(),
        }
    } else {
        tenor.to_string()
    };
    format!("{family_name}{tenor_str} {}", day_counter.name())
}

/// Standard `InterestRateIndex::fixing` resolution algorithm matching `interestrateindex.cpp`.
pub(crate) fn resolve_interest_rate_fixing<T: InterestRateIndex + ?Sized>(
    index: &T,
    fixing_date: Date,
    eval_date: Date,
    forecast_todays_fixing: bool,
    enforces_todays_historic_fixings: bool,
) -> Result<Rate> {
    if !index.is_valid_fixing_date(fixing_date) {
        return Err(QlError::InvalidArgument(format!(
            "Fixing date {fixing_date} is not valid"
        )));
    }

    if fixing_date > eval_date || (fixing_date == eval_date && forecast_todays_fixing) {
        return index.forecast_fixing(fixing_date);
    }

    if fixing_date < eval_date || enforces_todays_historic_fixings {
        return index.past_fixing(fixing_date)?.ok_or_else(|| {
            QlError::MissingData(format!("Missing {} fixing for {fixing_date}", index.name()))
        });
    }

    // fixing_date == eval_date && !forecast_todays_fixing && !enforces_todays_historic_fixings
    if let Ok(Some(past)) = index.past_fixing(fixing_date) {
        return Ok(past);
    }
    index.forecast_fixing(fixing_date)
}
