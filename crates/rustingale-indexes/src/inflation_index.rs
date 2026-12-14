//! Inflation indexes and CPI interpolation helpers matching
//! `ql/indexes/inflationindex.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::index::{Index, check_native_fixings_allowed};
use crate::region::Region;
use rustingale_core::{QlError, Rate, Real, Result};
use rustingale_currencies::Currency;
use rustingale_termstructures::{
    YoYInflationTermStructure, ZeroInflationTermStructure, inflation_period,
    inflation_year_fraction,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, Frequency, Period, TimeUnit};
use std::sync::Arc;

/// Interpolation convention used when observing CPI or YoY inflation fixings
/// (`QuantLib::CPI::InterpolationType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CpiInterpolationType {
    /// Same interpolation as index (deprecated in QuantLib v1.43; treated as [`Self::Flat`]).
    AsIndex,
    /// Flat from previous fixing.
    #[default]
    Flat,
    /// Linearly between bracketing fixings.
    Linear,
}

/// Base trait for inflation-rate indexes (`QuantLib::InflationIndex`).
pub trait InflationIndex: Index {
    /// Returns the index family name (e.g., `"CPI"`, `"HICP"`, `"RPI"`).
    fn family_name(&self) -> &str;

    /// Returns the geographical/economic [`Region`].
    fn region(&self) -> &Region;

    /// Returns `true` if the index is subject to revision after publication.
    fn revised(&self) -> bool;

    /// Returns the publication frequency of the index.
    fn frequency(&self) -> Frequency;

    /// Returns the publication availability lag of the index.
    fn availability_lag(&self) -> Period;

    /// Returns the index currency.
    fn currency(&self) -> &Currency;
}

#[derive(Debug, Clone)]
struct InflationIndexHeader {
    family_name: String,
    region: Region,
    revised: bool,
    frequency: Frequency,
    availability_lag: Period,
    currency: Currency,
    name: String,
    fixing_history: FixingHistory,
}

impl InflationIndexHeader {
    fn new(
        family_name: impl Into<String>,
        region: Region,
        revised: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
    ) -> Self {
        let family_name = family_name.into();
        let name = format!("{} {family_name}", region.name());
        Self {
            family_name,
            region,
            revised,
            frequency,
            availability_lag,
            currency,
            name,
            fixing_history: FixingHistory::new(),
        }
    }
}

fn add_inflation_period_fixing<I: InflationIndex + ?Sized>(
    index: &I,
    fixing_date: Date,
    fixing: Real,
    force_overwrite: bool,
) -> Result<()> {
    check_native_fixings_allowed(index)?;
    let (start, end) = inflation_period(fixing_date, index.frequency())?;
    let n = (end - start) + 1;
    let mut dates = Vec::with_capacity(n as usize);
    for i in 0..n {
        dates.push(start.checked_add_days(i)?);
    }
    let values = vec![fixing; dates.len()];
    index
        .fixing_history()
        .add_fixings(&index.name(), &dates, &values, |_| true, force_overwrite)
}

/// Base class for zero-coupon inflation indexes (`QuantLib::ZeroInflationIndex`).
#[derive(Clone)]
pub struct ZeroInflationIndex {
    header: InflationIndexHeader,
    zero_inflation: Option<Arc<dyn ZeroInflationTermStructure>>,
}

impl std::fmt::Debug for ZeroInflationIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroInflationIndex")
            .field("name", &self.header.name)
            .field("region", &self.header.region)
            .field("frequency", &self.header.frequency)
            .field("availability_lag", &self.header.availability_lag)
            .field("has_ts", &self.zero_inflation.is_some())
            .finish_non_exhaustive()
    }
}

impl ZeroInflationIndex {
    /// Creates a `ZeroInflationIndex` with an optional zero-inflation term structure.
    pub fn new(
        family_name: impl Into<String>,
        region: Region,
        revised: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
        zero_inflation: Option<Arc<dyn ZeroInflationTermStructure>>,
    ) -> Self {
        Self {
            header: InflationIndexHeader::new(
                family_name,
                region,
                revised,
                frequency,
                availability_lag,
                currency,
            ),
            zero_inflation,
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.header.fixing_history = fixing_history;
        self
    }

    /// Returns the attached zero-inflation term structure, if any.
    #[inline]
    pub fn zero_inflation_term_structure(&self) -> Option<&Arc<dyn ZeroInflationTermStructure>> {
        self.zero_inflation.as_ref()
    }

    /// Returns a clone linked to a different [`ZeroInflationTermStructure`].
    pub fn clone_with_ts(&self, ts: Option<Arc<dyn ZeroInflationTermStructure>>) -> Self {
        Self {
            header: self.header.clone(),
            zero_inflation: ts,
        }
    }

    /// Returns the start date of the latest inflation period for which a fixing is stored.
    pub fn last_fixing_date(&self) -> Result<Date> {
        let ts = self.time_series();
        if ts.is_empty() {
            return Err(QlError::MissingData(format!(
                "no fixings stored for {}",
                self.header.name
            )));
        }
        let last = ts.last_date()?;
        Ok(inflation_period(last, self.header.frequency)?.0)
    }

    /// Returns `true` if `fixing_date` must be forecast from the term structure
    /// given `eval_date`.
    pub fn needs_forecast(&self, fixing_date: Date, eval_date: Date) -> Result<bool> {
        let lagged = eval_date.checked_sub_period(self.header.availability_lag)?;
        let latest_possible = inflation_period(lagged, self.header.frequency)?;
        let fixing_period = inflation_period(fixing_date, self.header.frequency)?;
        let latest_needed_date = fixing_period.0;

        if latest_needed_date < latest_possible.0 {
            Ok(false)
        } else if latest_needed_date > latest_possible.1 {
            Ok(true)
        } else {
            Ok(self
                .header
                .fixing_history
                .past_fixing(&self.header.name, latest_needed_date)
                .is_none())
        }
    }

    fn forecast_fixing(&self, fixing_date: Date, eval_date: Date) -> Result<Real> {
        let ts = self.zero_inflation.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "null zero-inflation term structure set to {}",
                self.header.name
            ))
        })?;
        let base_date = ts.base_date();
        if self.needs_forecast(base_date, eval_date)? {
            return Err(QlError::MissingData(format!(
                "{} index fixing at base date {base_date} is not available",
                self.header.name
            )));
        }
        let base_fixing = self.fixing(base_date, eval_date, false)?;
        let (first_date_in_period, _) = inflation_period(fixing_date, self.header.frequency)?;
        let z1 = ts.zero_rate(first_date_in_period, false)?;
        let t1 = inflation_year_fraction(
            self.header.frequency,
            false,
            ts.day_counter(),
            base_date,
            first_date_in_period,
        )?;
        if z1 <= -1.0 {
            return Ok(0.0);
        }
        Ok(base_fixing * (1.0 + z1).powf(t1))
    }

    /// Wraps this index in an `Arc<ZeroInflationIndex>`.
    pub fn into_arc(self) -> Arc<Self> {
        Arc::new(self)
    }
}

impl Index for ZeroInflationIndex {
    fn name(&self) -> String {
        self.header.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        NullCalendar::new().into()
    }

    fn is_valid_fixing_date(&self, _fixing_date: Date) -> bool {
        true
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.header.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        _forecast_todays_fixing: bool,
    ) -> Result<Real> {
        if self.needs_forecast(fixing_date, eval_date)? {
            self.forecast_fixing(fixing_date, eval_date)
        } else {
            let p_start = inflation_period(fixing_date, self.header.frequency)?.0;
            self.past_fixing(fixing_date)?.ok_or_else(|| {
                QlError::MissingData(format!("Missing {} fixing for {p_start}", self.header.name))
            })
        }
    }

    fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
        let p = inflation_period(fixing_date, self.header.frequency)?;
        Ok(self
            .header
            .fixing_history
            .past_fixing(&self.header.name, p.0))
    }

    fn add_fixing(&self, fixing_date: Date, fixing: Real, force_overwrite: bool) -> Result<()> {
        add_inflation_period_fixing(self, fixing_date, fixing, force_overwrite)
    }
}

impl InflationIndex for ZeroInflationIndex {
    fn family_name(&self) -> &str {
        &self.header.family_name
    }

    fn region(&self) -> &Region {
        &self.header.region
    }

    fn revised(&self) -> bool {
        self.header.revised
    }

    fn frequency(&self) -> Frequency {
        self.header.frequency
    }

    fn availability_lag(&self) -> Period {
        self.header.availability_lag
    }

    fn currency(&self) -> &Currency {
        &self.header.currency
    }
}

/// Year-on-year inflation index (`QuantLib::YoYInflationIndex`), either
/// ratio-based from an underlying [`ZeroInflationIndex`] or directly quoted.
#[derive(Clone)]
pub struct YoYInflationIndex {
    header: InflationIndexHeader,
    ratio: bool,
    interpolated: bool,
    underlying_index: Option<Arc<ZeroInflationIndex>>,
    yoy_inflation: Option<Arc<dyn YoYInflationTermStructure>>,
}

impl std::fmt::Debug for YoYInflationIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYInflationIndex")
            .field("name", &self.header.name)
            .field("ratio", &self.ratio)
            .field("frequency", &self.header.frequency)
            .field("has_ts", &self.yoy_inflation.is_some())
            .finish_non_exhaustive()
    }
}

impl YoYInflationIndex {
    /// Creates a ratio-based `YoYInflationIndex` from an underlying [`ZeroInflationIndex`].
    pub fn from_underlying(
        underlying_index: Arc<ZeroInflationIndex>,
        yoy_inflation: Option<Arc<dyn YoYInflationTermStructure>>,
    ) -> Self {
        let mut header = InflationIndexHeader::new(
            format!("YYR_{}", underlying_index.family_name()),
            underlying_index.region().clone(),
            underlying_index.revised(),
            underlying_index.frequency(),
            underlying_index.availability_lag(),
            underlying_index.currency().clone(),
        );
        header.fixing_history = underlying_index.fixing_history().clone();
        Self {
            header,
            ratio: true,
            interpolated: false,
            underlying_index: Some(underlying_index),
            yoy_inflation,
        }
    }

    /// Creates a quoted (non-ratio) `YoYInflationIndex`.
    pub fn new(
        family_name: impl Into<String>,
        region: Region,
        revised: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
        yoy_inflation: Option<Arc<dyn YoYInflationTermStructure>>,
    ) -> Self {
        Self {
            header: InflationIndexHeader::new(
                family_name,
                region,
                revised,
                frequency,
                availability_lag,
                currency,
            ),
            ratio: false,
            interpolated: false,
            underlying_index: None,
            yoy_inflation,
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.header.fixing_history = fixing_history;
        self
    }

    /// Returns `true` if this index is defined as a ratio of an underlying zero index.
    #[inline]
    pub const fn ratio(&self) -> bool {
        self.ratio
    }

    /// Returns `true` if legacy index-level interpolation is enabled (default `false`).
    #[inline]
    pub const fn interpolated(&self) -> bool {
        self.interpolated
    }

    /// Returns the underlying [`ZeroInflationIndex`] if `ratio() == true`.
    #[inline]
    pub fn underlying_index(&self) -> Option<&Arc<ZeroInflationIndex>> {
        self.underlying_index.as_ref()
    }

    /// Returns the attached YoY inflation term structure, if any.
    #[inline]
    pub fn yoy_inflation_term_structure(&self) -> Option<&Arc<dyn YoYInflationTermStructure>> {
        self.yoy_inflation.as_ref()
    }

    /// Returns a clone linked to a different [`YoYInflationTermStructure`].
    pub fn clone_with_ts(&self, ts: Option<Arc<dyn YoYInflationTermStructure>>) -> Self {
        Self {
            header: self.header.clone(),
            ratio: self.ratio,
            interpolated: self.interpolated,
            underlying_index: self.underlying_index.clone(),
            yoy_inflation: ts,
        }
    }

    /// Returns the start date of the latest inflation period for which a fixing is stored.
    pub fn last_fixing_date(&self) -> Result<Date> {
        if let Some(underlying) = &self.underlying_index {
            return underlying.last_fixing_date();
        }
        let ts = self.time_series();
        if ts.is_empty() {
            return Err(QlError::MissingData(format!(
                "no fixings stored for {}",
                self.header.name
            )));
        }
        let last = ts.last_date()?;
        Ok(inflation_period(last, self.header.frequency)?.0)
    }

    /// Returns `true` if `fixing_date` must be forecast from the term structure
    /// given `eval_date`.
    pub fn needs_forecast(&self, fixing_date: Date, eval_date: Date) -> Result<bool> {
        let fixing_period = inflation_period(fixing_date, self.header.frequency)?;
        let latest_needed_date = if !self.interpolated || fixing_date == fixing_period.0 {
            fixing_period.0
        } else {
            fixing_period.1.checked_add_days(1)?
        };

        if let Some(underlying) = &self.underlying_index {
            return underlying.needs_forecast(latest_needed_date, eval_date);
        }

        let lagged = eval_date.checked_sub_period(self.header.availability_lag)?;
        let latest_possible = inflation_period(lagged, self.header.frequency)?;

        if latest_needed_date < latest_possible.0 {
            Ok(false)
        } else if latest_needed_date > latest_possible.1 {
            Ok(true)
        } else {
            Ok(self
                .header
                .fixing_history
                .past_fixing(&self.header.name, latest_needed_date)
                .is_none())
        }
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        let ts = self.yoy_inflation.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "null YoY inflation term structure set to {}",
                self.header.name
            ))
        })?;
        let d = if self.interpolated {
            fixing_date
        } else {
            inflation_period(fixing_date, self.header.frequency)?.0
        };
        ts.yoy_rate(d, false)
    }

    fn ratio_fixing_at(
        &self,
        underlying: &ZeroInflationIndex,
        fixing_date: Date,
        eval_date: Option<Date>,
    ) -> Result<Option<Rate>> {
        let prev_year = fixing_date.checked_sub_period(Period::new(1, TimeUnit::Years))?;
        if !self.interpolated {
            let p1 = inflation_period(fixing_date, underlying.frequency())?.0;
            let p0 = inflation_period(prev_year, underlying.frequency())?.0;
            let (f1, f0) = match eval_date {
                Some(ed) => (
                    Some(underlying.fixing(p1, ed, false)?),
                    Some(underlying.fixing(p0, ed, false)?),
                ),
                None => (underlying.past_fixing(p1)?, underlying.past_fixing(p0)?),
            };
            return match (f1, f0) {
                (Some(z1), Some(z0)) => Ok(Some(z1 / z0 - 1.0)),
                _ => Ok(None),
            };
        }
        let interp = CpiInterpolationType::Linear;
        if let Some(ed) = eval_date {
            let z1 = Cpi::lagged_fixing(
                underlying,
                fixing_date,
                ed,
                Period::new(0, TimeUnit::Months),
                interp,
            )?;
            let z0 = Cpi::lagged_fixing(
                underlying,
                prev_year,
                ed,
                Period::new(0, TimeUnit::Months),
                interp,
            )?;
            Ok(Some(z1 / z0 - 1.0))
        } else {
            let p1 = inflation_period(fixing_date, underlying.frequency())?;
            let p0 = inflation_period(prev_year, underlying.frequency())?;
            let Some(i1_0) = underlying.past_fixing(p1.0)? else {
                return Ok(None);
            };
            let Some(i0_0) = underlying.past_fixing(p0.0)? else {
                return Ok(None);
            };
            let z1 = if fixing_date == p1.0 {
                i1_0
            } else {
                let Some(i1_1) = underlying.past_fixing(p1.1.checked_add_days(1)?)? else {
                    return Ok(None);
                };
                let dp = Real::from(p1.1.checked_add_days(1)? - p1.0);
                let dl = Real::from(fixing_date - p1.0);
                i1_0 + (i1_1 - i1_0) * dl / dp
            };
            let z0 = if prev_year == p0.0 {
                i0_0
            } else {
                let Some(i0_1) = underlying.past_fixing(p0.1.checked_add_days(1)?)? else {
                    return Ok(None);
                };
                let dp = Real::from(p0.1.checked_add_days(1)? - p0.0);
                let dl = Real::from(prev_year - p0.0);
                i0_0 + (i0_1 - i0_0) * dl / dp
            };
            Ok(Some(z1 / z0 - 1.0))
        }
    }
}

impl Index for YoYInflationIndex {
    fn name(&self) -> String {
        self.header.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        NullCalendar::new().into()
    }

    fn is_valid_fixing_date(&self, _fixing_date: Date) -> bool {
        true
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.header.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        _forecast_todays_fixing: bool,
    ) -> Result<Real> {
        if self.needs_forecast(fixing_date, eval_date)? {
            return self.forecast_fixing(fixing_date);
        }
        if let Some(underlying) = &self.underlying_index {
            return self
                .ratio_fixing_at(underlying, fixing_date, Some(eval_date))?
                .ok_or_else(|| {
                    QlError::MissingData(format!(
                        "Missing {} fixing for {fixing_date}",
                        self.header.name
                    ))
                });
        }
        let (period_start, period_end) = inflation_period(fixing_date, self.header.frequency)?;
        let yy0 = self
            .header
            .fixing_history
            .past_fixing(&self.header.name, period_start)
            .ok_or_else(|| {
                QlError::MissingData(format!(
                    "Missing {} fixing for {period_start}",
                    self.header.name
                ))
            })?;
        if !self.interpolated || fixing_date == period_start {
            Ok(yy0)
        } else {
            let next_start = period_end.checked_add_days(1)?;
            let dp = Real::from(next_start - period_start);
            let dl = Real::from(fixing_date - period_start);
            let yy1 = self
                .header
                .fixing_history
                .past_fixing(&self.header.name, next_start)
                .ok_or_else(|| {
                    QlError::MissingData(format!(
                        "Missing {} fixing for {next_start}",
                        self.header.name
                    ))
                })?;
            Ok(yy0 + (yy1 - yy0) * dl / dp)
        }
    }

    fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
        if let Some(underlying) = &self.underlying_index {
            return self.ratio_fixing_at(underlying, fixing_date, None);
        }
        let (period_start, period_end) = inflation_period(fixing_date, self.header.frequency)?;
        let Some(yy0) = self
            .header
            .fixing_history
            .past_fixing(&self.header.name, period_start)
        else {
            return Ok(None);
        };
        if !self.interpolated || fixing_date == period_start {
            Ok(Some(yy0))
        } else {
            let next_start = period_end.checked_add_days(1)?;
            let Some(yy1) = self
                .header
                .fixing_history
                .past_fixing(&self.header.name, next_start)
            else {
                return Ok(None);
            };
            let dp = Real::from(next_start - period_start);
            let dl = Real::from(fixing_date - period_start);
            Ok(Some(yy0 + (yy1 - yy0) * dl / dp))
        }
    }

    fn add_fixing(&self, fixing_date: Date, fixing: Real, force_overwrite: bool) -> Result<()> {
        add_inflation_period_fixing(self, fixing_date, fixing, force_overwrite)
    }
}

impl InflationIndex for YoYInflationIndex {
    fn family_name(&self) -> &str {
        &self.header.family_name
    }

    fn region(&self) -> &Region {
        &self.header.region
    }

    fn revised(&self) -> bool {
        self.header.revised
    }

    fn frequency(&self) -> Frequency {
        self.header.frequency
    }

    fn availability_lag(&self) -> Period {
        self.header.availability_lag
    }

    fn currency(&self) -> &Currency {
        &self.header.currency
    }
}

/// CPI lagged fixing and YoY rate interpolation helpers (`QuantLib::CPI`).
#[derive(Debug, Clone, Copy)]
pub struct Cpi;

impl Cpi {
    /// Returns the interpolated zero-inflation fixing observed with `observation_lag`.
    pub fn lagged_fixing(
        index: &ZeroInflationIndex,
        date: Date,
        eval_date: Date,
        observation_lag: Period,
        interpolation_type: CpiInterpolationType,
    ) -> Result<Real> {
        let lagged_date = date.checked_sub_period(observation_lag)?;
        let freq = index.frequency();
        match interpolation_type {
            CpiInterpolationType::AsIndex | CpiInterpolationType::Flat => {
                let fixing_period = inflation_period(lagged_date, freq)?;
                index.fixing(fixing_period.0, eval_date, false)
            }
            CpiInterpolationType::Linear => {
                let fixing_period = inflation_period(lagged_date, freq)?;
                let interpolation_period = inflation_period(date, freq)?;
                let i0 = index.fixing(fixing_period.0, eval_date, false)?;
                if date == interpolation_period.0 {
                    return Ok(i0);
                }
                let i1 = index.fixing(fixing_period.1.checked_add_days(1)?, eval_date, false)?;
                let dp = Real::from(
                    interpolation_period.1.checked_add_days(1)? - interpolation_period.0,
                );
                let dl = Real::from(date - interpolation_period.0);
                Ok(i0 + (i1 - i0) * dl / dp)
            }
        }
    }

    /// Returns the interpolated year-on-year inflation rate observed with `observation_lag`.
    pub fn lagged_yoy_rate(
        index: &YoYInflationIndex,
        date: Date,
        eval_date: Date,
        observation_lag: Period,
        interpolation_type: CpiInterpolationType,
    ) -> Result<Rate> {
        let lagged_date = date.checked_sub_period(observation_lag)?;
        let freq = index.frequency();
        match interpolation_type {
            CpiInterpolationType::AsIndex => index.fixing(lagged_date, eval_date, false),
            CpiInterpolationType::Flat => {
                let fixing_period = inflation_period(lagged_date, freq)?;
                index.fixing(fixing_period.0, eval_date, false)
            }
            CpiInterpolationType::Linear => {
                if index.ratio()
                    && !index.needs_forecast(date, eval_date)?
                    && let Some(underlying) = index.underlying_index()
                {
                    let z1 = Self::lagged_fixing(
                        underlying,
                        date,
                        eval_date,
                        observation_lag,
                        interpolation_type,
                    )?;
                    let prev_year = date.checked_sub_period(Period::new(1, TimeUnit::Years))?;
                    let z0 = Self::lagged_fixing(
                        underlying,
                        prev_year,
                        eval_date,
                        observation_lag,
                        interpolation_type,
                    )?;
                    return Ok(z1 / z0 - 1.0);
                }
                let fixing_period = inflation_period(lagged_date, freq)?;
                let interpolation_period = inflation_period(date, freq)?;
                let y0 = index.fixing(fixing_period.0, eval_date, false)?;
                if date == interpolation_period.0 {
                    return Ok(y0);
                }
                let y1 = index.fixing(fixing_period.1.checked_add_days(1)?, eval_date, false)?;
                let dp = Real::from(
                    interpolation_period.1.checked_add_days(1)? - interpolation_period.0,
                );
                let dl = Real::from(date - interpolation_period.0);
                Ok(y0 + (y1 - y0) * dl / dp)
            }
        }
    }
}
