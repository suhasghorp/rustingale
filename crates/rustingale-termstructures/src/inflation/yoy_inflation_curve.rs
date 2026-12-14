//! Year-on-year inflation curves matching
//! `ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp`.

use crate::inflation::inflation_term_structure::{
    InflationHeader, YoYInflationTermStructure, impl_inflation_term_structure_boilerplate,
    validate_seasonality,
};
use crate::inflation::seasonality::Seasonality;
use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use rustingale_core::{Rate, Real, Result, Time, ql_require};
use rustingale_math::interpolations::{Interpolator, Linear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency};
use std::sync::Arc;

/// Year-on-year inflation term structure based on interpolation of YoY rates
/// (`QuantLib::InterpolatedYoYInflationCurve`).
#[derive(Debug, Clone)]
pub struct InterpolatedYoYInflationCurve {
    header: TermStructureHeader,
    inflation: InflationHeader,
    curve: InterpolatedCurveData,
}

/// Year-on-year inflation curve using default [`Linear`] interpolation
/// (`QuantLib::YoYInflationCurve`).
pub type YoYInflationCurve = InterpolatedYoYInflationCurve;

impl InterpolatedYoYInflationCurve {
    /// Creates an `InterpolatedYoYInflationCurve` using [`Linear`] interpolation.
    pub fn new(
        reference_date: Date,
        dates: Vec<Date>,
        rates: Vec<Rate>,
        frequency: Frequency,
        day_counter: DayCounter,
        seasonality: Option<Arc<dyn Seasonality>>,
    ) -> Result<Self> {
        Self::with_interpolator(
            reference_date,
            dates,
            rates,
            frequency,
            day_counter,
            seasonality,
            &Linear,
        )
    }

    /// Creates an `InterpolatedYoYInflationCurve` with a custom `interpolator`.
    pub fn with_interpolator(
        reference_date: Date,
        dates: Vec<Date>,
        rates: Vec<Rate>,
        frequency: Frequency,
        day_counter: DayCounter,
        seasonality: Option<Arc<dyn Seasonality>>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        ql_require!(
            dates.len() > 1 && dates.len() >= interpolator.required_points(),
            "too few dates: {}",
            dates.len()
        );
        ql_require!(
            rates.len() == dates.len(),
            "indices/dates count mismatch: {} vs {}",
            rates.len(),
            dates.len()
        );
        for &r in rates.iter().skip(1) {
            ql_require!(r > -1.0, "year-on-year inflation data < -100 %");
        }

        let base_date = dates[0];
        let base_rate = Some(rates[0]);
        let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
        let curve = InterpolatedCurveData::build(dates, times, rates, interpolator)?;
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let inflation = InflationHeader {
            frequency,
            base_rate,
            base_date,
            seasonality,
        };
        let instance = Self {
            header,
            inflation,
            curve,
        };
        validate_seasonality(instance.inflation.seasonality.as_ref(), &instance)?;
        Ok(instance)
    }

    /// Overrides the maximum curve date.
    pub fn set_max_date(&mut self, max_date: Date) {
        self.curve.max_date_override = Some(max_date);
    }

    /// Attaches or replaces the seasonality adjustment.
    pub fn set_seasonality(&mut self, seasonality: Option<Arc<dyn Seasonality>>) -> Result<()> {
        validate_seasonality(seasonality.as_ref(), self)?;
        self.inflation.seasonality = seasonality;
        Ok(())
    }

    /// Returns the maximum curve date.
    #[inline]
    pub fn max_date(&self) -> Date {
        self.curve.max_date()
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.curve.dates
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.curve.times
    }

    /// Returns the raw YoY inflation rates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the YoY inflation rates at the pillar dates.
    #[inline]
    pub fn rates(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, rate)` node pairs.
    pub fn nodes(&self) -> Vec<(Date, Rate)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedYoYInflationCurve);
impl_inflation_term_structure_boilerplate!(InterpolatedYoYInflationCurve);

impl YoYInflationTermStructure for InterpolatedYoYInflationCurve {
    fn snapshot(&self) -> Option<std::sync::Arc<dyn YoYInflationTermStructure>> {
        Some(std::sync::Arc::new(self.clone()))
    }

    fn yoy_rate_impl(&self, t: Time) -> Result<Rate> {
        self.curve.interpolation.value_with_extrapolation(t, true)
    }
}

/// Flat (constant-rate) year-on-year inflation term structure.
#[derive(Debug, Clone)]
pub struct FlatYoYInflationCurve {
    header: TermStructureHeader,
    inflation: InflationHeader,
    rate: Rate,
}

impl FlatYoYInflationCurve {
    /// Creates a `FlatYoYInflationCurve` with constant YoY inflation rate `rate`.
    pub fn new(
        reference_date: Date,
        base_date: Date,
        rate: Rate,
        frequency: Frequency,
        day_counter: DayCounter,
        seasonality: Option<Arc<dyn Seasonality>>,
    ) -> Result<Self> {
        ql_require!(rate > -1.0, "year-on-year inflation rate < -100 %");
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let inflation = InflationHeader {
            frequency,
            base_rate: Some(rate),
            base_date,
            seasonality,
        };
        let instance = Self {
            header,
            inflation,
            rate,
        };
        validate_seasonality(instance.inflation.seasonality.as_ref(), &instance)?;
        Ok(instance)
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(FlatYoYInflationCurve);
impl_inflation_term_structure_boilerplate!(FlatYoYInflationCurve);

impl YoYInflationTermStructure for FlatYoYInflationCurve {
    fn snapshot(&self) -> Option<std::sync::Arc<dyn YoYInflationTermStructure>> {
        Some(std::sync::Arc::new(self.clone()))
    }

    fn yoy_rate_impl(&self, _t: Time) -> Result<Rate> {
        Ok(self.rate)
    }
}
