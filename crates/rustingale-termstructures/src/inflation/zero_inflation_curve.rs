//! Zero-coupon inflation curves matching
//! `ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp`.

use crate::inflation::inflation_term_structure::{
    InflationHeader, ZeroInflationTermStructure, impl_inflation_term_structure_boilerplate,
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

/// Zero-coupon inflation term structure based on interpolation of zero inflation rates
/// (`QuantLib::InterpolatedZeroInflationCurve`).
#[derive(Debug, Clone)]
pub struct InterpolatedZeroInflationCurve {
    header: TermStructureHeader,
    inflation: InflationHeader,
    curve: InterpolatedCurveData,
}

/// Zero-coupon inflation curve using default [`Linear`] interpolation
/// (`QuantLib::ZeroInflationCurve`).
pub type ZeroInflationCurve = InterpolatedZeroInflationCurve;

impl InterpolatedZeroInflationCurve {
    /// Creates an `InterpolatedZeroInflationCurve` using [`Linear`] interpolation.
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

    /// Creates an `InterpolatedZeroInflationCurve` with a custom `interpolator`.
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
            ql_require!(r > -1.0, "zero inflation data < -100 %");
        }

        let base_date = dates[0];
        let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
        let curve = InterpolatedCurveData::build(dates, times, rates, interpolator)?;
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let inflation = InflationHeader {
            frequency,
            base_rate: None,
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

    /// Returns the raw zero inflation rates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the zero inflation rates at the pillar dates.
    #[inline]
    pub fn rates(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, rate)` node pairs.
    pub fn nodes(&self) -> Vec<(Date, Rate)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedZeroInflationCurve);
impl_inflation_term_structure_boilerplate!(InterpolatedZeroInflationCurve);

impl ZeroInflationTermStructure for InterpolatedZeroInflationCurve {
    fn snapshot(&self) -> Option<std::sync::Arc<dyn ZeroInflationTermStructure>> {
        Some(std::sync::Arc::new(self.clone()))
    }

    fn zero_rate_impl(&self, t: Time) -> Result<Rate> {
        self.curve.interpolation.value_with_extrapolation(t, true)
    }
}

/// Flat (constant-rate) zero-coupon inflation term structure.
#[derive(Debug, Clone)]
pub struct FlatZeroInflationCurve {
    header: TermStructureHeader,
    inflation: InflationHeader,
    rate: Rate,
}

impl FlatZeroInflationCurve {
    /// Creates a `FlatZeroInflationCurve` with constant zero inflation rate `rate`.
    pub fn new(
        reference_date: Date,
        base_date: Date,
        rate: Rate,
        frequency: Frequency,
        day_counter: DayCounter,
        seasonality: Option<Arc<dyn Seasonality>>,
    ) -> Result<Self> {
        ql_require!(rate > -1.0, "zero inflation rate < -100 %");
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

impl_term_structure_boilerplate!(FlatZeroInflationCurve);
impl_inflation_term_structure_boilerplate!(FlatZeroInflationCurve);

impl ZeroInflationTermStructure for FlatZeroInflationCurve {
    fn snapshot(&self) -> Option<std::sync::Arc<dyn ZeroInflationTermStructure>> {
        Some(std::sync::Arc::new(self.clone()))
    }

    fn zero_rate_impl(&self, _t: Time) -> Result<Rate> {
        Ok(self.rate)
    }
}
