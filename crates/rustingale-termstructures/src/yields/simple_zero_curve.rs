//! Interpolated simply-compounded zero-rate yield curve matching
//! `ql/termstructures/yield/interpolatedsimplezerocurve.hpp`.

use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::{JumpData, YieldTermStructure};
use rustingale_core::{DiscountFactor, Quote, Rate, Real, Result, Time, ql_require};
use rustingale_math::interpolations::{Interpolator, Linear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

/// [`YieldTermStructure`] based on interpolation of simply-compounded zero rates
/// (`QuantLib::InterpolatedSimpleZeroCurve`).
#[derive(Debug, Clone)]
pub struct InterpolatedSimpleZeroCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: JumpData,
}

/// Simple zero-rate yield curve using default [`Linear`] interpolation.
pub type SimpleZeroCurve = InterpolatedSimpleZeroCurve;

impl InterpolatedSimpleZeroCurve {
    /// Creates an `InterpolatedSimpleZeroCurve` with [`Linear`] interpolation.
    pub fn new(dates: Vec<Date>, yields: Vec<Rate>, day_counter: DayCounter) -> Result<Self> {
        Self::with_interpolator(
            dates,
            yields,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &Linear,
        )
    }

    /// Creates an `InterpolatedSimpleZeroCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        yields: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            yields,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedSimpleZeroCurve` with jumps and a custom `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        yields: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        ql_require!(
            dates.len() >= interpolator.required_points(),
            "not enough input dates given (at least {} required, {} provided)",
            interpolator.required_points(),
            dates.len()
        );
        ql_require!(yields.len() == dates.len(), "dates/data count mismatch");

        let reference_date = dates[0];
        let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
        let curve = InterpolatedCurveData::build(dates, times, yields, interpolator)?;
        let jumps = JumpData::new(jumps, jump_dates, reference_date, &day_counter)?;
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);

        Ok(Self {
            header,
            curve,
            jumps,
        })
    }

    /// Returns the maximum curve date.
    #[inline]
    pub fn max_date(&self) -> Date {
        self.curve.max_date()
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.curve.times
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.curve.dates
    }

    /// Returns the raw zero-rate vector.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the simply-compounded zero rates at the pillar dates.
    #[inline]
    pub fn zero_rates(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, zero_rate)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedSimpleZeroCurve);

impl YieldTermStructure for InterpolatedSimpleZeroCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        let r = if t <= t_max {
            self.curve.interpolation.value_with_extrapolation(t, true)?
        } else {
            let z_max = self.curve.data[last];
            let deriv = self
                .curve
                .interpolation
                .derivative_with_extrapolation(t_max, true)?;
            let inst_fwd_max = z_max + t_max * deriv;
            (z_max * t_max + inst_fwd_max * (t - t_max)) / t
        };
        Ok(1.0 / (1.0 + r * t))
    }

    fn jump_dates(&self) -> &[Date] {
        self.jumps.jump_dates()
    }

    fn jump_times(&self) -> &[Time] {
        self.jumps.jump_times()
    }

    fn jump_effect(&self, t: Time) -> Result<DiscountFactor> {
        self.jumps.jump_effect(t)
    }
}
