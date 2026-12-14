//! Interpolated discount factor yield curve matching
//! `ql/termstructures/yield/discountcurve.hpp`.

use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::{JumpData, YieldTermStructure};
use rustingale_core::{DiscountFactor, Quote, Real, Result, Time, close, ql_require};
use rustingale_math::interpolations::{Interpolator, LogLinear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

/// [`YieldTermStructure`] based on interpolation of discount factors
/// (`QuantLib::InterpolatedDiscountCurve`).
///
/// Extrapolation beyond the last pillar uses flat instantaneous forward rate
/// extrapolation matching QuantLib C++.
#[derive(Debug, Clone)]
pub struct InterpolatedDiscountCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: JumpData,
}

/// Discount curve using default [`LogLinear`] interpolation (`QuantLib::DiscountCurve`).
pub type DiscountCurve = InterpolatedDiscountCurve;

impl InterpolatedDiscountCurve {
    /// Creates an `InterpolatedDiscountCurve` using [`LogLinear`] interpolation.
    pub fn new(
        dates: Vec<Date>,
        dfs: Vec<DiscountFactor>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::with_interpolator(
            dates,
            dfs,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &LogLinear,
        )
    }

    /// Creates an `InterpolatedDiscountCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        dfs: Vec<DiscountFactor>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            dfs,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedDiscountCurve` with custom `jumps`, `jump_dates`, and `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        dfs: Vec<DiscountFactor>,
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
        ql_require!(dfs.len() == dates.len(), "dates/data count mismatch");
        ql_require!(
            close(dfs[0], 1.0),
            "the first discount must be == 1.0 to flag the corresponding date as reference date (got {})",
            dfs[0]
        );
        for (i, &df) in dfs.iter().enumerate().skip(1) {
            ql_require!(df > 0.0, "negative or zero discount ({df}) at index {i}");
        }

        let reference_date = dates[0];
        let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
        let curve = InterpolatedCurveData::build(dates, times, dfs, interpolator)?;
        let jumps = JumpData::new(jumps, jump_dates, reference_date, &day_counter)?;
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);

        Ok(Self {
            header,
            curve,
            jumps,
        })
    }

    /// Overrides the maximum curve date (defaults to the last pillar date).
    pub fn set_max_date(&mut self, max_date: Date) {
        self.curve.max_date_override = Some(max_date);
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

    /// Returns the raw data vector (discount factors).
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the discount factors at the pillar dates.
    #[inline]
    pub fn discounts(&self) -> &[DiscountFactor] {
        &self.curve.data
    }

    /// Returns `(date, discount_factor)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedDiscountCurve);

impl YieldTermStructure for InterpolatedDiscountCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        self.curve
            .dates_if_interpolated_with::<rustingale_math::interpolations::LogLinear>()
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        if t <= t_max {
            return self.curve.interpolation.value_with_extrapolation(t, true);
        }
        let d_max = self.curve.data[last];
        let deriv = self
            .curve
            .interpolation
            .derivative_with_extrapolation(t_max, true)?;
        let inst_fwd_max = -deriv / d_max;
        Ok(d_max * (-inst_fwd_max * (t - t_max)).exp())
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
