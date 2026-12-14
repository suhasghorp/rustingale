//! Interpolated zero-rate yield curve matching `ql/termstructures/yield/zerocurve.hpp`.

use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::{
    JumpData, YieldTermStructure, ZeroYieldStructure, zero_yield_discount_impl,
};
use rustingale_core::{Compounding, DiscountFactor, Quote, Rate, Real, Result, Time, ql_require};
use rustingale_math::interpolations::{Interpolator, Linear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate};
use std::sync::Arc;

/// [`YieldTermStructure`] based on interpolation of zero rates
/// (`QuantLib::InterpolatedZeroCurve`).
///
/// Input yields expressed in any [`Compounding`] / [`Frequency`] are converted internally
/// to continuously compounded zero rates at each pillar before interpolation, matching
/// QuantLib C++.
#[derive(Debug, Clone)]
pub struct InterpolatedZeroCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: JumpData,
}

/// Zero-rate yield curve using default [`Linear`] interpolation (`QuantLib::ZeroCurve`).
pub type ZeroCurve = InterpolatedZeroCurve;

impl InterpolatedZeroCurve {
    /// Creates an `InterpolatedZeroCurve` with [`Linear`] interpolation and continuous compounding.
    pub fn new(dates: Vec<Date>, yields: Vec<Rate>, day_counter: DayCounter) -> Result<Self> {
        Self::with_interpolator(
            dates,
            yields,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &Linear,
            Compounding::Continuous,
            Frequency::Annual,
        )
    }

    /// Creates an `InterpolatedZeroCurve` with a custom `calendar`, `interpolator`, `compounding`,
    /// and `frequency`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        yields: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            yields,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
            compounding,
            frequency,
        )
    }

    /// Creates an `InterpolatedZeroCurve` with jumps, custom `interpolator`, `compounding`,
    /// and `frequency`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_jumps(
        dates: Vec<Date>,
        mut yields: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: &impl Interpolator,
        compounding: Compounding,
        frequency: Frequency,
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

        if compounding != Compounding::Continuous {
            // Adjust zero rates to continuous compounding (using dt = 1/365 at t = 0).
            let dt = 1.0 / 365.0;
            let r0 = InterestRate::new(yields[0], day_counter.clone(), compounding, frequency)?;
            yields[0] = r0
                .equivalent_rate(Compounding::Continuous, Frequency::NoFrequency, dt)?
                .rate();
            for (y, &t) in yields.iter_mut().zip(times.iter()).skip(1) {
                let ri = InterestRate::new(*y, day_counter.clone(), compounding, frequency)?;
                *y = ri
                    .equivalent_rate(Compounding::Continuous, Frequency::NoFrequency, t)?
                    .rate();
            }
        }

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

    /// Returns the raw continuously-compounded zero rates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the continuously-compounded zero rates at the pillar dates.
    #[inline]
    pub fn zero_rates(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, zero_rate)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedZeroCurve);

impl ZeroYieldStructure for InterpolatedZeroCurve {
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        if t <= t_max {
            return self.curve.interpolation.value_with_extrapolation(t, true);
        }
        let z_max = self.curve.data[last];
        let deriv = self
            .curve
            .interpolation
            .derivative_with_extrapolation(t_max, true)?;
        let inst_fwd_max = z_max + t_max * deriv;
        Ok((z_max * t_max + inst_fwd_max * (t - t_max)) / t)
    }
}

impl YieldTermStructure for InterpolatedZeroCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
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
