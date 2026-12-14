//! Forward-rate adapter trait and interpolated forward-rate curve matching
//! `ql/termstructures/yield/forwardstructure.{hpp,cpp}` and
//! `ql/termstructures/yield/forwardcurve.hpp`.

use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::{
    JumpData, YieldTermStructure, ZeroYieldStructure, zero_yield_discount_impl,
};
use rustingale_core::{DiscountFactor, Quote, Rate, Real, Result, Time, ql_require};
use rustingale_math::interpolations::{BackwardFlat, Interpolator};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

/// Forward-rate adapter trait (`QuantLib::ForwardRateStructure`).
///
/// Curves implementing [`Self::forward_impl`] (instantaneous continuous forward rate)
/// obtain continuously compounded zero yields by numerical trapezoidal integration.
/// Prefer implementing [`ZeroYieldStructure`] directly when an analytic integral is known.
pub trait ForwardRateStructure: YieldTermStructure {
    /// Calculates the instantaneous continuously compounded forward rate at time `t`.
    fn forward_impl(&self, t: Time) -> Result<Rate>;
}

/// Shared zero-yield numerical integration helper for [`ForwardRateStructure`] implementors,
/// matching `QuantLib::ForwardRateStructure::zeroYieldImpl`.
pub fn forward_rate_zero_yield_impl<T: ForwardRateStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<Rate> {
    if t == 0.0 {
        return curve.forward_impl(0.0);
    }
    let mut sum = 0.5 * curve.forward_impl(0.0)?;
    let n = 1000usize;
    let dt = t / (n as Real);
    for k in 1..n {
        sum += curve.forward_impl((k as Real) * dt)?;
    }
    sum += 0.5 * curve.forward_impl(t)?;
    Ok(sum * dt / t)
}

/// [`YieldTermStructure`] based on interpolation of instantaneous forward rates
/// (`QuantLib::InterpolatedForwardCurve`).
#[derive(Debug, Clone)]
pub struct InterpolatedForwardCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: JumpData,
}

/// Forward-rate yield curve using default [`BackwardFlat`] interpolation
/// (`QuantLib::ForwardCurve`).
pub type ForwardCurve = InterpolatedForwardCurve;

impl InterpolatedForwardCurve {
    /// Creates an `InterpolatedForwardCurve` using [`BackwardFlat`] interpolation.
    pub fn new(dates: Vec<Date>, forwards: Vec<Rate>, day_counter: DayCounter) -> Result<Self> {
        Self::with_interpolator(
            dates,
            forwards,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &BackwardFlat,
        )
    }

    /// Creates an `InterpolatedForwardCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        forwards: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            forwards,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedForwardCurve` with jumps and a custom `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        forwards: Vec<Rate>,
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
        ql_require!(forwards.len() == dates.len(), "dates/data count mismatch");

        let reference_date = dates[0];
        let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
        let curve = InterpolatedCurveData::build(dates, times, forwards, interpolator)?;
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

    /// Returns the raw forward-rate data vector.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the instantaneous forward rates at the pillar dates.
    #[inline]
    pub fn forwards(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, forward_rate)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedForwardCurve);

impl ZeroYieldStructure for InterpolatedForwardCurve {
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        if t == 0.0 {
            return self.curve.interpolation.value_with_extrapolation(t, true);
        }
        let last = self.curve.times.len() - 1;
        let max_time = self.curve.times[last];
        let integral = if t <= max_time {
            self.curve
                .interpolation
                .primitive_with_extrapolation(t, true)?
        } else {
            self.curve
                .interpolation
                .primitive_with_extrapolation(max_time, true)?
                + self.curve.data[last] * (t - max_time)
        };
        Ok(integral / t)
    }
}

impl YieldTermStructure for InterpolatedForwardCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        use rustingale_math::interpolations::{BackwardFlat, ForwardFlat};
        (self.curve.interpolates_with::<BackwardFlat>()
            || self.curve.interpolates_with::<ForwardFlat>())
        .then(|| self.curve.dates.clone())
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
