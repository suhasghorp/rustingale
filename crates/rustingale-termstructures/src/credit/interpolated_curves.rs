//! Interpolated credit default-probability curves matching
//! `ql/termstructures/credit/interpolatedhazardratecurve.hpp`,
//! `ql/termstructures/credit/interpolateddefaultdensitycurve.hpp`, and
//! `ql/termstructures/credit/interpolatedsurvivalprobabilitycurve.hpp`.

use crate::credit::default_term_structure::{
    DefaultDensityStructure, DefaultJumpData, DefaultProbabilityTermStructure, HazardRateStructure,
    SurvivalProbabilityStructure, hazard_rate_default_density_impl,
};
use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use rustingale_core::{Probability, Quote, Rate, Real, Result, Time, close, ql_require};
use rustingale_math::interpolations::{BackwardFlat, Interpolator, LogLinear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

/// Shared builder for interpolated credit curves validating grid sizes, times,
/// interpolation construction, and jump data.
fn build_interpolated_credit_curve(
    dates: Vec<Date>,
    values: Vec<Real>,
    day_counter: DayCounter,
    calendar: Calendar,
    jumps: Vec<Arc<dyn Quote>>,
    jump_dates: Vec<Date>,
    interpolator: &impl Interpolator,
) -> Result<(TermStructureHeader, InterpolatedCurveData, DefaultJumpData)> {
    ql_require!(
        dates.len() >= interpolator.required_points(),
        "not enough input dates given (at least {} required, {} provided)",
        interpolator.required_points(),
        dates.len()
    );
    ql_require!(values.len() == dates.len(), "dates/data count mismatch");

    let reference_date = dates[0];
    let times = InterpolatedCurveData::setup_times(&dates, reference_date, &day_counter)?;
    let curve = InterpolatedCurveData::build(dates, times, values, interpolator)?;
    let jumps = DefaultJumpData::new(jumps, jump_dates, reference_date, &day_counter)?;
    let header = TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
    Ok((header, curve, jumps))
}

/// [`DefaultProbabilityTermStructure`] based on interpolation of instantaneous hazard rates
/// (`QuantLib::InterpolatedHazardRateCurve`).
///
/// Extrapolation beyond the last pillar uses flat hazard-rate extrapolation matching QuantLib C++.
#[derive(Debug, Clone)]
pub struct InterpolatedHazardRateCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: DefaultJumpData,
}

/// Hazard-rate curve using default [`BackwardFlat`] interpolation (`QuantLib::HazardRateCurve`).
pub type HazardRateCurve = InterpolatedHazardRateCurve;

impl InterpolatedHazardRateCurve {
    /// Creates an `InterpolatedHazardRateCurve` using [`BackwardFlat`] interpolation.
    pub fn new(dates: Vec<Date>, hazard_rates: Vec<Rate>, day_counter: DayCounter) -> Result<Self> {
        Self::with_interpolator(
            dates,
            hazard_rates,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &BackwardFlat,
        )
    }

    /// Creates an `InterpolatedHazardRateCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        hazard_rates: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            hazard_rates,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedHazardRateCurve` with jump-date adjustments and custom `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        hazard_rates: Vec<Rate>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        for (i, &h) in hazard_rates.iter().enumerate() {
            ql_require!(h >= 0.0, "negative hazard rate ({h}) at index {i}");
        }
        let (header, curve, jumps) = build_interpolated_credit_curve(
            dates,
            hazard_rates,
            day_counter,
            calendar,
            jumps,
            jump_dates,
            interpolator,
        )?;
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

    /// Returns the raw nodal data (hazard rates).
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the hazard rates at the pillar dates.
    #[inline]
    pub fn hazard_rates(&self) -> &[Rate] {
        &self.curve.data
    }

    /// Returns `(date, hazard_rate)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedHazardRateCurve);

impl HazardRateStructure for InterpolatedHazardRateCurve {}

impl DefaultProbabilityTermStructure for InterpolatedHazardRateCurve {
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
        self.curve
            .dates_if_interpolated_with::<rustingale_math::interpolations::BackwardFlat>()
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        if t == 0.0 {
            return Ok(1.0);
        }
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        let integral = if t <= t_max {
            self.curve
                .interpolation
                .primitive_with_extrapolation(t, true)?
        } else {
            self.curve
                .interpolation
                .primitive_with_extrapolation(t_max, true)?
                + self.curve.data[last] * (t - t_max)
        };
        Ok((-integral).exp())
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        hazard_rate_default_density_impl(self, t)
    }

    fn hazard_rate_impl(&self, t: Time) -> Result<Rate> {
        let last = self.curve.times.len() - 1;
        if t <= self.curve.times[last] {
            self.curve.interpolation.value_with_extrapolation(t, true)
        } else {
            Ok(self.curve.data[last])
        }
    }

    fn jump_dates(&self) -> &[Date] {
        self.jumps.jump_dates()
    }

    fn jump_times(&self) -> &[Time] {
        self.jumps.jump_times()
    }

    fn jump_effect(&self, t: Time) -> Result<Probability> {
        self.jumps.jump_effect(t)
    }
}

/// [`DefaultProbabilityTermStructure`] based on interpolation of default densities
/// (`QuantLib::InterpolatedDefaultDensityCurve`).
///
/// Extrapolation beyond the last pillar uses flat default-density extrapolation matching QuantLib C++.
#[derive(Debug, Clone)]
pub struct InterpolatedDefaultDensityCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: DefaultJumpData,
}

/// Default-density curve using default [`BackwardFlat`] interpolation
/// (`QuantLib::DefaultDensityCurve`).
pub type DefaultDensityCurve = InterpolatedDefaultDensityCurve;

impl InterpolatedDefaultDensityCurve {
    /// Creates an `InterpolatedDefaultDensityCurve` using [`BackwardFlat`] interpolation.
    pub fn new(dates: Vec<Date>, densities: Vec<Real>, day_counter: DayCounter) -> Result<Self> {
        Self::with_interpolator(
            dates,
            densities,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &BackwardFlat,
        )
    }

    /// Creates an `InterpolatedDefaultDensityCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        densities: Vec<Real>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            densities,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedDefaultDensityCurve` with jump-date adjustments and custom `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        densities: Vec<Real>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        for (i, &d) in densities.iter().enumerate() {
            ql_require!(d >= 0.0, "negative default density ({d}) at index {i}");
        }
        let (header, curve, jumps) = build_interpolated_credit_curve(
            dates,
            densities,
            day_counter,
            calendar,
            jumps,
            jump_dates,
            interpolator,
        )?;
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

    /// Returns the raw nodal data (default densities).
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the default densities at the pillar dates.
    #[inline]
    pub fn default_densities(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns `(date, default_density)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedDefaultDensityCurve);

impl DefaultDensityStructure for InterpolatedDefaultDensityCurve {}

impl DefaultProbabilityTermStructure for InterpolatedDefaultDensityCurve {
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        if t == 0.0 {
            return Ok(1.0);
        }
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        let integral = if t <= t_max {
            self.curve
                .interpolation
                .primitive_with_extrapolation(t, true)?
        } else {
            self.curve
                .interpolation
                .primitive_with_extrapolation(t_max, true)?
                + self.curve.data[last] * (t - t_max)
        };
        Ok((1.0 - integral).max(0.0))
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        let last = self.curve.times.len() - 1;
        if t <= self.curve.times[last] {
            self.curve.interpolation.value_with_extrapolation(t, true)
        } else {
            Ok(self.curve.data[last])
        }
    }

    fn jump_dates(&self) -> &[Date] {
        self.jumps.jump_dates()
    }

    fn jump_times(&self) -> &[Time] {
        self.jumps.jump_times()
    }

    fn jump_effect(&self, t: Time) -> Result<Probability> {
        self.jumps.jump_effect(t)
    }
}

/// [`DefaultProbabilityTermStructure`] based on interpolation of survival probabilities
/// (`QuantLib::InterpolatedSurvivalProbabilityCurve`).
///
/// Extrapolation beyond the last pillar uses flat hazard-rate extrapolation matching QuantLib C++.
#[derive(Debug, Clone)]
pub struct InterpolatedSurvivalProbabilityCurve {
    header: TermStructureHeader,
    curve: InterpolatedCurveData,
    jumps: DefaultJumpData,
}

/// Survival-probability curve using default [`LogLinear`] interpolation
/// (`QuantLib::SurvivalProbabilityCurve`).
pub type SurvivalProbabilityCurve = InterpolatedSurvivalProbabilityCurve;

impl InterpolatedSurvivalProbabilityCurve {
    /// Creates an `InterpolatedSurvivalProbabilityCurve` using [`LogLinear`] interpolation.
    pub fn new(
        dates: Vec<Date>,
        probabilities: Vec<Probability>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::with_interpolator(
            dates,
            probabilities,
            day_counter,
            Calendar::new(NullCalendar::new()),
            &LogLinear,
        )
    }

    /// Creates an `InterpolatedSurvivalProbabilityCurve` with a custom `calendar` and `interpolator`.
    pub fn with_interpolator(
        dates: Vec<Date>,
        probabilities: Vec<Probability>,
        day_counter: DayCounter,
        calendar: Calendar,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        Self::with_jumps(
            dates,
            probabilities,
            day_counter,
            calendar,
            Vec::new(),
            Vec::new(),
            interpolator,
        )
    }

    /// Creates an `InterpolatedSurvivalProbabilityCurve` with jump-date adjustments and custom `interpolator`.
    pub fn with_jumps(
        dates: Vec<Date>,
        probabilities: Vec<Probability>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        ql_require!(
            !probabilities.is_empty(),
            "at least one survival probability required"
        );
        ql_require!(
            close(probabilities[0], 1.0),
            "the first probability must be == 1.0 to flag the corresponding date as reference date (got {})",
            probabilities[0]
        );
        for i in 1..probabilities.len() {
            ql_require!(
                probabilities[i] > 0.0,
                "negative or zero probability ({}) at index {i}",
                probabilities[i]
            );
            ql_require!(
                probabilities[i] <= probabilities[i - 1],
                "negative hazard rate implied by survival probability {} after {} at index {i}",
                probabilities[i],
                probabilities[i - 1]
            );
        }
        let (header, curve, jumps) = build_interpolated_credit_curve(
            dates,
            probabilities,
            day_counter,
            calendar,
            jumps,
            jump_dates,
            interpolator,
        )?;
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

    /// Returns the raw nodal data (survival probabilities).
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns the survival probabilities at the pillar dates.
    #[inline]
    pub fn survival_probabilities(&self) -> &[Probability] {
        &self.curve.data
    }

    /// Returns `(date, survival_probability)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }
}

impl_term_structure_boilerplate!(InterpolatedSurvivalProbabilityCurve);

impl SurvivalProbabilityStructure for InterpolatedSurvivalProbabilityCurve {}

impl DefaultProbabilityTermStructure for InterpolatedSurvivalProbabilityCurve {
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
        self.curve
            .dates_if_interpolated_with::<rustingale_math::interpolations::LogLinear>()
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        if t <= t_max {
            return self.curve.interpolation.value_with_extrapolation(t, true);
        }
        let s_max = self.curve.data[last];
        let deriv = self
            .curve
            .interpolation
            .derivative_with_extrapolation(t_max, true)?;
        let hazard_max = -deriv / s_max;
        Ok(s_max * (-hazard_max * (t - t_max)).exp())
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        let last = self.curve.times.len() - 1;
        let t_max = self.curve.times[last];
        if t <= t_max {
            return Ok(-self
                .curve
                .interpolation
                .derivative_with_extrapolation(t, true)?);
        }
        let s_max = self.curve.data[last];
        let deriv = self
            .curve
            .interpolation
            .derivative_with_extrapolation(t_max, true)?;
        let hazard_max = -deriv / s_max;
        Ok(s_max * hazard_max * (-hazard_max * (t - t_max)).exp())
    }

    fn jump_dates(&self) -> &[Date] {
        self.jumps.jump_dates()
    }

    fn jump_times(&self) -> &[Time] {
        self.jumps.jump_times()
    }

    fn jump_effect(&self, t: Time) -> Result<Probability> {
        self.jumps.jump_effect(t)
    }
}
