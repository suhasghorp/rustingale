//! Bootstrapped zero and year-on-year inflation curves matching
//! `ql/termstructures/inflation/inflationtraits.hpp`,
//! `ql/termstructures/inflation/piecewisezeroinflationcurve.hpp`, and
//! `ql/termstructures/inflation/piecewiseyoyinflationcurve.hpp`.

use crate::bootstrap::{
    BootstrapHelper, BootstrapTraits, BootstrappableCurve, GlobalBootstrap, IterativeBootstrap,
};
use crate::inflation::inflation_term_structure::{
    InflationHeader, InflationTermStructure, YoYInflationTermStructure, ZeroInflationTermStructure,
    validate_seasonality,
};
use crate::inflation::seasonality::Seasonality;
use crate::termstructure::{TermStructure, TermStructureHeader};
use rustingale_core::{QlError, Rate, Real, Result, Size, Time, ql_require};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{Interpolation, Interpolator, Linear};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency};
use std::sync::Arc;

const AVG_INFLATION: Real = 0.02;
const MAX_INFLATION: Real = 0.5;

/// Bootstrap traits for [`PiecewiseZeroInflationCurve`] (`QuantLib::ZeroInflationTraits`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroInflationTraits;

/// Bootstrap traits for [`PiecewiseYoYInflationCurve`] (`QuantLib::YoYInflationTraits`).
#[derive(Debug, Clone, Copy, Default)]
pub struct YoYInflationTraits;

fn inflation_min_value_after(data: &[Real], valid_data: bool) -> Real {
    if valid_data {
        let r = data.iter().copied().fold(Real::INFINITY, Real::min);
        if r < 0.0 { r * 2.0 } else { r / 2.0 }
    } else {
        -MAX_INFLATION
    }
}

fn inflation_max_value_after(data: &[Real], valid_data: bool) -> Real {
    if valid_data {
        let r = data.iter().copied().fold(Real::NEG_INFINITY, Real::max);
        if r < 0.0 { r / 2.0 } else { r * 2.0 }
    } else {
        MAX_INFLATION
    }
}

fn inflation_global_guess(times: &[Time], data: &[Real], valid_data: bool) -> (Array, bool) {
    if valid_data {
        (Array::from_slice(&data[1..]), true)
    } else {
        (
            Array::from_elem(times.len().saturating_sub(1), AVG_INFLATION),
            true,
        )
    }
}

impl<C> BootstrapTraits<C> for ZeroInflationTraits
where
    C: BootstrappableCurve + ZeroInflationTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.base_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_INFLATION
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        if valid_data {
            Ok(BootstrappableCurve::data(curve)[i])
        } else {
            Ok(AVG_INFLATION)
        }
    }

    fn min_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        inflation_min_value_after(BootstrappableCurve::data(curve), valid_data)
    }

    fn max_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        inflation_max_value_after(BootstrappableCurve::data(curve), valid_data)
    }

    fn update_guess(&self, data: &mut [Real], level: Real, i: usize) {
        data[i] = level;
        if i == 1 {
            data[0] = level;
        }
    }

    fn max_iterations(&self) -> Size {
        40
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        Ok(inflation_global_guess(
            BootstrappableCurve::times(curve),
            BootstrappableCurve::data(curve),
            valid_data,
        ))
    }
}

impl<C> BootstrapTraits<C> for YoYInflationTraits
where
    C: BootstrappableCurve + YoYInflationTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.base_date()
    }

    fn initial_value(&self, curve: &C) -> Real {
        curve.base_rate().unwrap_or(AVG_INFLATION)
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        if valid_data {
            Ok(BootstrappableCurve::data(curve)[i])
        } else {
            Ok(AVG_INFLATION)
        }
    }

    fn min_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        inflation_min_value_after(BootstrappableCurve::data(curve), valid_data)
    }

    fn max_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        inflation_max_value_after(BootstrappableCurve::data(curve), valid_data)
    }

    fn update_guess(&self, data: &mut [Real], level: Real, i: usize) {
        data[i] = level;
    }

    fn max_iterations(&self) -> Size {
        40
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        Ok(inflation_global_guess(
            BootstrappableCurve::times(curve),
            BootstrappableCurve::data(curve),
            valid_data,
        ))
    }
}

/// Piecewise bootstrapped zero-coupon inflation term structure
/// (`QuantLib::PiecewiseZeroInflationCurve`).
#[derive(Clone)]
pub struct PiecewiseZeroInflationCurve<I: Interpolator + Clone + 'static = Linear> {
    header: TermStructureHeader,
    inflation: InflationHeader,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    max_date: Date,
    interpolation: Option<Interpolation>,
    accuracy: Real,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseZeroInflationCurve<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseZeroInflationCurve")
            .field("reference_date", &self.header.reference_date())
            .field("base_date", &self.inflation.base_date)
            .field("frequency", &self.inflation.frequency)
            .field("interpolator", &self.interpolator)
            .field("max_date", &self.max_date)
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> PiecewiseZeroInflationCurve<I> {
    /// Bootstraps a `PiecewiseZeroInflationCurve` using the default [`IterativeBootstrap`] solver.
    pub fn new(
        reference_date: Date,
        base_date: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>>,
        seasonality: Option<Arc<dyn Seasonality>>,
        interpolator: I,
    ) -> Result<Self> {
        Self::with_bootstrap(
            reference_date,
            base_date,
            frequency,
            day_counter,
            helpers,
            seasonality,
            1.0e-14,
            interpolator,
            IterativeBootstrap::default(),
        )
    }

    /// Bootstraps a `PiecewiseZeroInflationCurve` with explicit `accuracy` and [`IterativeBootstrap`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_bootstrap(
        reference_date: Date,
        base_date: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>>,
        seasonality: Option<Arc<dyn Seasonality>>,
        accuracy: Real,
        interpolator: I,
        bootstrap: IterativeBootstrap,
    ) -> Result<Self> {
        let mut curve = Self::unbootstrapped(
            reference_date,
            base_date,
            frequency,
            day_counter,
            seasonality,
            accuracy,
            interpolator,
        )?;
        bootstrap.bootstrap(&mut curve, &ZeroInflationTraits, &mut helpers)?;
        Ok(curve)
    }

    /// Bootstraps a `PiecewiseZeroInflationCurve` with [`GlobalBootstrap`],
    /// which fits all nodes at once (C++'s
    /// `PiecewiseZeroInflationCurve<I, GlobalBootstrap>`).
    ///
    /// # Errors
    /// Returns an error if the seasonality is inconsistent with the curve or
    /// the bootstrap fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_global_bootstrap(
        reference_date: Date,
        base_date: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>>,
        seasonality: Option<Arc<dyn Seasonality>>,
        accuracy: Real,
        interpolator: I,
        bootstrap: &GlobalBootstrap<dyn ZeroInflationTermStructure>,
    ) -> Result<Self> {
        let mut curve = Self::unbootstrapped(
            reference_date,
            base_date,
            frequency,
            day_counter,
            seasonality,
            accuracy,
            interpolator,
        )?;
        bootstrap.bootstrap(&mut curve, &ZeroInflationTraits, &mut helpers)?;
        Ok(curve)
    }

    /// The curve before bootstrapping: no nodes yet.
    fn unbootstrapped(
        reference_date: Date,
        base_date: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        seasonality: Option<Arc<dyn Seasonality>>,
        accuracy: Real,
        interpolator: I,
    ) -> Result<Self> {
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
        let curve = Self {
            header,
            inflation,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: base_date,
            interpolation: None,
            accuracy,
        };
        validate_seasonality(curve.inflation.seasonality.as_ref(), &curve)?;
        Ok(curve)
    }

    /// Re-bootstraps this curve on `helpers` using existing nodal values as an initial guess.
    pub fn rebootstrap_with_initial(
        &mut self,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>],
        bootstrap: &IterativeBootstrap,
    ) -> Result<()> {
        bootstrap.bootstrap_with_initial(self, &ZeroInflationTraits, helpers, true)
    }

    /// Attaches or replaces the seasonality adjustment, then re-bootstraps
    /// on `helpers` from the current nodes: the helpers are priced with the
    /// seasonality, as after C++'s `setSeasonality`, which notifies the
    /// curve to bootstrap again.
    ///
    /// # Errors
    /// Returns an error if the seasonality is inconsistent with the curve or
    /// the bootstrap fails.
    pub fn set_seasonality(
        &mut self,
        seasonality: Option<Arc<dyn Seasonality>>,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>],
    ) -> Result<()> {
        validate_seasonality(seasonality.as_ref(), self)?;
        self.inflation.seasonality = seasonality;
        self.rebootstrap_with_initial(helpers, &IterativeBootstrap::default())
    }

    /// Returns the maximum curve date.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the bootstrapped zero inflation rates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.data
    }

    /// Returns the bootstrapped zero inflation rates at the pillar dates.
    #[inline]
    pub fn rates(&self) -> &[Rate] {
        &self.data
    }

    /// Returns `(date, rate)` node pairs.
    pub fn nodes(&self) -> Vec<(Date, Rate)> {
        self.dates
            .iter()
            .copied()
            .zip(self.data.iter().copied())
            .collect()
    }
}

impl<I: Interpolator + Clone + 'static> rustingale_math::interpolations::Extrapolator
    for PiecewiseZeroInflationCurve<I>
{
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<I: Interpolator + Clone + 'static> TermStructure for PiecewiseZeroInflationCurve<I> {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<rustingale_core::Natural> {
        self.header.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> InflationTermStructure for PiecewiseZeroInflationCurve<I> {
    fn frequency(&self) -> Frequency {
        self.inflation.frequency
    }

    fn base_rate(&self) -> Result<Rate> {
        self.inflation
            .base_rate
            .ok_or_else(|| QlError::MissingData("base rate not available".into()))
    }

    fn base_date(&self) -> Date {
        self.inflation.base_date
    }

    fn seasonality(&self) -> Option<&Arc<dyn Seasonality>> {
        self.inflation.seasonality.as_ref()
    }

    fn as_inflation_term_structure(&self) -> &dyn InflationTermStructure {
        self
    }
}

impl<I: Interpolator + Clone + 'static> ZeroInflationTermStructure
    for PiecewiseZeroInflationCurve<I>
{
    fn snapshot(&self) -> Option<Arc<dyn ZeroInflationTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn zero_rate_impl(&self, t: Time) -> Result<Rate> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("zero inflation curve interpolation not initialized".into())
        })?;
        interp.value_with_extrapolation(t, true)
    }
}

impl<I: Interpolator + Clone + 'static> BootstrappableCurve for PiecewiseZeroInflationCurve<I> {
    type Target = dyn ZeroInflationTermStructure;

    fn as_target(&self) -> &Self::Target {
        self
    }

    fn accuracy(&self) -> Real {
        self.accuracy
    }

    fn interpolator_is_global(&self) -> bool {
        self.interpolator.is_global()
    }

    fn interpolator_required_points(&self) -> Size {
        self.interpolator.required_points()
    }

    fn dates(&self) -> &[Date] {
        &self.dates
    }

    fn times(&self) -> &[Time] {
        &self.times
    }

    fn data(&self) -> &[Real] {
        &self.data
    }

    fn set_grid(&mut self, dates: Vec<Date>, times: Vec<Time>, data: Vec<Real>) {
        self.dates = dates;
        self.times = times;
        self.data = data;
    }

    fn set_data_at(&mut self, i: usize, value: Real) {
        self.data[i] = value;
    }

    fn data_mut(&mut self) -> &mut [Real] {
        &mut self.data
    }

    fn set_max_date(&mut self, max_date: Date) {
        self.max_date = max_date;
    }

    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()> {
        let x = self.times[..len].to_vec();
        let y = self.data[..len].to_vec();
        let interp = if use_linear_fallback {
            Linear.interpolate_without_update(x, y)?
        } else {
            self.interpolator.interpolate_without_update(x, y)?
        };
        self.interpolation = Some(interp);
        Ok(())
    }

    fn update_interpolation(&mut self) -> Result<()> {
        let interp = self
            .interpolation
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("interpolation not initialized".into()))?;
        let len = interp.x_values().len();
        interp.set_y_values(self.data[..len].to_vec())?;
        interp.update()
    }
}

/// Piecewise bootstrapped year-on-year inflation term structure
/// (`QuantLib::PiecewiseYoYInflationCurve`).
#[derive(Clone)]
pub struct PiecewiseYoYInflationCurve<I: Interpolator + Clone + 'static = Linear> {
    header: TermStructureHeader,
    inflation: InflationHeader,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    max_date: Date,
    interpolation: Option<Interpolation>,
    accuracy: Real,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseYoYInflationCurve<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseYoYInflationCurve")
            .field("reference_date", &self.header.reference_date())
            .field("base_date", &self.inflation.base_date)
            .field("base_rate", &self.inflation.base_rate)
            .field("frequency", &self.inflation.frequency)
            .field("interpolator", &self.interpolator)
            .field("max_date", &self.max_date)
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> PiecewiseYoYInflationCurve<I> {
    /// Bootstraps a `PiecewiseYoYInflationCurve` using the default [`IterativeBootstrap`] solver.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        reference_date: Date,
        base_date: Date,
        base_yoy_rate: Rate,
        frequency: Frequency,
        day_counter: DayCounter,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>>,
        seasonality: Option<Arc<dyn Seasonality>>,
        interpolator: I,
    ) -> Result<Self> {
        Self::with_bootstrap(
            reference_date,
            base_date,
            base_yoy_rate,
            frequency,
            day_counter,
            helpers,
            seasonality,
            1.0e-12,
            interpolator,
            IterativeBootstrap::default(),
        )
    }

    /// Bootstraps a `PiecewiseYoYInflationCurve` with explicit `accuracy` and [`IterativeBootstrap`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_bootstrap(
        reference_date: Date,
        base_date: Date,
        base_yoy_rate: Rate,
        frequency: Frequency,
        day_counter: DayCounter,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>>,
        seasonality: Option<Arc<dyn Seasonality>>,
        accuracy: Real,
        interpolator: I,
        bootstrap: IterativeBootstrap,
    ) -> Result<Self> {
        ql_require!(
            base_yoy_rate > -1.0,
            "base YoY inflation rate ({base_yoy_rate}) < -100 %"
        );
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let inflation = InflationHeader {
            frequency,
            base_rate: Some(base_yoy_rate),
            base_date,
            seasonality,
        };
        let mut curve = Self {
            header,
            inflation,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: base_date,
            interpolation: None,
            accuracy,
        };
        validate_seasonality(curve.inflation.seasonality.as_ref(), &curve)?;
        bootstrap.bootstrap(&mut curve, &YoYInflationTraits, &mut helpers)?;
        Ok(curve)
    }

    /// Re-bootstraps this curve on `helpers` using existing nodal values as an initial guess.
    pub fn rebootstrap_with_initial(
        &mut self,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>],
        bootstrap: &IterativeBootstrap,
    ) -> Result<()> {
        bootstrap.bootstrap_with_initial(self, &YoYInflationTraits, helpers, true)
    }

    /// Attaches or replaces the seasonality adjustment, then re-bootstraps
    /// on `helpers` from the current nodes: the helpers are priced with the
    /// seasonality, as after C++'s `setSeasonality`, which notifies the
    /// curve to bootstrap again.
    ///
    /// # Errors
    /// Returns an error if the seasonality is inconsistent with the curve or
    /// the bootstrap fails.
    pub fn set_seasonality(
        &mut self,
        seasonality: Option<Arc<dyn Seasonality>>,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>],
    ) -> Result<()> {
        validate_seasonality(seasonality.as_ref(), self)?;
        self.inflation.seasonality = seasonality;
        self.rebootstrap_with_initial(helpers, &IterativeBootstrap::default())
    }

    /// Returns the maximum curve date.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the bootstrapped YoY inflation rates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.data
    }

    /// Returns the bootstrapped YoY inflation rates at the pillar dates.
    #[inline]
    pub fn rates(&self) -> &[Rate] {
        &self.data
    }

    /// Returns `(date, rate)` node pairs.
    pub fn nodes(&self) -> Vec<(Date, Rate)> {
        self.dates
            .iter()
            .copied()
            .zip(self.data.iter().copied())
            .collect()
    }
}

impl<I: Interpolator + Clone + 'static> rustingale_math::interpolations::Extrapolator
    for PiecewiseYoYInflationCurve<I>
{
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<I: Interpolator + Clone + 'static> TermStructure for PiecewiseYoYInflationCurve<I> {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<rustingale_core::Natural> {
        self.header.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> InflationTermStructure for PiecewiseYoYInflationCurve<I> {
    fn frequency(&self) -> Frequency {
        self.inflation.frequency
    }

    fn base_rate(&self) -> Result<Rate> {
        self.inflation
            .base_rate
            .ok_or_else(|| QlError::MissingData("base rate not available".into()))
    }

    fn base_date(&self) -> Date {
        self.inflation.base_date
    }

    fn seasonality(&self) -> Option<&Arc<dyn Seasonality>> {
        self.inflation.seasonality.as_ref()
    }

    fn as_inflation_term_structure(&self) -> &dyn InflationTermStructure {
        self
    }
}

impl<I: Interpolator + Clone + 'static> YoYInflationTermStructure
    for PiecewiseYoYInflationCurve<I>
{
    fn snapshot(&self) -> Option<Arc<dyn YoYInflationTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn yoy_rate_impl(&self, t: Time) -> Result<Rate> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("YoY inflation curve interpolation not initialized".into())
        })?;
        interp.value_with_extrapolation(t, true)
    }
}

impl<I: Interpolator + Clone + 'static> BootstrappableCurve for PiecewiseYoYInflationCurve<I> {
    type Target = dyn YoYInflationTermStructure;

    fn as_target(&self) -> &Self::Target {
        self
    }

    fn accuracy(&self) -> Real {
        self.accuracy
    }

    fn interpolator_is_global(&self) -> bool {
        self.interpolator.is_global()
    }

    fn interpolator_required_points(&self) -> Size {
        self.interpolator.required_points()
    }

    fn dates(&self) -> &[Date] {
        &self.dates
    }

    fn times(&self) -> &[Time] {
        &self.times
    }

    fn data(&self) -> &[Real] {
        &self.data
    }

    fn set_grid(&mut self, dates: Vec<Date>, times: Vec<Time>, data: Vec<Real>) {
        self.dates = dates;
        self.times = times;
        self.data = data;
    }

    fn set_data_at(&mut self, i: usize, value: Real) {
        self.data[i] = value;
    }

    fn data_mut(&mut self) -> &mut [Real] {
        &mut self.data
    }

    fn set_max_date(&mut self, max_date: Date) {
        self.max_date = max_date;
    }

    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()> {
        let x = self.times[..len].to_vec();
        let y = self.data[..len].to_vec();
        let interp = if use_linear_fallback {
            Linear.interpolate_without_update(x, y)?
        } else {
            self.interpolator.interpolate_without_update(x, y)?
        };
        self.interpolation = Some(interp);
        Ok(())
    }

    fn update_interpolation(&mut self) -> Result<()> {
        let interp = self
            .interpolation
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("interpolation not initialized".into()))?;
        let len = interp.x_values().len();
        interp.set_y_values(self.data[..len].to_vec())?;
        interp.update()
    }
}
