//! Spreaded, composite, and relinkable yield term structures matching
//! `ql/termstructures/yield/{zerospreadedtermstructure,forwardspreadedtermstructure,
//! piecewisezerospreadedtermstructure,piecewiseforwardspreadedtermstructure,
//! compositezeroyieldstructure,spreaddiscountcurve}.hpp`.

use crate::interpolated_curve::InterpolatedCurveData;
use crate::termstructure::TermStructure;
use crate::yields::yield_term_structure::{
    YieldTermStructure, ZeroYieldStructure, zero_yield_discount_impl,
};
use rustingale_core::{
    Compounding, DiscountFactor, Natural, QlError, Quote, Rate, Real, Result, Spread, Time, close,
    ql_require,
};
use rustingale_math::interpolations::{
    Extrapolator, Interpolation, Interpolator, Linear, LogLinear,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate};
use std::sync::{Arc, RwLock};

#[derive(Clone, Default)]
struct RelinkableState {
    curve: Option<Arc<dyn YieldTermStructure>>,
    extrapolate: bool,
}

/// Thread-safe relinkable handle to a [`YieldTermStructure`]
/// (`QuantLib::RelinkableHandle<YieldTermStructure>`).
///
/// Useful for late binding, null-underlying tests, and breaking cyclic curve
/// dependencies in [`MultiCurve`](super::piecewise_yield_curve::MultiCurve).
pub struct RelinkableYieldTermStructure {
    day_counter: DayCounter,
    calendar: Calendar,
    state: RwLock<RelinkableState>,
}

impl std::fmt::Debug for RelinkableYieldTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelinkableYieldTermStructure")
            .field("day_counter", &self.day_counter)
            .field("is_linked", &self.is_linked())
            .finish_non_exhaustive()
    }
}

impl RelinkableYieldTermStructure {
    /// Creates an empty (unlinked) handle with fixed `day_counter` and `calendar` metadata.
    #[must_use]
    pub fn empty(day_counter: DayCounter, calendar: Calendar) -> Self {
        Self {
            day_counter,
            calendar,
            state: RwLock::new(RelinkableState::default()),
        }
    }

    /// Creates an empty handle defaulting to `Actual365Fixed` and `NullCalendar`.
    #[must_use]
    pub fn new_empty() -> Self {
        Self::empty(
            DayCounter::new(Actual365Fixed::new()),
            Calendar::new(NullCalendar::new()),
        )
    }

    /// Creates a handle initially linked to `curve`.
    pub fn new(curve: Arc<dyn YieldTermStructure>) -> Self {
        let day_counter = curve.day_counter().clone();
        let calendar = curve.calendar().clone();
        let extrapolate = curve.allows_extrapolation();
        Self {
            day_counter,
            calendar,
            state: RwLock::new(RelinkableState {
                curve: Some(curve),
                extrapolate,
            }),
        }
    }

    /// Links this handle to `curve`.
    pub fn link_to(&self, curve: Arc<dyn YieldTermStructure>) {
        let extrap = curve.allows_extrapolation();
        if let Ok(mut guard) = self.state.write() {
            guard.curve = Some(curve);
            guard.extrapolate = extrap;
        }
    }

    /// Resets this handle to empty (unlinked).
    pub fn reset(&self) {
        if let Ok(mut guard) = self.state.write() {
            guard.curve = None;
        }
    }

    /// Returns `true` if a curve is currently linked.
    pub fn is_linked(&self) -> bool {
        self.state.read().is_ok_and(|g| g.curve.is_some())
    }

    fn current(&self) -> Result<Arc<dyn YieldTermStructure>> {
        let guard = self
            .state
            .read()
            .map_err(|_| QlError::InvalidOperation("relinkable yield curve lock poisoned".into()))?;
        guard
            .curve
            .clone()
            .ok_or_else(|| QlError::MissingData("relinkable yield curve handle is empty".into()))
    }
}

impl Extrapolator for RelinkableYieldTermStructure {
    fn enable_extrapolation(&mut self) {
        if let Ok(mut guard) = self.state.write() {
            guard.extrapolate = true;
        }
    }

    fn disable_extrapolation(&mut self) {
        if let Ok(mut guard) = self.state.write() {
            guard.extrapolate = false;
        }
    }

    fn allows_extrapolation(&self) -> bool {
        self.state.read().is_ok_and(|guard| {
            guard
                .curve
                .as_ref()
                .map_or(guard.extrapolate, |c| c.allows_extrapolation())
        })
    }
}

impl TermStructure for RelinkableYieldTermStructure {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        self.state.read().map_or_else(
            |_| Date::min_date(),
            |guard| {
                guard
                    .curve
                    .as_ref()
                    .map_or_else(Date::min_date, |c| c.reference_date())
            },
        )
    }

    fn max_date(&self) -> Date {
        self.state.read().map_or_else(
            |_| Date::min_date(),
            |guard| {
                guard
                    .curve
                    .as_ref()
                    .map_or_else(Date::min_date, |c| c.max_date())
            },
        )
    }

    fn time_from_reference(&self, date: Date) -> Time {
        if let Ok(guard) = self.state.read()
            && let Some(ref c) = guard.curve
        {
            return c.time_from_reference(date);
        }
        self.day_counter.year_fraction(self.reference_date(), date)
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.state
            .read()
            .ok()
            .and_then(|guard| guard.curve.as_ref().and_then(|c| c.settlement_days()))
    }
}

impl YieldTermStructure for RelinkableYieldTermStructure {
    /// A copy of the curve linked to at present.
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        let curve = self.current().ok()?;
        Some(curve.snapshot().unwrap_or(curve))
    }

    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        self.current().ok()?.flat_forward_nodes()
    }

    fn discount(&self, d: Date, extrapolate: bool) -> Result<DiscountFactor> {
        self.current()?.discount(d, extrapolate)
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let c = self.current()?;
        c.discount_impl(t)
    }

    fn jump_effect(&self, t: Time) -> Result<DiscountFactor> {
        let c = self.current()?;
        c.jump_effect(t)
    }
}

/// Converts a spreaded rate `(rate, comp, freq)` into continuously compounded zero yield.
fn spreaded_to_continuous(
    rate: Rate,
    day_counter: &DayCounter,
    compounding: Compounding,
    frequency: Frequency,
    t: Time,
) -> Result<Rate> {
    if compounding == Compounding::Continuous {
        return Ok(rate);
    }
    let t_eff = if t == 0.0 { 1.0 / 365.0 } else { t };
    let ir = InterestRate::new(rate, day_counter.clone(), compounding, frequency)?;
    Ok(ir
        .equivalent_rate(Compounding::Continuous, Frequency::NoFrequency, t_eff)?
        .rate())
}

/// Yield term structure with a constant additive spread on the zero yield rate
/// (`QuantLib::ZeroSpreadedTermStructure`).
#[derive(Clone)]
pub struct ZeroSpreadedTermStructure {
    original: Arc<dyn YieldTermStructure>,
    spread: Arc<dyn Quote>,
    compounding: Compounding,
    frequency: Frequency,
    extrapolate: bool,
}

impl std::fmt::Debug for ZeroSpreadedTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroSpreadedTermStructure")
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl ZeroSpreadedTermStructure {
    /// Creates a `ZeroSpreadedTermStructure` with explicit compounding and frequency.
    pub fn new(
        original: Arc<dyn YieldTermStructure>,
        spread: Arc<dyn Quote>,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Self {
        Self {
            original,
            spread,
            compounding,
            frequency,
            extrapolate: false,
        }
    }

    /// Creates a `ZeroSpreadedTermStructure` using continuous compounding.
    pub fn continuous(original: Arc<dyn YieldTermStructure>, spread: Arc<dyn Quote>) -> Self {
        Self::new(
            original,
            spread,
            Compounding::Continuous,
            Frequency::NoFrequency,
        )
    }

    /// Returns a reference to the underlying curve.
    #[inline]
    pub fn original_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.original
    }
}

impl Extrapolator for ZeroSpreadedTermStructure {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for ZeroSpreadedTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.original.reference_date()
    }

    fn max_date(&self) -> Date {
        self.original.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.original.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.original.settlement_days()
    }
}

impl ZeroYieldStructure for ZeroSpreadedTermStructure {
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let zero_rate = self
            .original
            .zero_rate_time(t, self.compounding, self.frequency, true)?;
        let shifted = zero_rate.rate() + self.spread.value()?;
        spreaded_to_continuous(
            shifted,
            self.original.day_counter(),
            self.compounding,
            self.frequency,
            t,
        )
    }
}

impl YieldTermStructure for ZeroSpreadedTermStructure {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}

/// Yield term structure with a constant additive spread on the instantaneous forward rate
/// (`QuantLib::ForwardSpreadedTermStructure`).
#[derive(Clone)]
pub struct ForwardSpreadedTermStructure {
    original: Arc<dyn YieldTermStructure>,
    spread: Arc<dyn Quote>,
    extrapolate: bool,
}

impl std::fmt::Debug for ForwardSpreadedTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardSpreadedTermStructure")
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl ForwardSpreadedTermStructure {
    /// Creates a `ForwardSpreadedTermStructure` over `original` with instantaneous forward `spread`.
    pub fn new(original: Arc<dyn YieldTermStructure>, spread: Arc<dyn Quote>) -> Self {
        Self {
            original,
            spread,
            extrapolate: false,
        }
    }

    /// Returns a reference to the underlying curve.
    #[inline]
    pub fn original_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.original
    }
}

impl Extrapolator for ForwardSpreadedTermStructure {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for ForwardSpreadedTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.original.reference_date()
    }

    fn max_date(&self) -> Date {
        self.original.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.original.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.original.settlement_days()
    }
}

impl ZeroYieldStructure for ForwardSpreadedTermStructure {
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let base_zero = self
            .original
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(base_zero + self.spread.value()?)
    }
}

impl YieldTermStructure for ForwardSpreadedTermStructure {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}

/// Cached interpolation state for piecewise spreaded curves, automatically refreshing
/// when underlying quote values or the reference date change.
#[derive(Debug, Clone)]
struct SpreadInterpCache {
    ref_date: Date,
    times: Vec<Time>,
    values: Vec<Spread>,
    interpolation: Interpolation,
}

impl SpreadInterpCache {
    fn build<I: Interpolator>(
        original: &dyn YieldTermStructure,
        dates: &[Date],
        spreads: &[Arc<dyn Quote>],
        interpolator: &I,
    ) -> Result<Self> {
        let ref_date = original.reference_date();
        let dc = original.day_counter();
        let times: Vec<Time> = dates
            .iter()
            .map(|&d| dc.year_fraction(ref_date, d))
            .collect();
        let mut values = Vec::with_capacity(spreads.len());
        for q in spreads {
            values.push(q.value()?);
        }
        let interpolation = interpolator.interpolate(times.clone(), values.clone())?;
        Ok(Self {
            ref_date,
            times,
            values,
            interpolation,
        })
    }

    fn ensure_fresh<I: Interpolator>(
        cache_lock: &RwLock<SpreadInterpCache>,
        original: &dyn YieldTermStructure,
        dates: &[Date],
        spreads: &[Arc<dyn Quote>],
        interpolator: &I,
    ) -> Result<()> {
        let ref_date = original.reference_date();
        {
            let guard = cache_lock
                .read()
                .map_err(|_| QlError::InvalidOperation("spread cache rwlock poisoned".into()))?;
            if guard.ref_date == ref_date && guard.values.len() == spreads.len() {
                let mut same = true;
                for (&cached, q) in guard.values.iter().zip(spreads.iter()) {
                    if q.value()?.to_bits() != cached.to_bits() {
                        same = false;
                        break;
                    }
                }
                if same {
                    return Ok(());
                }
            }
        }
        let mut current_vals = Vec::with_capacity(spreads.len());
        for q in spreads {
            current_vals.push(q.value()?);
        }
        let mut guard = cache_lock
            .write()
            .map_err(|_| QlError::InvalidOperation("spread cache rwlock poisoned".into()))?;
        let times: Vec<Time> = dates
            .iter()
            .map(|&d| original.day_counter().year_fraction(ref_date, d))
            .collect();
        let interpolation = interpolator.interpolate(times.clone(), current_vals.clone())?;
        *guard = Self {
            ref_date,
            times,
            values: current_vals,
            interpolation,
        };
        Ok(())
    }

    fn calc_spread(&self, t: Time) -> Result<Spread> {
        if t <= self.times[0] {
            Ok(self.values[0])
        } else if t >= self.times[self.times.len() - 1] {
            Ok(self.values[self.values.len() - 1])
        } else {
            self.interpolation.value_with_extrapolation(t, true)
        }
    }
}

/// Yield term structure with an interpolated vector of spreads on the zero-yield rate
/// (`QuantLib::InterpolatedPiecewiseZeroSpreadedTermStructure`).
pub struct InterpolatedPiecewiseZeroSpreadedTermStructure<I: Interpolator = Linear> {
    original: Arc<dyn YieldTermStructure>,
    spreads: Vec<Arc<dyn Quote>>,
    dates: Vec<Date>,
    compounding: Compounding,
    frequency: Frequency,
    interpolator: I,
    cache: RwLock<SpreadInterpCache>,
    extrapolate: bool,
}

/// Piecewise zero-spreaded yield curve using [`Linear`] interpolation
/// (`QuantLib::PiecewiseZeroSpreadedTermStructure`).
pub type PiecewiseZeroSpreadedTermStructure =
    InterpolatedPiecewiseZeroSpreadedTermStructure<Linear>;

impl<I: Interpolator + Clone> Clone for InterpolatedPiecewiseZeroSpreadedTermStructure<I> {
    fn clone(&self) -> Self {
        Self {
            original: Arc::clone(&self.original),
            spreads: self.spreads.clone(),
            dates: self.dates.clone(),
            compounding: self.compounding,
            frequency: self.frequency,
            interpolator: self.interpolator.clone(),
            cache: RwLock::new(
                self.cache
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone(),
            ),
            extrapolate: self.extrapolate,
        }
    }
}

impl<I: Interpolator + std::fmt::Debug> std::fmt::Debug
    for InterpolatedPiecewiseZeroSpreadedTermStructure<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedPiecewiseZeroSpreadedTermStructure")
            .field("dates", &self.dates)
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .field("interpolator", &self.interpolator)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl InterpolatedPiecewiseZeroSpreadedTermStructure<Linear> {
    /// Creates a piecewise zero-spreaded curve with [`Linear`] interpolation and continuous compounding.
    pub fn linear(
        original: Arc<dyn YieldTermStructure>,
        spreads: Vec<Arc<dyn Quote>>,
        dates: Vec<Date>,
    ) -> Result<Self> {
        Self::new(
            original,
            spreads,
            dates,
            Compounding::Continuous,
            Frequency::NoFrequency,
            Linear,
        )
    }
}

impl<I: Interpolator> InterpolatedPiecewiseZeroSpreadedTermStructure<I> {
    /// Creates an `InterpolatedPiecewiseZeroSpreadedTermStructure`.
    pub fn new(
        original: Arc<dyn YieldTermStructure>,
        spreads: Vec<Arc<dyn Quote>>,
        dates: Vec<Date>,
        compounding: Compounding,
        frequency: Frequency,
        interpolator: I,
    ) -> Result<Self> {
        ql_require!(!spreads.is_empty(), "no spreads given");
        ql_require!(
            spreads.len() == dates.len(),
            "spread and date vector have different sizes"
        );
        ql_require!(
            dates.len() >= interpolator.required_points(),
            "not enough spread dates ({} provided, {} required)",
            dates.len(),
            interpolator.required_points()
        );
        let cache = SpreadInterpCache::build(&*original, &dates, &spreads, &interpolator)?;
        Ok(Self {
            original,
            spreads,
            dates,
            compounding,
            frequency,
            interpolator,
            cache: RwLock::new(cache),
            extrapolate: false,
        })
    }

    /// Returns the spread pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
}

impl<I: Interpolator> Extrapolator for InterpolatedPiecewiseZeroSpreadedTermStructure<I> {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl<I: Interpolator> TermStructure for InterpolatedPiecewiseZeroSpreadedTermStructure<I> {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.original.reference_date()
    }

    fn max_date(&self) -> Date {
        self.original
            .max_date()
            .min(self.dates[self.dates.len() - 1])
    }

    fn calendar(&self) -> &Calendar {
        self.original.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.original.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> ZeroYieldStructure
    for InterpolatedPiecewiseZeroSpreadedTermStructure<I>
{
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        SpreadInterpCache::ensure_fresh(
            &self.cache,
            &*self.original,
            &self.dates,
            &self.spreads,
            &self.interpolator,
        )?;
        let spread = {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("spread cache rwlock poisoned".into()))?;
            guard.calc_spread(t)?
        };
        let zero_rate = self
            .original
            .zero_rate_time(t, self.compounding, self.frequency, true)?;
        let shifted = zero_rate.rate() + spread;
        spreaded_to_continuous(
            shifted,
            self.original.day_counter(),
            self.compounding,
            self.frequency,
            t,
        )
    }
}

impl<I: Interpolator + Clone + 'static> YieldTermStructure
    for InterpolatedPiecewiseZeroSpreadedTermStructure<I>
{
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}

/// Yield term structure with an interpolated vector of spreads on the instantaneous forward rate
/// (`QuantLib::InterpolatedPiecewiseForwardSpreadedTermStructure`).
pub struct InterpolatedPiecewiseForwardSpreadedTermStructure<I: Interpolator = Linear> {
    original: Arc<dyn YieldTermStructure>,
    spreads: Vec<Arc<dyn Quote>>,
    dates: Vec<Date>,
    interpolator: I,
    cache: RwLock<SpreadInterpCache>,
    extrapolate: bool,
}

/// Piecewise forward-spreaded yield curve using [`Linear`] interpolation.
pub type PiecewiseForwardSpreadedTermStructure =
    InterpolatedPiecewiseForwardSpreadedTermStructure<Linear>;

impl<I: Interpolator + Clone> Clone for InterpolatedPiecewiseForwardSpreadedTermStructure<I> {
    fn clone(&self) -> Self {
        Self {
            original: Arc::clone(&self.original),
            spreads: self.spreads.clone(),
            dates: self.dates.clone(),

            interpolator: self.interpolator.clone(),
            cache: RwLock::new(
                self.cache
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone(),
            ),
            extrapolate: self.extrapolate,
        }
    }
}

impl<I: Interpolator + std::fmt::Debug> std::fmt::Debug
    for InterpolatedPiecewiseForwardSpreadedTermStructure<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedPiecewiseForwardSpreadedTermStructure")
            .field("dates", &self.dates)
            .field("interpolator", &self.interpolator)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator> InterpolatedPiecewiseForwardSpreadedTermStructure<I> {
    /// Creates an `InterpolatedPiecewiseForwardSpreadedTermStructure`.
    pub fn new(
        original: Arc<dyn YieldTermStructure>,
        spreads: Vec<Arc<dyn Quote>>,
        dates: Vec<Date>,
        interpolator: I,
    ) -> Result<Self> {
        ql_require!(!spreads.is_empty(), "no spreads given");
        ql_require!(
            spreads.len() == dates.len(),
            "spread and date vector have different sizes"
        );
        ql_require!(
            dates.len() >= interpolator.required_points(),
            "not enough spread dates ({} provided, {} required)",
            dates.len(),
            interpolator.required_points()
        );
        let cache = SpreadInterpCache::build(&*original, &dates, &spreads, &interpolator)?;
        Ok(Self {
            original,
            spreads,
            dates,
            interpolator,
            cache: RwLock::new(cache),
            extrapolate: false,
        })
    }

    /// Returns the spread pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
}

impl<I: Interpolator> Extrapolator for InterpolatedPiecewiseForwardSpreadedTermStructure<I> {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl<I: Interpolator> TermStructure for InterpolatedPiecewiseForwardSpreadedTermStructure<I> {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.original.reference_date()
    }

    fn max_date(&self) -> Date {
        self.original
            .max_date()
            .min(self.dates[self.dates.len() - 1])
    }

    fn calendar(&self) -> &Calendar {
        self.original.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.original.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> ZeroYieldStructure
    for InterpolatedPiecewiseForwardSpreadedTermStructure<I>
{
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        SpreadInterpCache::ensure_fresh(
            &self.cache,
            &*self.original,
            &self.dates,
            &self.spreads,
            &self.interpolator,
        )?;
        let spread_primitive = {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("spread cache rwlock poisoned".into()))?;
            if t == 0.0 {
                guard.calc_spread(0.0)?
            } else {
                let t_max = guard.times[guard.times.len() - 1];
                let integral = if t <= t_max {
                    guard.interpolation.primitive_with_extrapolation(t, true)?
                } else {
                    guard
                        .interpolation
                        .primitive_with_extrapolation(t_max, true)?
                        + guard.values[guard.values.len() - 1] * (t - t_max)
                };
                integral / t
            }
        };
        let base_zero = self
            .original
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(base_zero + spread_primitive)
    }
}

impl<I: Interpolator + Clone + 'static> YieldTermStructure
    for InterpolatedPiecewiseForwardSpreadedTermStructure<I>
{
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}

/// Composite yield term structure combining two underlying zero-yield curves via a
/// binary function `f(r1, r2)` (`QuantLib::CompositeZeroYieldStructure`).
pub struct CompositeZeroYieldStructure<F> {
    curve1: Arc<dyn YieldTermStructure>,
    curve2: Arc<dyn YieldTermStructure>,
    f: Arc<F>,
    compounding: Compounding,
    frequency: Frequency,
    extrapolate: bool,
}

impl<F> Clone for CompositeZeroYieldStructure<F> {
    fn clone(&self) -> Self {
        Self {
            curve1: Arc::clone(&self.curve1),
            curve2: Arc::clone(&self.curve2),
            f: Arc::clone(&self.f),
            compounding: self.compounding,
            frequency: self.frequency,
            extrapolate: self.extrapolate,
        }
    }
}

impl<F> std::fmt::Debug for CompositeZeroYieldStructure<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositeZeroYieldStructure")
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl<F> CompositeZeroYieldStructure<F>
where
    F: Fn(Rate, Rate) -> Rate + Send + Sync,
{
    /// Creates a `CompositeZeroYieldStructure` combining `curve1` and `curve2` using `f`.
    pub fn new(
        curve1: Arc<dyn YieldTermStructure>,
        curve2: Arc<dyn YieldTermStructure>,
        f: F,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Self {
        let extrapolate = curve1.allows_extrapolation() && curve2.allows_extrapolation();
        Self {
            curve1,
            curve2,
            f: Arc::new(f),
            compounding,
            frequency,
            extrapolate,
        }
    }

    /// Creates a `CompositeZeroYieldStructure` using continuous compounding.
    pub fn continuous(
        curve1: Arc<dyn YieldTermStructure>,
        curve2: Arc<dyn YieldTermStructure>,
        f: F,
    ) -> Self {
        Self::new(
            curve1,
            curve2,
            f,
            Compounding::Continuous,
            Frequency::NoFrequency,
        )
    }
}

impl<F: Send + Sync> Extrapolator for CompositeZeroYieldStructure<F> {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl<F: Send + Sync> TermStructure for CompositeZeroYieldStructure<F> {
    fn day_counter(&self) -> &DayCounter {
        self.curve1.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.curve1.reference_date()
    }

    fn max_date(&self) -> Date {
        self.curve1.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.curve1.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.curve1.settlement_days()
    }

    fn max_time(&self) -> Time {
        self.curve1.max_time()
    }
}

impl<F> ZeroYieldStructure for CompositeZeroYieldStructure<F>
where
    F: Fn(Rate, Rate) -> Rate + Send + Sync + 'static,
{
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let r1 = self
            .curve1
            .zero_rate_time(t, self.compounding, self.frequency, true)?
            .rate();
        let r2 = self
            .curve2
            .zero_rate_time(t, self.compounding, self.frequency, true)?
            .rate();
        let combined = (self.f)(r1, r2);
        spreaded_to_continuous(
            combined,
            self.day_counter(),
            self.compounding,
            self.frequency,
            t,
        )
    }
}

impl<F> YieldTermStructure for CompositeZeroYieldStructure<F>
where
    F: Fn(Rate, Rate) -> Rate + Send + Sync + 'static,
{
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}

/// Yield curve based on interpolation of discount factors applied as a multiplicative
/// spread to a base [`YieldTermStructure`] (`QuantLib::InterpolatedSpreadDiscountCurve`).
#[derive(Clone)]
pub struct InterpolatedSpreadDiscountCurve {
    base_curve: Arc<dyn YieldTermStructure>,
    curve: InterpolatedCurveData,
    extrapolate: bool,
}

/// Spread discount curve using [`LogLinear`] interpolation (`QuantLib::SpreadDiscountCurve`).
pub type SpreadDiscountCurve = InterpolatedSpreadDiscountCurve;

impl std::fmt::Debug for InterpolatedSpreadDiscountCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedSpreadDiscountCurve")
            .field("dates", &self.curve.dates)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl InterpolatedSpreadDiscountCurve {
    /// Creates an `InterpolatedSpreadDiscountCurve` using [`LogLinear`] interpolation.
    pub fn new(
        base_curve: Arc<dyn YieldTermStructure>,
        dates: Vec<Date>,
        dfs: Vec<DiscountFactor>,
    ) -> Result<Self> {
        Self::with_interpolator(base_curve, dates, dfs, &LogLinear)
    }

    /// Creates an `InterpolatedSpreadDiscountCurve` with a custom `interpolator`.
    pub fn with_interpolator(
        base_curve: Arc<dyn YieldTermStructure>,
        dates: Vec<Date>,
        dfs: Vec<DiscountFactor>,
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
        let reference_date = base_curve.reference_date();
        ql_require!(
            dates[0] == reference_date,
            "the first date ({}) should be the same as in the base curve ({reference_date})",
            dates[0]
        );
        let times =
            InterpolatedCurveData::setup_times(&dates, reference_date, base_curve.day_counter())?;
        let curve = InterpolatedCurveData::build(dates, times, dfs, interpolator)?;
        Ok(Self {
            base_curve,
            curve,
            extrapolate: false,
        })
    }

    /// Overrides the maximum curve date (before taking `min` with `base_curve.max_date()`).
    pub fn set_max_date(&mut self, max_date: Date) {
        self.curve.max_date_override = Some(max_date);
    }

    /// Returns a reference to the underlying base curve.
    #[inline]
    pub fn base_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.base_curve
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

    /// Returns the spread discount factors at the pillar dates.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.curve.data
    }

    /// Returns `(date, spread_discount)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.curve.nodes()
    }

    fn calc_spread(&self, t: Time) -> Result<DiscountFactor> {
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
}

impl Extrapolator for InterpolatedSpreadDiscountCurve {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for InterpolatedSpreadDiscountCurve {
    fn day_counter(&self) -> &DayCounter {
        self.base_curve.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_curve.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_curve.max_date().min(self.curve.max_date())
    }

    fn calendar(&self) -> &Calendar {
        self.base_curve.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.base_curve.settlement_days()
    }
}

impl YieldTermStructure for InterpolatedSpreadDiscountCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let base_df = self
            .base_curve
            .discount_time(t, self.base_curve.allows_extrapolation())?;
        Ok(base_df * self.calc_spread(t)?)
    }
}
