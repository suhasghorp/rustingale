//! Piecewise bootstrapped credit default-probability curves and traits matching
//! `ql/termstructures/credit/probabilitytraits.hpp` and
//! `ql/termstructures/credit/piecewisedefaultcurve.hpp`.

use crate::bootstrap::{
    BootstrapHelper, BootstrapTraits, BootstrappableCurve, GlobalBootstrap, IterativeBootstrap,
    LocalBootstrap,
};
use crate::credit::default_term_structure::{DefaultJumpData, DefaultProbabilityTermStructure};
use crate::termstructure::{TermStructure, TermStructureHeader};
use rustingale_core::{
    Natural, Probability, QL_EPSILON, QlError, Quote, Rate, Real, Result, Size, Time, ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    BackwardFlat, Cubic, Extrapolator, ForwardFlat, Interpolation, Interpolator, Linear, LogCubic,
    LogLinear,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

const AVG_HAZARD_RATE: Real = 0.01;
const MAX_HAZARD_RATE: Real = 1.0;

/// Curve quantity bootstrapped at each pillar of a [`PiecewiseDefaultCurve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CreditBootstrapTrait {
    /// Bootstrap survival probabilities $S(t_i)$.
    #[default]
    SurvivalProbability,
    /// Bootstrap instantaneous continuously compounded hazard rates $h(t_i)$.
    HazardRate,
    /// Bootstrap default densities $p(t_i)$.
    DefaultDensity,
}

/// Polymorphic interpolator selection for [`PiecewiseDefaultCurve`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CreditInterpolatorKind {
    /// Log-linear interpolation.
    LogLinear(LogLinear),
    /// Piecewise linear interpolation.
    Linear(Linear),
    /// Backward-flat step interpolation.
    BackwardFlat(BackwardFlat),
    /// Forward-flat step interpolation.
    ForwardFlat(ForwardFlat),
    /// Cubic spline / local cubic interpolation.
    Cubic(Cubic),
    /// Log-cubic interpolation.
    LogCubic(LogCubic),
}

impl Default for CreditInterpolatorKind {
    fn default() -> Self {
        Self::LogLinear(LogLinear)
    }
}

impl Interpolator for CreditInterpolatorKind {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        match self {
            Self::LogLinear(i) => i.interpolate(x, y),
            Self::Linear(i) => i.interpolate(x, y),
            Self::BackwardFlat(i) => i.interpolate(x, y),
            Self::ForwardFlat(i) => i.interpolate(x, y),
            Self::Cubic(i) => i.interpolate(x, y),
            Self::LogCubic(i) => i.interpolate(x, y),
        }
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        match self {
            Self::LogLinear(i) => i.interpolate_without_update(x, y),
            Self::Linear(i) => i.interpolate_without_update(x, y),
            Self::BackwardFlat(i) => i.interpolate_without_update(x, y),
            Self::ForwardFlat(i) => i.interpolate_without_update(x, y),
            Self::Cubic(i) => i.interpolate_without_update(x, y),
            Self::LogCubic(i) => i.interpolate_without_update(x, y),
        }
    }

    fn is_global(&self) -> bool {
        match self {
            Self::LogLinear(i) => i.is_global(),
            Self::Linear(i) => i.is_global(),
            Self::BackwardFlat(i) => i.is_global(),
            Self::ForwardFlat(i) => i.is_global(),
            Self::Cubic(i) => i.is_global(),
            Self::LogCubic(i) => i.is_global(),
        }
    }

    fn required_points(&self) -> Size {
        match self {
            Self::LogLinear(i) => i.required_points(),
            Self::Linear(i) => i.required_points(),
            Self::BackwardFlat(i) => i.required_points(),
            Self::ForwardFlat(i) => i.required_points(),
            Self::Cubic(i) => i.required_points(),
            Self::LogCubic(i) => i.required_points(),
        }
    }
}

/// Bootstrap solver choice for [`PiecewiseDefaultCurve`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CreditBootstrapSolver {
    /// Sequential 1-D root-finding bootstrapper ([`IterativeBootstrap`]).
    Iterative(IterativeBootstrap),
    /// Localized Levenberg-Marquardt bootstrapper ([`LocalBootstrap`]).
    Local(LocalBootstrap),
    /// Global simultaneous optimization bootstrapper ([`GlobalBootstrap`]).
    Global(GlobalBootstrap<dyn DefaultProbabilityTermStructure>),
}

impl Default for CreditBootstrapSolver {
    fn default() -> Self {
        Self::Iterative(IterativeBootstrap::default())
    }
}

/// Survival-probability bootstrap traits (`QuantLib::SurvivalProbability`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SurvivalProbabilityTraits;

/// Hazard-rate bootstrap traits (`QuantLib::HazardRate`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HazardRateTraits;

/// Default-density bootstrap traits (`QuantLib::DefaultDensity`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultDensityTraits;

impl<C> BootstrapTraits<C> for SurvivalProbabilityTraits
where
    C: BootstrappableCurve + DefaultProbabilityTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        1.0
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        let data = BootstrappableCurve::data(curve);
        let dates = BootstrappableCurve::dates(curve);
        if valid_data {
            return Ok(data[i]);
        }
        if i == 1 {
            return Ok(1.0 / (1.0 + AVG_HAZARD_RATE * 0.25));
        }
        curve.survival_probability(dates[i], true)
    }

    fn min_value_after(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return data.last().map_or(0.0, |&v| v / 2.0);
        }
        let dt = times[i] - times[i - 1];
        data[i - 1] * (-MAX_HAZARD_RATE * dt).exp()
    }

    fn max_value_after(
        &self,
        i: usize,
        curve: &C,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        BootstrappableCurve::data(curve)[i - 1]
    }

    fn update_guess(&self, data: &mut [Real], p: Real, i: usize) {
        data[i] = p;
    }

    fn max_iterations(&self) -> Size {
        50
    }

    fn has_transform(&self) -> bool {
        true
    }

    fn transform_direct(&self, x: Real, _i: usize, _curve: &C) -> Real {
        x.exp()
    }

    fn transform_inverse(&self, x: Real, _i: usize, _curve: &C) -> Result<Real> {
        ql_require!(
            x > 0.0,
            "survival probability ({x}) must be positive for log transform"
        );
        Ok(x.ln())
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        let g: Vec<Real> = times[1..].iter().map(|&t| -AVG_HAZARD_RATE * t).collect();
        Ok((Array::from_vec(g), false))
    }
}

impl<C> BootstrapTraits<C> for HazardRateTraits
where
    C: BootstrappableCurve + DefaultProbabilityTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_HAZARD_RATE
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        let data = BootstrappableCurve::data(curve);
        let dates = BootstrappableCurve::dates(curve);
        if valid_data {
            return Ok(data[i]);
        }
        if i == 1 {
            return Ok(AVG_HAZARD_RATE);
        }
        curve.hazard_rate(dates[i], true)
    }

    fn min_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        if valid_data {
            let r = data.iter().copied().fold(Real::INFINITY, Real::min);
            return r / 2.0;
        }
        QL_EPSILON
    }

    fn max_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        if valid_data {
            let r = data.iter().copied().fold(Real::NEG_INFINITY, Real::max);
            return r * 2.0;
        }
        MAX_HAZARD_RATE
    }

    fn update_guess(&self, data: &mut [Real], rate: Real, i: usize) {
        data[i] = rate;
        if i == 1 {
            data[0] = rate;
        }
    }

    fn max_iterations(&self) -> Size {
        30
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        Ok((Array::from_elem(times.len() - 1, AVG_HAZARD_RATE), true))
    }
}

impl<C> BootstrapTraits<C> for DefaultDensityTraits
where
    C: BootstrappableCurve + DefaultProbabilityTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_HAZARD_RATE
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        let data = BootstrappableCurve::data(curve);
        let dates = BootstrappableCurve::dates(curve);
        if valid_data {
            return Ok(data[i]);
        }
        if i == 1 {
            return Ok(AVG_HAZARD_RATE);
        }
        curve.default_density(dates[i], true)
    }

    fn min_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        if valid_data {
            let r = data.iter().copied().fold(Real::INFINITY, Real::min);
            return r / 2.0;
        }
        QL_EPSILON
    }

    fn max_value_after(
        &self,
        _i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        if valid_data {
            let r = data.iter().copied().fold(Real::NEG_INFINITY, Real::max);
            return r * 2.0;
        }
        MAX_HAZARD_RATE
    }

    fn update_guess(&self, data: &mut [Real], density: Real, i: usize) {
        data[i] = density;
        if i == 1 {
            data[0] = density;
        }
    }

    fn max_iterations(&self) -> Size {
        30
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        Ok((Array::from_elem(times.len() - 1, AVG_HAZARD_RATE), true))
    }
}

fn dispatch_bootstrap<I: Interpolator + Clone + 'static>(
    curve: &mut PiecewiseDefaultCurve<I>,
    trait_kind: CreditBootstrapTrait,
    helpers: &mut [Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>],
    solver: &CreditBootstrapSolver,
    valid_curve_guess: bool,
) -> Result<()> {
    match solver {
        CreditBootstrapSolver::Iterative(ib) => match trait_kind {
            CreditBootstrapTrait::SurvivalProbability => ib.bootstrap_with_initial(
                curve,
                &SurvivalProbabilityTraits,
                helpers,
                valid_curve_guess,
            ),
            CreditBootstrapTrait::HazardRate => {
                ib.bootstrap_with_initial(curve, &HazardRateTraits, helpers, valid_curve_guess)
            }
            CreditBootstrapTrait::DefaultDensity => {
                ib.bootstrap_with_initial(curve, &DefaultDensityTraits, helpers, valid_curve_guess)
            }
        },
        CreditBootstrapSolver::Local(lb) => match trait_kind {
            CreditBootstrapTrait::SurvivalProbability => {
                lb.bootstrap(curve, &SurvivalProbabilityTraits, helpers)
            }
            CreditBootstrapTrait::HazardRate => lb.bootstrap(curve, &HazardRateTraits, helpers),
            CreditBootstrapTrait::DefaultDensity => {
                lb.bootstrap(curve, &DefaultDensityTraits, helpers)
            }
        },
        CreditBootstrapSolver::Global(gb) => match trait_kind {
            CreditBootstrapTrait::SurvivalProbability => {
                gb.bootstrap(curve, &SurvivalProbabilityTraits, helpers)
            }
            CreditBootstrapTrait::HazardRate => gb.bootstrap(curve, &HazardRateTraits, helpers),
            CreditBootstrapTrait::DefaultDensity => {
                gb.bootstrap(curve, &DefaultDensityTraits, helpers)
            }
        },
    }
}

/// Piecewise bootstrapped credit default-probability term structure
/// (`QuantLib::PiecewiseDefaultCurve`).
#[derive(Clone)]
pub struct PiecewiseDefaultCurve<I: Interpolator + Clone + 'static = LogLinear> {
    header: TermStructureHeader,
    trait_kind: CreditBootstrapTrait,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    active_len: usize,
    max_date: Date,
    interpolation: Option<Interpolation>,
    jumps: DefaultJumpData,
    accuracy: Real,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseDefaultCurve<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseDefaultCurve")
            .field("reference_date", &self.header.reference_date())
            .field("trait_kind", &self.trait_kind)
            .field("interpolator", &self.interpolator)
            .field("max_date", &self.max_date)
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> PiecewiseDefaultCurve<I> {
    /// Bootstraps a `PiecewiseDefaultCurve` with a fixed `reference_date`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "mirrors QuantLib C++ constructor ergonomics"
    )]
    pub fn from_reference_date(
        reference_date: Date,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>,
        day_counter: DayCounter,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: I,
        trait_kind: CreditBootstrapTrait,
        solver: CreditBootstrapSolver,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let jumps = DefaultJumpData::new(jumps, jump_dates, reference_date, header.day_counter())?;
        Self::build_with_header(
            header,
            jumps,
            &mut helpers,
            interpolator,
            trait_kind,
            &solver,
        )
    }

    /// Bootstraps a `PiecewiseDefaultCurve` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "mirrors QuantLib C++ constructor ergonomics"
    )]
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>,
        day_counter: DayCounter,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: I,
        trait_kind: CreditBootstrapTrait,
        solver: CreditBootstrapSolver,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let jumps = DefaultJumpData::new(jumps, jump_dates, ref_date, header.day_counter())?;
        Self::build_with_header(
            header,
            jumps,
            &mut helpers,
            interpolator,
            trait_kind,
            &solver,
        )
    }

    /// Creates a `PiecewiseDefaultCurve` using the default [`IterativeBootstrap`] solver
    /// with a fixed `reference_date`.
    pub fn new(
        reference_date: Date,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>,
        day_counter: DayCounter,
        interpolator: I,
        trait_kind: CreditBootstrapTrait,
    ) -> Result<Self> {
        Self::from_reference_date(
            reference_date,
            helpers,
            day_counter,
            Vec::new(),
            Vec::new(),
            interpolator,
            trait_kind,
            CreditBootstrapSolver::default(),
        )
    }

    /// Creates a `PiecewiseDefaultCurve` with an explicit [`IterativeBootstrap`] configuration
    /// and a fixed `reference_date`.
    pub fn with_bootstrap(
        reference_date: Date,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>,
        day_counter: DayCounter,
        interpolator: I,
        trait_kind: CreditBootstrapTrait,
        bootstrap: IterativeBootstrap,
    ) -> Result<Self> {
        Self::from_reference_date(
            reference_date,
            helpers,
            day_counter,
            Vec::new(),
            Vec::new(),
            interpolator,
            trait_kind,
            CreditBootstrapSolver::Iterative(bootstrap),
        )
    }

    fn build_with_header(
        header: TermStructureHeader,
        jumps: DefaultJumpData,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>],
        interpolator: I,
        trait_kind: CreditBootstrapTrait,
        solver: &CreditBootstrapSolver,
    ) -> Result<Self> {
        let ref_date = header.reference_date();
        let mut curve = Self {
            header,
            trait_kind,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            active_len: 0,
            max_date: ref_date,
            interpolation: None,
            jumps,
            accuracy: 1.0e-12,
        };
        dispatch_bootstrap(&mut curve, trait_kind, helpers, solver, false)?;
        Ok(curve)
    }

    /// Re-bootstraps this curve on `helpers` using the current nodal data as an initial
    /// guess (falling back to a fresh bootstrap if the previous guess fails).
    pub fn rebootstrap_with_initial(
        &mut self,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>],
        solver: &CreditBootstrapSolver,
    ) -> Result<()> {
        dispatch_bootstrap(self, self.trait_kind, helpers, solver, true)
    }

    /// Overrides the bootstrap convergence accuracy (default `1e-12`).
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Returns the bootstrapped trait kind.
    #[inline]
    pub const fn trait_kind(&self) -> CreditBootstrapTrait {
        self.trait_kind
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

    /// Returns the raw bootstrapped nodal values.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.data
    }

    /// Returns `(date, value)` pillar pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.dates
            .iter()
            .copied()
            .zip(self.data.iter().copied())
            .collect()
    }

    /// Returns the maximum curve date.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    fn initialized_interp(&self) -> Result<(&Interpolation, usize)> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("curve interpolation not initialized".into())
        })?;
        ql_require!(self.active_len > 0, "curve grid is empty");
        Ok((interp, self.active_len - 1))
    }
}

impl<I: Interpolator + Clone + 'static> Extrapolator for PiecewiseDefaultCurve<I> {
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

impl<I: Interpolator + Clone + 'static> TermStructure for PiecewiseDefaultCurve<I> {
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

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> DefaultProbabilityTermStructure
    for PiecewiseDefaultCurve<I>
{
    fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
        use std::any::TypeId;
        let i = TypeId::of::<I>();
        let flat = match self.trait_kind {
            CreditBootstrapTrait::SurvivalProbability => i == TypeId::of::<LogLinear>(),
            CreditBootstrapTrait::HazardRate => i == TypeId::of::<BackwardFlat>(),
            CreditBootstrapTrait::DefaultDensity => false,
        };
        flat.then(|| self.dates.clone())
    }

    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        let (interp, last) = self.initialized_interp()?;
        let t_max = self.times[last];
        match self.trait_kind {
            CreditBootstrapTrait::SurvivalProbability => {
                if t <= t_max {
                    return interp.value_with_extrapolation(t, true);
                }
                let s_max = self.data[last];
                let deriv = interp.derivative_with_extrapolation(t_max, true)?;
                let hazard_max = -deriv / s_max;
                Ok(s_max * (-hazard_max * (t - t_max)).exp())
            }
            CreditBootstrapTrait::HazardRate => {
                if t == 0.0 {
                    return Ok(1.0);
                }
                let integral = if t <= t_max {
                    interp.primitive_with_extrapolation(t, true)?
                } else {
                    interp.primitive_with_extrapolation(t_max, true)?
                        + self.data[last] * (t - t_max)
                };
                Ok((-integral).exp())
            }
            CreditBootstrapTrait::DefaultDensity => {
                if t == 0.0 {
                    return Ok(1.0);
                }
                let integral = if t <= t_max {
                    interp.primitive_with_extrapolation(t, true)?
                } else {
                    interp.primitive_with_extrapolation(t_max, true)?
                        + self.data[last] * (t - t_max)
                };
                Ok((1.0 - integral).max(0.0))
            }
        }
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        let (interp, last) = self.initialized_interp()?;
        let t_max = self.times[last];
        match self.trait_kind {
            CreditBootstrapTrait::SurvivalProbability => {
                if t <= t_max {
                    return Ok(-interp.derivative_with_extrapolation(t, true)?);
                }
                let s_max = self.data[last];
                let deriv = interp.derivative_with_extrapolation(t_max, true)?;
                let hazard_max = -deriv / s_max;
                Ok(s_max * hazard_max * (-hazard_max * (t - t_max)).exp())
            }
            CreditBootstrapTrait::HazardRate => {
                Ok(self.hazard_rate_impl(t)? * self.survival_probability_impl(t)?)
            }
            CreditBootstrapTrait::DefaultDensity => {
                if t <= t_max {
                    interp.value_with_extrapolation(t, true)
                } else {
                    Ok(self.data[last])
                }
            }
        }
    }

    fn hazard_rate_impl(&self, t: Time) -> Result<Rate> {
        match self.trait_kind {
            CreditBootstrapTrait::HazardRate => {
                let (interp, last) = self.initialized_interp()?;
                if t <= self.times[last] {
                    interp.value_with_extrapolation(t, true)
                } else {
                    Ok(self.data[last])
                }
            }
            CreditBootstrapTrait::SurvivalProbability | CreditBootstrapTrait::DefaultDensity => {
                let s = self.survival_probability_time(t, true)?;
                if s == 0.0 {
                    Ok(0.0)
                } else {
                    Ok(self.default_density_time(t, true)? / s)
                }
            }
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

impl<I: Interpolator + Clone + 'static> BootstrappableCurve for PiecewiseDefaultCurve<I> {
    type Target = dyn DefaultProbabilityTermStructure;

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
        self.active_len = dates.len();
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
        self.active_len = len;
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
