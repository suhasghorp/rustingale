//! Piecewise bootstrapped yield curves and spread yield curves matching
//! `ql/termstructures/yield/{bootstraptraits,piecewiseyieldcurve,spreadbootstraptraits,piecewisespreadyieldcurve}.hpp`
//! and `ql/termstructures/multicurve.{hpp,cpp}`.

use crate::bootstrap::{
    BootstrapHelper, BootstrapTraits, BootstrappableCurve, GlobalBootstrap, IterativeBootstrap,
    LocalBootstrap, MultiCurveBootstrap, MultiCurveBootstrapContributor, PreparedGlobalState,
};
use crate::termstructure::TermStructure;
use crate::yields::spreaded_curves::RelinkableYieldTermStructure;
use crate::yields::yield_term_structure::{JumpData, YieldTermStructure};
use rustingale_core::{
    Compounding, DiscountFactor, Natural, QlError, Quote, Rate, Real, Result, Size, Time,
    ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    BackwardFlat, ConvexMonotone, ConvexMonotoneInterpolation, Cubic, Extrapolator, ForwardFlat,
    Interpolation, Interpolator, Linear, LogCubic, LogLinear,
};
use rustingale_math::optimization::{EndCriteria, OptimizationMethod};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency};
use std::any::Any;
use std::sync::Arc;

const AVG_RATE: Real = 0.05;
const MAX_RATE: Real = 1.0;

/// Curve quantity bootstrapped at each pillar (`Discount`, `ZeroYield`, `ForwardRate`,
/// `SimpleZeroYield`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum YieldBootstrapTrait {
    /// Bootstrap discount factors $P(t_i)$.
    #[default]
    Discount,
    /// Bootstrap continuously compounded zero yields $z(t_i)$.
    ZeroYield,
    /// Bootstrap instantaneous continuous forward rates $f(t_i)$.
    ForwardRate,
    /// Bootstrap simply compounded zero yields $r(t_i)$ where $P(t) = 1 / (1 + r(t) t)$.
    SimpleZeroYield,
}

/// Polymorphic interpolator selection for yield curve construction.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum YieldInterpolatorKind {
    /// Log-linear interpolation.
    LogLinear(LogLinear),
    /// Piecewise linear interpolation.
    Linear(Linear),
    /// Cubic spline / local cubic interpolation.
    Cubic(Cubic),
    /// Log-cubic interpolation.
    LogCubic(LogCubic),
    /// Backward-flat step interpolation.
    BackwardFlat(BackwardFlat),
    /// Forward-flat step interpolation.
    ForwardFlat(ForwardFlat),
    /// Convex-monotone forward interpolation.
    ConvexMonotone(ConvexMonotone),
}

impl Default for YieldInterpolatorKind {
    fn default() -> Self {
        Self::LogLinear(LogLinear)
    }
}

impl Interpolator for YieldInterpolatorKind {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        match self {
            Self::LogLinear(i) => i.interpolate(x, y),
            Self::Linear(i) => i.interpolate(x, y),
            Self::Cubic(i) => i.interpolate(x, y),
            Self::LogCubic(i) => i.interpolate(x, y),
            Self::BackwardFlat(i) => i.interpolate(x, y),
            Self::ForwardFlat(i) => i.interpolate(x, y),
            Self::ConvexMonotone(i) => i.interpolate(x, y),
        }
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        match self {
            Self::LogLinear(i) => i.interpolate_without_update(x, y),
            Self::Linear(i) => i.interpolate_without_update(x, y),
            Self::Cubic(i) => i.interpolate_without_update(x, y),
            Self::LogCubic(i) => i.interpolate_without_update(x, y),
            Self::BackwardFlat(i) => i.interpolate_without_update(x, y),
            Self::ForwardFlat(i) => i.interpolate_without_update(x, y),
            Self::ConvexMonotone(i) => i.interpolate_without_update(x, y),
        }
    }

    fn is_global(&self) -> bool {
        match self {
            Self::LogLinear(i) => i.is_global(),
            Self::Linear(i) => i.is_global(),
            Self::Cubic(i) => i.is_global(),
            Self::LogCubic(i) => i.is_global(),
            Self::BackwardFlat(i) => i.is_global(),
            Self::ForwardFlat(i) => i.is_global(),
            Self::ConvexMonotone(i) => i.is_global(),
        }
    }

    fn required_points(&self) -> Size {
        match self {
            Self::LogLinear(i) => i.required_points(),
            Self::Linear(i) => i.required_points(),
            Self::Cubic(i) => i.required_points(),
            Self::LogCubic(i) => i.required_points(),
            Self::BackwardFlat(i) => i.required_points(),
            Self::ForwardFlat(i) => i.required_points(),
            Self::ConvexMonotone(i) => i.required_points(),
        }
    }
}

/// Bootstrap solver choice for [`PiecewiseYieldCurve`] and [`PiecewiseSpreadYieldCurve`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum YieldBootstrapSolver {
    /// Sequential 1-D root-finding bootstrapper ([`IterativeBootstrap`]).
    Iterative(IterativeBootstrap),
    /// Localized Levenberg-Marquardt bootstrapper ([`LocalBootstrap`]).
    Local(LocalBootstrap),
    /// Global simultaneous optimization bootstrapper ([`GlobalBootstrap`]).
    Global(GlobalBootstrap<dyn YieldTermStructure>),
}

impl Default for YieldBootstrapSolver {
    fn default() -> Self {
        Self::Iterative(IterativeBootstrap::default())
    }
}

/// Discount-factor bootstrap traits (`QuantLib::Discount`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DiscountTraits;

/// Zero-yield bootstrap traits (`QuantLib::ZeroYield`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroYieldTraits;

/// Instantaneous forward-rate bootstrap traits (`QuantLib::ForwardRate`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ForwardRateTraits;

/// Simple zero-yield bootstrap traits (`QuantLib::SimpleZeroYield`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SimpleZeroYieldTraits;

impl<C> BootstrapTraits<C> for DiscountTraits
where
    C: BootstrappableCurve + YieldTermStructure + ?Sized,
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
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok(data[i]);
        }
        if i == 1 {
            return Ok(1.0 / (1.0 + AVG_RATE * times[1]));
        }
        let r = -data[i - 1].ln() / times[i - 1];
        Ok((-r * times[i]).exp())
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        let g: Vec<Real> = times[1..].iter().map(|&t| -AVG_RATE * t).collect();
        Ok((Array::from_vec(g), false))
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
            let min_el = data.iter().copied().fold(Real::INFINITY, Real::min);
            return min_el / 2.0;
        }
        let dt = times[i] - times[i - 1];
        data[i - 1] * (-MAX_RATE * dt).exp()
    }

    fn max_value_after(
        &self,
        i: usize,
        curve: &C,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        let dt = times[i] - times[i - 1];
        data[i - 1] * (MAX_RATE * dt).exp()
    }

    fn update_guess(&self, data: &mut [Real], discount: Real, i: usize) {
        data[i] = discount;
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
            "discount factor ({x}) must be positive for log transform"
        );
        Ok(x.ln())
    }
}

impl<C> BootstrapTraits<C> for ZeroYieldTraits
where
    C: BootstrappableCurve + YieldTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_RATE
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
            return Ok(AVG_RATE);
        }
        let d = dates[i];
        Ok(curve
            .zero_rate(
                d,
                curve.day_counter(),
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )?
            .rate())
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        Ok((Array::from_elem(times.len() - 1, AVG_RATE), true))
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
            return if r < 0.0 { r * 2.0 } else { r / 2.0 };
        }
        -MAX_RATE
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
            return if r < 0.0 { r / 2.0 } else { r * 2.0 };
        }
        MAX_RATE
    }

    fn update_guess(&self, data: &mut [Real], rate: Real, i: usize) {
        data[i] = rate;
        if i == 1 {
            data[0] = rate;
        }
    }
}

impl<C> BootstrapTraits<C> for ForwardRateTraits
where
    C: BootstrappableCurve + YieldTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_RATE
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
            return Ok(AVG_RATE);
        }
        let d = dates[i];
        Ok(curve
            .forward_rate(
                d,
                d,
                curve.day_counter(),
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )?
            .rate())
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        Ok((Array::from_elem(times.len() - 1, AVG_RATE), true))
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
            return if r < 0.0 { r * 2.0 } else { r / 2.0 };
        }
        -MAX_RATE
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
            return if r < 0.0 { r / 2.0 } else { r * 2.0 };
        }
        MAX_RATE
    }

    fn update_guess(&self, data: &mut [Real], forward: Real, i: usize) {
        data[i] = forward;
        if i == 1 {
            data[0] = forward;
        }
    }
}

impl<C> BootstrapTraits<C> for SimpleZeroYieldTraits
where
    C: BootstrappableCurve + YieldTermStructure + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &C) -> Real {
        AVG_RATE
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
            return Ok(AVG_RATE);
        }
        let d = dates[i];
        Ok(curve
            .zero_rate(
                d,
                curve.day_counter(),
                Compounding::Simple,
                Frequency::Annual,
                true,
            )?
            .rate())
    }

    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let data = BootstrappableCurve::data(curve);
        let times = BootstrappableCurve::times(curve);
        if valid_data {
            return Ok((Array::from_slice(&data[1..]), true));
        }
        Ok((Array::from_elem(times.len() - 1, AVG_RATE), true))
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
        let result = if valid_data {
            let r = data.iter().copied().fold(Real::INFINITY, Real::min);
            if r < 0.0 { r * 2.0 } else { r / 2.0 }
        } else {
            -MAX_RATE
        };
        result.max(-1.0 / times[i] + 1e-8)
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
            return if r < 0.0 { r / 2.0 } else { r * 2.0 };
        }
        MAX_RATE
    }

    fn update_guess(&self, data: &mut [Real], rate: Real, i: usize) {
        data[i] = rate;
        if i == 1 {
            data[0] = rate;
        }
    }

    fn has_transform(&self) -> bool {
        true
    }

    fn transform_direct(&self, x: Real, i: usize, curve: &C) -> Real {
        let times = BootstrappableCurve::times(curve);
        x.exp() + (-1.0 / times[i] + 1e-8)
    }

    fn transform_inverse(&self, x: Real, i: usize, curve: &C) -> Result<Real> {
        let times = BootstrappableCurve::times(curve);
        let lb = -1.0 / times[i] + 1e-8;
        ql_require!(
            x > lb,
            "simple zero yield ({x}) must exceed lower bound ({lb})"
        );
        Ok((x - lb).ln())
    }
}

/// Evaluates `YieldBootstrapTrait` dynamically via the matching concrete traits.
fn dispatch_bootstrap<I: Interpolator + Clone + 'static>(
    curve: &mut PiecewiseYieldCurve<I>,
    trait_kind: YieldBootstrapTrait,
    helpers: &mut [Arc<dyn BootstrapHelper<dyn YieldTermStructure>>],
    solver: &YieldBootstrapSolver,
    valid_curve_guess: bool,
) -> Result<()> {
    match solver {
        YieldBootstrapSolver::Iterative(ib) => match trait_kind {
            YieldBootstrapTrait::Discount => {
                ib.bootstrap_with_initial(curve, &DiscountTraits, helpers, valid_curve_guess)
            }
            YieldBootstrapTrait::ZeroYield => {
                ib.bootstrap_with_initial(curve, &ZeroYieldTraits, helpers, valid_curve_guess)
            }
            YieldBootstrapTrait::ForwardRate => {
                ib.bootstrap_with_initial(curve, &ForwardRateTraits, helpers, valid_curve_guess)
            }
            YieldBootstrapTrait::SimpleZeroYield => {
                ib.bootstrap_with_initial(curve, &SimpleZeroYieldTraits, helpers, valid_curve_guess)
            }
        },
        YieldBootstrapSolver::Local(lb) => match trait_kind {
            YieldBootstrapTrait::Discount => lb.bootstrap(curve, &DiscountTraits, helpers),
            YieldBootstrapTrait::ZeroYield => lb.bootstrap(curve, &ZeroYieldTraits, helpers),
            YieldBootstrapTrait::ForwardRate => lb.bootstrap(curve, &ForwardRateTraits, helpers),
            YieldBootstrapTrait::SimpleZeroYield => {
                lb.bootstrap(curve, &SimpleZeroYieldTraits, helpers)
            }
        },
        YieldBootstrapSolver::Global(gb) => match trait_kind {
            YieldBootstrapTrait::Discount => gb.bootstrap(curve, &DiscountTraits, helpers),
            YieldBootstrapTrait::ZeroYield => gb.bootstrap(curve, &ZeroYieldTraits, helpers),
            YieldBootstrapTrait::ForwardRate => gb.bootstrap(curve, &ForwardRateTraits, helpers),
            YieldBootstrapTrait::SimpleZeroYield => {
                gb.bootstrap(curve, &SimpleZeroYieldTraits, helpers)
            }
        },
    }
}

fn check_convex_monotone<I: Interpolator + 'static>(interpolator: &I) -> Option<ConvexMonotone> {
    if let Some(cm) = (interpolator as &dyn Any).downcast_ref::<ConvexMonotone>() {
        return Some(*cm);
    }
    if let Some(YieldInterpolatorKind::ConvexMonotone(cm)) =
        (interpolator as &dyn Any).downcast_ref::<YieldInterpolatorKind>()
    {
        return Some(*cm);
    }
    None
}

/// Piecewise bootstrapped yield term structure (`QuantLib::PiecewiseYieldCurve`).
#[derive(Clone)]
pub struct PiecewiseYieldCurve<I: Interpolator + Clone + 'static = LogLinear> {
    header: crate::termstructure::TermStructureHeader,
    trait_kind: YieldBootstrapTrait,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    max_date: Date,
    max_time: Time,
    interpolation: Option<Interpolation>,
    cm_interpolation: Option<ConvexMonotoneInterpolation>,
    jumps: JumpData,
    accuracy: Real,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseYieldCurve<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseYieldCurve")
            .field("reference_date", &self.header.reference_date())
            .field("trait_kind", &self.trait_kind)
            .field("interpolator", &self.interpolator)
            .field("max_date", &self.max_date)
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> PiecewiseYieldCurve<I> {
    /// Bootstraps a `PiecewiseYieldCurve` with a fixed `reference_date`.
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
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        day_counter: DayCounter,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
        solver: YieldBootstrapSolver,
    ) -> Result<Self> {
        let header = crate::termstructure::TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        let jumps = JumpData::new(jumps, jump_dates, reference_date, header.day_counter())?;
        Self::build_with_header(
            header,
            jumps,
            &mut helpers,
            interpolator,
            trait_kind,
            &solver,
        )
    }

    /// Bootstraps a `PiecewiseYieldCurve` computing `reference_date` from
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
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        day_counter: DayCounter,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
        solver: YieldBootstrapSolver,
    ) -> Result<Self> {
        let header = crate::termstructure::TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let jumps = JumpData::new(jumps, jump_dates, ref_date, header.day_counter())?;
        Self::build_with_header(
            header,
            jumps,
            &mut helpers,
            interpolator,
            trait_kind,
            &solver,
        )
    }

    /// Creates a fast-path curve using [`IterativeBootstrap`] with a fixed `reference_date`.
    pub fn new(
        reference_date: Date,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        day_counter: DayCounter,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
    ) -> Result<Self> {
        Self::from_reference_date(
            reference_date,
            helpers,
            day_counter,
            Vec::new(),
            Vec::new(),
            interpolator,
            trait_kind,
            YieldBootstrapSolver::default(),
        )
    }

    fn build_with_header(
        header: crate::termstructure::TermStructureHeader,
        jumps: JumpData,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn YieldTermStructure>>],
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
        solver: &YieldBootstrapSolver,
    ) -> Result<Self> {
        let mut curve = Self::empty_with_header(header, jumps, interpolator, trait_kind);
        dispatch_bootstrap(&mut curve, trait_kind, helpers, solver, false)?;
        curve.cm_interpolation = None;
        Ok(curve)
    }

    pub(crate) fn empty_with_header(
        header: crate::termstructure::TermStructureHeader,
        jumps: JumpData,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
    ) -> Self {
        let ref_date = header.reference_date();
        Self {
            header,
            trait_kind,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: ref_date,
            max_time: 0.0,
            interpolation: None,
            cm_interpolation: None,
            jumps,
            accuracy: 1.0e-12,
        }
    }

    /// Re-bootstraps this curve on `helpers` using the current nodal data as an initial
    /// guess (falling back to a fresh bootstrap if the previous guess fails).
    pub fn rebootstrap_with_initial(
        &mut self,
        helpers: &mut [Arc<dyn BootstrapHelper<dyn YieldTermStructure>>],
        solver: &YieldBootstrapSolver,
    ) -> Result<()> {
        dispatch_bootstrap(self, self.trait_kind, helpers, solver, true)?;
        self.cm_interpolation = None;
        Ok(())
    }

    /// Overrides the bootstrap convergence accuracy (default `1e-12`).
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Returns the bootstrapped trait kind.
    #[inline]
    pub const fn trait_kind(&self) -> YieldBootstrapTrait {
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

    fn zero_yield_eval(&self, t: Time) -> Result<Rate> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("curve interpolation not initialized".into())
        })?;
        let last = self.times.len() - 1;
        let t_max = self.times[last];
        match self.trait_kind {
            YieldBootstrapTrait::ZeroYield | YieldBootstrapTrait::SimpleZeroYield => {
                if t <= t_max {
                    interp.value_with_extrapolation(t, true)
                } else {
                    let z_max = self.data[last];
                    let deriv = interp.derivative_with_extrapolation(t_max, true)?;
                    let inst_fwd_max = z_max + t_max * deriv;
                    Ok((z_max * t_max + inst_fwd_max * (t - t_max)) / t)
                }
            }
            YieldBootstrapTrait::ForwardRate => {
                if t == 0.0 {
                    return interp.value_with_extrapolation(0.0, true);
                }
                let integral = if t <= t_max {
                    interp.primitive_with_extrapolation(t, true)?
                } else {
                    interp.primitive_with_extrapolation(t_max, true)?
                        + self.data[last] * (t - t_max)
                };
                Ok(integral / t)
            }
            YieldBootstrapTrait::Discount => {
                if t == 0.0 {
                    let dt = 1e-4;
                    Ok(-self.discount_impl(dt)?.ln() / dt)
                } else {
                    Ok(-self.discount_impl(t)?.ln() / t)
                }
            }
        }
    }
}

impl<I: Interpolator + Clone + 'static> Extrapolator for PiecewiseYieldCurve<I> {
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

impl<I: Interpolator + Clone + 'static> TermStructure for PiecewiseYieldCurve<I> {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn max_time(&self) -> Time {
        self.max_time
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> YieldTermStructure for PiecewiseYieldCurve<I> {
    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        use rustingale_math::interpolations::{BackwardFlat, ForwardFlat};
        use std::any::TypeId;
        let i = TypeId::of::<I>();
        let flat = match self.trait_kind {
            YieldBootstrapTrait::Discount => i == TypeId::of::<LogLinear>(),
            YieldBootstrapTrait::ForwardRate => {
                i == TypeId::of::<BackwardFlat>() || i == TypeId::of::<ForwardFlat>()
            }
            _ => false,
        };
        flat.then(|| self.dates.clone())
    }

    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("curve interpolation not initialized".into())
        })?;
        match self.trait_kind {
            YieldBootstrapTrait::Discount => {
                let last = self.times.len() - 1;
                let t_max = self.times[last];
                if t <= t_max {
                    return interp.value_with_extrapolation(t, true);
                }
                let d_max = self.data[last];
                let deriv = interp.derivative_with_extrapolation(t_max, true)?;
                let inst_fwd_max = -deriv / d_max;
                Ok(d_max * (-inst_fwd_max * (t - t_max)).exp())
            }
            YieldBootstrapTrait::ZeroYield | YieldBootstrapTrait::ForwardRate => {
                if t == 0.0 {
                    return Ok(1.0);
                }
                let r = self.zero_yield_eval(t)?;
                Ok((-r * t).exp())
            }
            YieldBootstrapTrait::SimpleZeroYield => {
                if t == 0.0 {
                    return Ok(1.0);
                }
                let r = self.zero_yield_eval(t)?;
                Ok(1.0 / (1.0 + r * t))
            }
        }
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

impl<I: Interpolator + Clone + 'static> BootstrappableCurve for PiecewiseYieldCurve<I> {
    type Target = dyn YieldTermStructure;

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

    fn interpolator_data_size_adjustment(&self) -> Size {
        usize::from(check_convex_monotone(&self.interpolator).is_some())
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
        self.max_time = self.time_from_reference(max_date);
    }

    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()> {
        let x = self.times[..len].to_vec();
        let y = self.data[..len].to_vec();
        let interp = if use_linear_fallback {
            Linear.interpolate_without_update(x, y)?
        } else {
            self.interpolator.interpolate_without_update(x, y)?
        };
        self.cm_interpolation = None;
        self.interpolation = Some(interp);
        Ok(())
    }

    fn setup_local_interpolation(
        &mut self,
        len: usize,
        localisation: Size,
        final_size: Size,
    ) -> Result<()> {
        if let Some(cm) = check_convex_monotone(&self.interpolator) {
            let x = self.times[..len].to_vec();
            let y = self.data[..len].to_vec();
            let cm_interp = cm.local_interpolate(
                x,
                y,
                localisation,
                self.cm_interpolation.as_ref(),
                final_size,
            )?;
            self.interpolation = Some(cm_interp.clone().into_interpolation());
            self.cm_interpolation = Some(cm_interp);
            Ok(())
        } else {
            self.setup_prefix_interpolation(len, false)
        }
    }

    fn update_interpolation(&mut self) -> Result<()> {
        if let Some(ref mut cm) = self.cm_interpolation {
            let len = cm.x_values().len();
            cm.set_y_values(self.data[..len].to_vec())?;
            cm.update()?;
            self.interpolation = Some(cm.clone().into_interpolation());
            return Ok(());
        }
        let interp = self
            .interpolation
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("interpolation not initialized".into()))?;
        let len = interp.x_values().len();
        interp.set_y_values(self.data[..len].to_vec())?;
        interp.update()
    }
}

/// Piecewise bootstrapped multiplicative-spread yield curve
/// (`QuantLib::PiecewiseSpreadYieldCurve<Discount, I, Bootstrap>`).
#[derive(Clone)]
pub struct PiecewiseSpreadYieldCurve<I: Interpolator + Clone + 'static = LogLinear> {
    base_curve: Arc<dyn YieldTermStructure>,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    max_date: Date,
    max_time: Time,
    interpolation: Option<Interpolation>,
    extrapolate: bool,
    accuracy: Real,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseSpreadYieldCurve<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseSpreadYieldCurve")
            .field("reference_date", &self.base_curve.reference_date())
            .field("interpolator", &self.interpolator)
            .field("max_date", &self.max_date())
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> PiecewiseSpreadYieldCurve<I> {
    /// Bootstraps a `PiecewiseSpreadYieldCurve` on top of `base_curve`.
    pub fn new(
        base_curve: Arc<dyn YieldTermStructure>,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        interpolator: I,
        solver: YieldBootstrapSolver,
    ) -> Result<Self> {
        let ref_date = base_curve.reference_date();
        let mut curve = Self {
            base_curve,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: ref_date,
            max_time: 0.0,
            interpolation: None,
            extrapolate: false,
            accuracy: 1.0e-12,
        };
        match solver {
            YieldBootstrapSolver::Iterative(ib) => {
                ib.bootstrap(&mut curve, &DiscountTraits, &mut helpers)?;
            }
            YieldBootstrapSolver::Local(lb) => {
                lb.bootstrap(&mut curve, &DiscountTraits, &mut helpers)?;
            }
            YieldBootstrapSolver::Global(gb) => {
                gb.bootstrap(&mut curve, &DiscountTraits, &mut helpers)?;
            }
        }
        Ok(curve)
    }

    /// Returns a reference to the underlying base curve.
    #[inline]
    pub fn base_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.base_curve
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

    /// Returns the bootstrapped spread discount factors.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.data
    }

    /// Returns `(date, spread_df)` pairs.
    pub fn nodes(&self) -> Vec<(Date, Real)> {
        self.dates
            .iter()
            .copied()
            .zip(self.data.iter().copied())
            .collect()
    }

    fn calc_spread(&self, t: Time) -> Result<DiscountFactor> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("spread interpolation not initialized".into())
        })?;
        let last = self.times.len() - 1;
        let t_max = self.times[last];
        if t <= t_max {
            return interp.value_with_extrapolation(t, true);
        }
        let d_max = self.data[last];
        let deriv = interp.derivative_with_extrapolation(t_max, true)?;
        let inst_fwd_max = -deriv / d_max;
        Ok(d_max * (-inst_fwd_max * (t - t_max)).exp())
    }
}

impl<I: Interpolator + Clone + 'static> Extrapolator for PiecewiseSpreadYieldCurve<I> {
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

impl<I: Interpolator + Clone + 'static> TermStructure for PiecewiseSpreadYieldCurve<I> {
    fn day_counter(&self) -> &DayCounter {
        self.base_curve.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_curve.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_curve.max_date().min(self.max_date)
    }

    fn calendar(&self) -> &Calendar {
        self.base_curve.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.base_curve.settlement_days()
    }
}

impl<I: Interpolator + Clone + 'static> YieldTermStructure for PiecewiseSpreadYieldCurve<I> {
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

impl<I: Interpolator + Clone + 'static> BootstrappableCurve for PiecewiseSpreadYieldCurve<I> {
    type Target = dyn YieldTermStructure;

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
        self.max_time = self.time_from_reference(max_date);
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

/// Deferred specification of a [`PiecewiseYieldCurve`] for joint calibration via [`MultiCurve`].
pub struct MultiCurveBootstrappedSpec<I: Interpolator + Clone + 'static = LogLinear> {
    curve: PiecewiseYieldCurve<I>,
    helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    bootstrap: GlobalBootstrap<dyn YieldTermStructure>,
}

impl<I: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for MultiCurveBootstrappedSpec<I>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiCurveBootstrappedSpec")
            .field("curve", &self.curve)
            .field("helpers_len", &self.helpers.len())
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> MultiCurveBootstrappedSpec<I> {
    /// Creates a deferred bootstrapped curve spec with a fixed `reference_date`.
    pub fn from_reference_date(
        reference_date: Date,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        day_counter: DayCounter,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
        bootstrap: GlobalBootstrap<dyn YieldTermStructure>,
    ) -> Self {
        let header = crate::termstructure::TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        Self {
            curve: PiecewiseYieldCurve::empty_with_header(
                header,
                JumpData::default(),
                interpolator,
                trait_kind,
            ),
            helpers,
            bootstrap,
        }
    }

    /// Creates a deferred bootstrapped curve spec with `(eval_date, settlement_days, calendar)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
        day_counter: DayCounter,
        interpolator: I,
        trait_kind: YieldBootstrapTrait,
        bootstrap: GlobalBootstrap<dyn YieldTermStructure>,
    ) -> Result<Self> {
        let header = crate::termstructure::TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self {
            curve: PiecewiseYieldCurve::empty_with_header(
                header,
                JumpData::default(),
                interpolator,
                trait_kind,
            ),
            helpers,
            bootstrap,
        })
    }
}

struct YieldCurveContributor<I: Interpolator + Clone + 'static> {
    curve: PiecewiseYieldCurve<I>,
    helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    bootstrap: GlobalBootstrap<dyn YieldTermStructure>,
    internal_handle: Arc<RelinkableYieldTermStructure>,
    prepared: Option<PreparedGlobalState<dyn YieldTermStructure>>,
}

impl<I: Interpolator + Clone + 'static> YieldCurveContributor<I> {
    fn publish(&self) {
        let mut snapshot = self.curve.clone();
        snapshot.enable_extrapolation();
        self.internal_handle.link_to(Arc::new(snapshot));
    }
}

impl<I: Interpolator + Clone + 'static> MultiCurveBootstrapContributor
    for YieldCurveContributor<I>
{
    fn setup_cost_function(&mut self) -> Result<Array> {
        let state = match self.curve.trait_kind {
            YieldBootstrapTrait::Discount => self.bootstrap.setup_cost_function(
                &mut self.curve,
                &DiscountTraits,
                &self.helpers,
            )?,
            YieldBootstrapTrait::ZeroYield => self.bootstrap.setup_cost_function(
                &mut self.curve,
                &ZeroYieldTraits,
                &self.helpers,
            )?,
            YieldBootstrapTrait::ForwardRate => self.bootstrap.setup_cost_function(
                &mut self.curve,
                &ForwardRateTraits,
                &self.helpers,
            )?,
            YieldBootstrapTrait::SimpleZeroYield => self.bootstrap.setup_cost_function(
                &mut self.curve,
                &SimpleZeroYieldTraits,
                &self.helpers,
            )?,
        };
        self.prepared = Some(state.clone_for_eval());
        self.publish();
        Ok(state.initial_guess)
    }

    fn set_cost_function_argument(&mut self, v: &Array) -> Result<()> {
        match self.curve.trait_kind {
            YieldBootstrapTrait::Discount => {
                self.bootstrap
                    .set_cost_function_argument(&mut self.curve, &DiscountTraits, v)?;
            }
            YieldBootstrapTrait::ZeroYield => {
                self.bootstrap
                    .set_cost_function_argument(&mut self.curve, &ZeroYieldTraits, v)?;
            }
            YieldBootstrapTrait::ForwardRate => {
                self.bootstrap.set_cost_function_argument(
                    &mut self.curve,
                    &ForwardRateTraits,
                    v,
                )?;
            }
            YieldBootstrapTrait::SimpleZeroYield => {
                self.bootstrap.set_cost_function_argument(
                    &mut self.curve,
                    &SimpleZeroYieldTraits,
                    v,
                )?;
            }
        }
        self.publish();
        Ok(())
    }

    fn evaluate_cost_function(&self) -> Result<Array> {
        let state = self.prepared.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("multicurve contributor not initialized".into())
        })?;
        self.bootstrap.evaluate_cost_function(&self.curve, state)
    }
}

impl<TS: ?Sized> PreparedGlobalState<TS> {
    fn clone_for_eval(&self) -> Self {
        Self {
            initial_guess: self.initial_guess.clone(),
            alive_instruments: self.alive_instruments.clone(),
            alive_weights: self.alive_weights.clone(),
        }
    }
}

/// Manager for jointly bootstrapping curves with cyclic dependencies
/// (`QuantLib::MultiCurve`).
pub struct MultiCurve {
    bootstrapper: MultiCurveBootstrap,
    contributors: Vec<Box<dyn MultiCurveBootstrapContributor>>,
    handles: Vec<Arc<RelinkableYieldTermStructure>>,
}

impl std::fmt::Debug for MultiCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiCurve")
            .field("n_contributors", &self.contributors.len())
            .field("n_handles", &self.handles.len())
            .finish_non_exhaustive()
    }
}

impl MultiCurve {
    /// Creates a `MultiCurve` joint bootstrapper with target `accuracy`.
    pub fn with_accuracy(accuracy: Real) -> Result<Self> {
        Ok(Self {
            bootstrapper: MultiCurveBootstrap::with_accuracy(accuracy)?,
            contributors: Vec::new(),
            handles: Vec::new(),
        })
    }

    /// Creates a `MultiCurve` with custom optimizer and end criteria.
    pub fn new(optimizer: Box<dyn OptimizationMethod>, end_criteria: EndCriteria) -> Self {
        Self {
            bootstrapper: MultiCurveBootstrap::new(optimizer, end_criteria),
            contributors: Vec::new(),
            handles: Vec::new(),
        }
    }

    /// Registers a bootstrapped curve specification with its internal relinkable handle.
    pub fn add_bootstrapped_curve<I: Interpolator + Clone + 'static>(
        &mut self,
        internal_handle: Arc<RelinkableYieldTermStructure>,
        spec: MultiCurveBootstrappedSpec<I>,
    ) -> Result<Arc<RelinkableYieldTermStructure>> {
        ql_require!(
            !internal_handle.is_linked(),
            "internal handle must be empty; was the curve added already?"
        );
        self.contributors.push(Box::new(YieldCurveContributor {
            curve: spec.curve,
            helpers: spec.helpers,
            bootstrap: spec.bootstrap,
            internal_handle: Arc::clone(&internal_handle),
            prepared: None,
        }));
        self.handles.push(Arc::clone(&internal_handle));
        Ok(internal_handle)
    }

    /// Registers a non-bootstrapped derived curve (such as [`ZeroSpreadedTermStructure`](super::spreaded_curves::ZeroSpreadedTermStructure))
    /// with its internal relinkable handle.
    pub fn add_non_bootstrapped_curve(
        &mut self,
        internal_handle: Arc<RelinkableYieldTermStructure>,
        curve: Arc<dyn YieldTermStructure>,
    ) -> Result<Arc<RelinkableYieldTermStructure>> {
        ql_require!(
            !internal_handle.is_linked(),
            "internal handle must be empty; was the curve added already?"
        );
        internal_handle.link_to(curve);
        self.handles.push(Arc::clone(&internal_handle));
        Ok(internal_handle)
    }

    /// Jointly optimizes all registered bootstrapped curves and leaves every handle
    /// linked to its converged curve snapshot.
    pub fn solve(&mut self) -> Result<()> {
        self.bootstrapper.run(&mut self.contributors)
    }
}
