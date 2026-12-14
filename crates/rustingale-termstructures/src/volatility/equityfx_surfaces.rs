//! Equity/FX variance curves, surfaces, delta volatility surfaces, piecewise variance
//! surfaces, and implied volatility structures matching `ql/termstructures/volatility/equityfx/`
//! and `ql/experimental/volatility/extendedblackvariancesurface.{hpp,cpp}`.

use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::black_vol_term_structure::{
    BlackVarianceTermStructure, BlackVolSmileSection, BlackVolTermStructure,
    BlackVolatilityTermStructure, black_variance_vol_impl, black_volatility_variance_impl,
};
use crate::volatility::smile_section::{FlatSmileSection, SmileSection};
use crate::volatility::smiles::{InterpolatedSmileSection, sabr_volatility};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use crate::yields::YieldTermStructure;
use rustingale_core::{
    DiscountFactor, OptionType, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Quote, Rate, Real,
    Result, Size, Time, Volatility, close, close_enough, ql_require,
};
use rustingale_math::distributions::{CumulativeNormalDistribution, InverseCumulativeNormal};
use rustingale_math::interpolations::{
    Bilinear, BoundaryCondition, Cubic, DerivativeApprox, Extrapolator, Interpolation,
    Interpolation2D, Interpolator, Interpolator2D, Linear,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::solvers1d::Brent;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

// ---------------------------------------------------------------------------
// BlackVolTimeExtrapolation
// ---------------------------------------------------------------------------

/// Time-extrapolation policy for Black volatility term structures
/// (`QuantLib::BlackVolTimeExtrapolation::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BlackVolTimeExtrapolation {
    /// Flat extrapolation of the latest available volatility.
    #[default]
    FlatVolatility,
    /// Delegate extrapolation to the underlying curve or surface interpolator.
    UseInterpolator,
    /// Linear extrapolation of total variance from the last two available nodes.
    LinearVariance,
}

impl BlackVolTimeExtrapolation {
    fn linear_extrapolation(t: Time, t1: Time, t2: Time, v1: Real, v2: Real) -> Result<Real> {
        ql_require!(t > 0.0, "t must be greater than 0.0");
        ql_require!(t > t2, "t must be greater than times[last]");
        ql_require!(t2 > t1, "times must be sorted");
        ql_require!(v2 >= v1, "variances must be non-decreasing");
        Ok(v1 + (t - t1) * (v2 - v1) / (t2 - t1))
    }

    /// Extrapolates total variance of a 1-D variance curve beyond `times.last()`.
    pub fn extrapolated_variance_curve<F>(
        self,
        t: Time,
        times: &[Time],
        variance_curve: F,
    ) -> Result<Real>
    where
        F: Fn(Time) -> Result<Real>,
    {
        match self {
            Self::FlatVolatility => {
                let last_t = *times
                    .last()
                    .ok_or_else(|| QlError::MissingData("empty times grid".into()))?;
                Ok(variance_curve(last_t)?.max(0.0) / last_t * t)
            }
            Self::UseInterpolator => Ok(variance_curve(t)?.max(0.0)),
            Self::LinearVariance => {
                let n = times.len();
                ql_require!(
                    n >= 2,
                    "at least two times required for volatility extrapolation"
                );
                let (t1, t2) = (times[n - 2], times[n - 1]);
                let var1 = variance_curve(t1)?;
                let var2 = variance_curve(t2)?;
                Self::linear_extrapolation(t, t1, t2, var1, var2)
            }
        }
    }

    /// Extrapolates total variance of a 2-D variance surface beyond `times.last()`.
    pub fn extrapolated_variance_surface<F>(
        self,
        t: Time,
        strike: Real,
        times: &[Time],
        variance_surface: F,
    ) -> Result<Real>
    where
        F: Fn(Time, Real) -> Result<Real>,
    {
        match self {
            Self::FlatVolatility => {
                let last_t = *times
                    .last()
                    .ok_or_else(|| QlError::MissingData("empty times grid".into()))?;
                Ok(variance_surface(last_t, strike)?.max(0.0) / last_t * t)
            }
            Self::UseInterpolator => Ok(variance_surface(t, strike)?.max(0.0)),
            Self::LinearVariance => {
                let n = times.len();
                ql_require!(
                    n >= 2,
                    "at least two times required for volatility extrapolation"
                );
                let (t1, t2) = (times[n - 2], times[n - 1]);
                let var1 = variance_surface(t1, strike)?;
                let var2 = variance_surface(t2, strike)?;
                Self::linear_extrapolation(t, t1, t2, var1, var2)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BlackVarianceCurve
// ---------------------------------------------------------------------------

/// Black volatility curve modelled as a variance curve (`QuantLib::BlackVarianceCurve`).
#[derive(Debug, Clone)]
pub struct BlackVarianceCurve {
    header: TermStructureHeader,
    max_date: Date,
    times: Vec<Time>,
    variances: Vec<Real>,
    variance_curve: Interpolation,
    time_extrapolation: BlackVolTimeExtrapolation,
}

impl BlackVarianceCurve {
    /// Creates a `BlackVarianceCurve` with default [`Linear`] variance interpolation.
    pub fn new(
        reference_date: Date,
        dates: &[Date],
        black_vol_curve: &[Volatility],
        day_counter: DayCounter,
        force_monotone_variance: bool,
        time_extrapolation: BlackVolTimeExtrapolation,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "at least one date required");
        ql_require!(
            dates.len() == black_vol_curve.len(),
            "mismatch between date vector and black vol vector"
        );
        ql_require!(
            dates[0] > reference_date,
            "cannot have dates[0] <= referenceDate"
        );

        let n = dates.len();
        let mut times = vec![0.0; n + 1];
        let mut variances = vec![0.0; n + 1];

        for j in 1..=n {
            times[j] = day_counter.year_fraction(reference_date, dates[j - 1]);
            ql_require!(times[j] > times[j - 1], "dates must be sorted unique!");
            variances[j] = times[j] * black_vol_curve[j - 1] * black_vol_curve[j - 1];
            ql_require!(
                variances[j] >= variances[j - 1] || !force_monotone_variance,
                "variance must be non-decreasing"
            );
        }

        let variance_curve = Linear.interpolate(times.clone(), variances.clone())?;
        Ok(Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            max_date: dates[n - 1],
            times,
            variances,
            variance_curve,
            time_extrapolation,
        })
    }

    /// Replaces the 1-D variance interpolator (defaults to [`Linear`]).
    pub fn set_interpolation(&mut self, interpolator: &impl Interpolator) -> Result<()> {
        self.variance_curve =
            interpolator.interpolate(self.times.clone(), self.variances.clone())?;
        Ok(())
    }

    /// Returns the maximum date of the curve.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }
}

impl_term_structure_boilerplate!(BlackVarianceCurve);

impl VolatilityTermStructure for BlackVarianceCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for BlackVarianceCurve {
    fn black_variance_impl(&self, t: Time, _strike: Real) -> Result<Real> {
        let last_t = self.times[self.times.len() - 1];
        if t <= last_t {
            Ok(self
                .variance_curve
                .value_with_extrapolation(t, true)?
                .max(0.0))
        } else {
            self.time_extrapolation
                .extrapolated_variance_curve(t, &self.times, |tau| {
                    self.variance_curve.value_with_extrapolation(tau, true)
                })
        }
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
}

impl BlackVarianceTermStructure for BlackVarianceCurve {}

// ---------------------------------------------------------------------------
// BlackVarianceSurface & ExtendedBlackVarianceSurface
// ---------------------------------------------------------------------------

/// Strike-dimension extrapolation policy for variance surfaces
/// (`BlackVarianceSurface::Extrapolation` / `ExtendedBlackVarianceSurface::Extrapolation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BlackVarianceSurfaceExtrapolation {
    /// Clamp out-of-range strikes to `min_strike()` / `max_strike()`.
    ConstantExtrapolation,
    /// Delegate extrapolation to the underlying 2-D interpolator.
    #[default]
    InterpolatorDefaultExtrapolation,
}

/// Black volatility surface modelled as a variance surface (`QuantLib::BlackVarianceSurface`).
#[derive(Debug, Clone)]
pub struct BlackVarianceSurface {
    header: TermStructureHeader,
    max_date: Date,
    strikes: Vec<Real>,
    times: Vec<Time>,
    variances: Matrix,
    variance_surface: Interpolation2D,
    lower_extrapolation: BlackVarianceSurfaceExtrapolation,
    upper_extrapolation: BlackVarianceSurfaceExtrapolation,
}

impl BlackVarianceSurface {
    /// Creates a `BlackVarianceSurface` with default [`Bilinear`] 2-D interpolation.
    ///
    /// `black_vol_matrix` has `strikes.len()` rows and `dates.len()` columns.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        dates: &[Date],
        strikes: Vec<Real>,
        black_vol_matrix: &Matrix,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "at least one date required");
        ql_require!(!strikes.is_empty(), "at least one strike required");
        ql_require!(
            dates.len() == black_vol_matrix.columns(),
            "mismatch between date vector and vol matrix columns"
        );
        ql_require!(
            strikes.len() == black_vol_matrix.rows(),
            "mismatch between money-strike vector and vol matrix rows"
        );
        ql_require!(
            dates[0] >= reference_date,
            "cannot have dates[0] < referenceDate"
        );

        let n_dates = dates.len();
        let n_strikes = strikes.len();
        let mut times = vec![0.0; n_dates + 1];
        let mut variances = Matrix::zeros(n_strikes, n_dates + 1);

        for j in 1..=n_dates {
            times[j] = day_counter.year_fraction(reference_date, dates[j - 1]);
            ql_require!(times[j] > times[j - 1], "dates must be sorted unique!");
            for i in 0..n_strikes {
                let vol = black_vol_matrix[(i, j - 1)];
                variances[(i, j)] = times[j] * vol * vol;
            }
        }

        let variance_surface =
            Bilinear.interpolate(times.clone(), strikes.clone(), variances.clone())?;

        Ok(Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            max_date: dates[n_dates - 1],
            strikes,
            times,
            variances,
            variance_surface,
            lower_extrapolation,
            upper_extrapolation,
        })
    }

    /// Replaces the 2-D variance interpolator (defaults to [`Bilinear`]).
    pub fn set_interpolation(&mut self, interpolator: &impl Interpolator2D) -> Result<()> {
        self.variance_surface = interpolator.interpolate(
            self.times.clone(),
            self.strikes.clone(),
            self.variances.clone(),
        )?;
        Ok(())
    }

    /// Returns the maximum date of the surface.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }
}

impl_term_structure_boilerplate!(BlackVarianceSurface);

impl VolatilityTermStructure for BlackVarianceSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        self.strikes[0]
    }

    fn max_strike(&self) -> Rate {
        self.strikes[self.strikes.len() - 1]
    }
}

impl BlackVolTermStructure for BlackVarianceSurface {
    fn black_variance_impl(&self, t: Time, mut strike: Real) -> Result<Real> {
        if t == 0.0 {
            return Ok(0.0);
        }
        if strike < self.strikes[0]
            && self.lower_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
        {
            strike = self.strikes[0];
        }
        let last_strike = self.strikes[self.strikes.len() - 1];
        if strike > last_strike
            && self.upper_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
        {
            strike = last_strike;
        }
        let last_t = self.times[self.times.len() - 1];
        if t <= last_t {
            self.variance_surface
                .value_with_extrapolation(t, strike, true)
        } else {
            Ok(self
                .variance_surface
                .value_with_extrapolation(last_t, strike, true)?
                * t
                / last_t)
        }
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
}

impl BlackVarianceTermStructure for BlackVarianceSurface {}

type RebuildInterp2DFn =
    Arc<dyn Fn(Vec<Real>, Vec<Real>, Matrix) -> Result<Interpolation2D> + Send + Sync>;

#[derive(Debug, Clone)]
struct ExtendedSurfaceCache {
    snapshot: Vec<u64>,
    surface: Interpolation2D,
}

/// Quote-backed Black volatility surface modelled as a variance surface
/// (`QuantLib::ExtendedBlackVarianceSurface`).
#[derive(Clone)]
pub struct ExtendedBlackVarianceSurface {
    header: TermStructureHeader,
    max_date: Date,
    volatilities: Vec<Arc<dyn Quote>>,
    strikes: Vec<Real>,
    times: Vec<Time>,
    lower_extrapolation: BlackVarianceSurfaceExtrapolation,
    upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    rebuild: RebuildInterp2DFn,
    cache: Arc<RwLock<ExtendedSurfaceCache>>,
}

impl std::fmt::Debug for ExtendedBlackVarianceSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtendedBlackVarianceSurface")
            .field("reference_date", &self.header.reference_date())
            .field("max_date", &self.max_date)
            .field("strikes", &self.strikes)
            .finish_non_exhaustive()
    }
}

impl ExtendedBlackVarianceSurface {
    /// Creates an `ExtendedBlackVarianceSurface` with default [`Bilinear`] interpolation.
    ///
    /// `volatilities` is indexed row-major by `(strike_idx * dates.len() + date_idx)`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        dates: &[Date],
        strikes: Vec<Real>,
        volatilities: Vec<Arc<dyn Quote>>,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "at least one date required");
        ql_require!(!strikes.is_empty(), "at least one strike required");
        ql_require!(
            dates.len() * strikes.len() == volatilities.len(),
            "size mismatch between date vector and vol matrix columns and/or between money-strike vector and vol matrix rows"
        );
        ql_require!(
            dates[0] > reference_date,
            "cannot have dates_[0] <= referenceDate_"
        );

        let n_dates = dates.len();
        let mut times = vec![0.0; n_dates + 1];
        for j in 1..=n_dates {
            times[j] = day_counter.year_fraction(reference_date, dates[j - 1]);
            ql_require!(times[j] > times[j - 1], "dates must be sorted unique");
        }

        let rebuild: RebuildInterp2DFn = Arc::new(|x, y, z| Bilinear.interpolate(x, y, z));
        let (_, variances) = Self::compute_variances(&times, &strikes, &volatilities)?;
        let snapshot = Self::current_snapshot_slice(&volatilities)?;
        let surface = rebuild(times.clone(), strikes.clone(), variances)?;

        Ok(Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            max_date: dates[n_dates - 1],
            volatilities,
            strikes,
            times,
            lower_extrapolation,
            upper_extrapolation,
            rebuild,
            cache: Arc::new(RwLock::new(ExtendedSurfaceCache { snapshot, surface })),
        })
    }

    /// Replaces the 2-D variance interpolator (defaults to [`Bilinear`]).
    pub fn set_interpolation<I>(&mut self, interpolator: &I) -> Result<()>
    where
        I: Interpolator2D + Clone + 'static,
    {
        let c = interpolator.clone();
        self.rebuild = Arc::new(move |x, y, z| c.interpolate(x, y, z));
        let (snapshot, variances) =
            Self::compute_variances(&self.times, &self.strikes, &self.volatilities)?;
        let surface = (self.rebuild)(self.times.clone(), self.strikes.clone(), variances)?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = ExtendedSurfaceCache { snapshot, surface };
        Ok(())
    }

    /// Returns the maximum date of the surface.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    fn compute_variances(
        times: &[Time],
        strikes: &[Real],
        volatilities: &[Arc<dyn Quote>],
    ) -> Result<(Vec<u64>, Matrix)> {
        let n_dates = times.len() - 1;
        let n_strikes = strikes.len();
        let mut snapshot = Vec::with_capacity(volatilities.len());
        for q in volatilities {
            snapshot.push(q.value()?.to_bits());
        }

        let mut variances = Matrix::zeros(n_strikes, times.len());
        for j in 1..times.len() {
            for i in 0..n_strikes {
                let sigma = volatilities[i * n_dates + j - 1].value()?;
                let var = times[j] * sigma * sigma;
                ql_require!(
                    var >= variances[(i, j - 1)],
                    "variance must be non-decreasing"
                );
                variances[(i, j)] = var;
            }
        }
        Ok((snapshot, variances))
    }

    fn current_snapshot_slice(volatilities: &[Arc<dyn Quote>]) -> Result<Vec<u64>> {
        let mut snap = Vec::with_capacity(volatilities.len());
        for q in volatilities {
            snap.push(q.value()?.to_bits());
        }
        Ok(snap)
    }

    fn eval_with_cache(&self, t: Time, strike: Real) -> Result<Real> {
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
            if guard.snapshot.len() == self.volatilities.len() {
                let mut same = true;
                for (&cached, q) in guard.snapshot.iter().zip(&self.volatilities) {
                    if q.value()?.to_bits() != cached {
                        same = false;
                        break;
                    }
                }
                if same {
                    return self.eval_surface(&guard.surface, t, strike);
                }
            }
        }
        let (new_snap, variances) =
            Self::compute_variances(&self.times, &self.strikes, &self.volatilities)?;
        let surface = (self.rebuild)(self.times.clone(), self.strikes.clone(), variances)?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = ExtendedSurfaceCache {
            snapshot: new_snap,
            surface,
        };
        self.eval_surface(&guard.surface, t, strike)
    }

    fn eval_surface(&self, surface: &Interpolation2D, t: Time, mut strike: Real) -> Result<Real> {
        if strike < self.strikes[0]
            && self.lower_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
        {
            strike = self.strikes[0];
        }
        let last_strike = self.strikes[self.strikes.len() - 1];
        if strike > last_strike
            && self.upper_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
        {
            strike = last_strike;
        }
        let last_t = self.times[self.times.len() - 1];
        if t <= last_t {
            surface.value_with_extrapolation(t, strike, true)
        } else {
            Ok(surface.value_with_extrapolation(last_t, strike, true)? * t / last_t)
        }
    }
}

impl_term_structure_boilerplate!(ExtendedBlackVarianceSurface);

impl VolatilityTermStructure for ExtendedBlackVarianceSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        self.strikes[0]
    }

    fn max_strike(&self) -> Rate {
        self.strikes[self.strikes.len() - 1]
    }
}

impl BlackVolTermStructure for ExtendedBlackVarianceSurface {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        if t == 0.0 {
            return Ok(0.0);
        }
        self.eval_with_cache(t, strike)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
}

impl BlackVarianceTermStructure for ExtendedBlackVarianceSurface {}

// ---------------------------------------------------------------------------
// ImpliedVolTermStructure
// ---------------------------------------------------------------------------

/// Forward-starting implied volatility term structure at a future reference date
/// (`QuantLib::ImpliedVolTermStructure`).
#[derive(Clone)]
pub struct ImpliedVolTermStructure {
    orig_ts: Arc<dyn BlackVolTermStructure>,
    reference_date: Date,
    extrapolate: bool,
}

impl std::fmt::Debug for ImpliedVolTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImpliedVolTermStructure")
            .field("reference_date", &self.reference_date)
            .finish_non_exhaustive()
    }
}

impl ImpliedVolTermStructure {
    /// Creates an `ImpliedVolTermStructure` anchored at `reference_date`.
    pub fn new(orig_ts: Arc<dyn BlackVolTermStructure>, reference_date: Date) -> Self {
        Self {
            orig_ts,
            reference_date,
            extrapolate: false,
        }
    }
}

impl Extrapolator for ImpliedVolTermStructure {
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

impl TermStructure for ImpliedVolTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.orig_ts.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        self.orig_ts.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.orig_ts.calendar()
    }
}

impl VolatilityTermStructure for ImpliedVolTermStructure {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.orig_ts.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.orig_ts.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.orig_ts.max_strike()
    }
}

impl BlackVolTermStructure for ImpliedVolTermStructure {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        let time_shift = self
            .day_counter()
            .year_fraction(self.orig_ts.reference_date(), self.reference_date);
        self.orig_ts
            .black_forward_variance_time(time_shift, time_shift + t, strike, true)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
}

impl BlackVarianceTermStructure for ImpliedVolTermStructure {}

// ---------------------------------------------------------------------------
// DeltaType, AtmType, BlackDeltaCalculator & BlackVolatilitySurfaceDelta
// ---------------------------------------------------------------------------

/// FX/Black option delta quotation convention (`QuantLib::DeltaVolQuote::DeltaType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DeltaType {
    /// Spot delta (standard Black-Scholes discounted delta).
    #[default]
    Spot,
    /// Forward (undiscounted) delta.
    Fwd,
    /// Premium-adjusted spot delta.
    PaSpot,
    /// Premium-adjusted forward delta.
    PaFwd,
}

/// ATM strike convention (`QuantLib::DeltaVolQuote::AtmType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AtmType {
    /// Not an ATM quote.
    AtmNull,
    /// Strike equals spot: $K = S_0$.
    AtmSpot,
    /// Strike equals forward: $K = F$.
    AtmFwd,
    /// Strike where call delta equals minus put delta (delta-neutral straddle).
    #[default]
    AtmDeltaNeutral,
    /// Strike maximizing vega.
    AtmVegaMax,
    /// Strike maximizing gamma.
    AtmGammaMax,
    /// Strike where call delta equals 0.50 (forward delta only).
    AtmPutCall50,
}

/// Black-Scholes FX delta/strike converter (`QuantLib::BlackDeltaCalculator`).
#[derive(Debug, Clone, Copy)]
pub struct BlackDeltaCalculator {
    dt: DeltaType,
    ot: OptionType,
    f_discount: DiscountFactor,
    std_dev: Real,
    spot: Real,
    forward: Real,
    phi: Real,
    f_exp_pos: Real,
    f_exp_neg: Real,
}

impl BlackDeltaCalculator {
    /// Creates a `BlackDeltaCalculator` for option type `ot`, delta convention `dt`,
    /// `spot`, domestic/foreign discount factors, and total `std_dev = vol * sqrt(t)`.
    pub fn new(
        ot: OptionType,
        dt: DeltaType,
        spot: Real,
        d_discount: DiscountFactor,
        f_discount: DiscountFactor,
        std_dev: Real,
    ) -> Result<Self> {
        ql_require!(
            spot > 0.0,
            "positive spot value required: {spot} not allowed"
        );
        ql_require!(
            d_discount > 0.0,
            "positive domestic discount factor required: {d_discount} not allowed"
        );
        ql_require!(
            f_discount > 0.0,
            "positive foreign discount factor required: {f_discount} not allowed"
        );
        ql_require!(
            std_dev >= 0.0,
            "non-negative standard deviation required: {std_dev} not allowed"
        );
        let forward = spot * f_discount / d_discount;
        let f_exp_pos = forward * (0.5 * std_dev * std_dev).exp();
        let f_exp_neg = forward * (-0.5 * std_dev * std_dev).exp();
        Ok(Self {
            dt,
            ot,
            f_discount,
            std_dev,
            spot,
            forward,
            phi: ot.sign(),
            f_exp_pos,
            f_exp_neg,
        })
    }

    /// Sets the delta convention.
    pub const fn set_delta_type(&mut self, dt: DeltaType) {
        self.dt = dt;
    }

    /// Sets the option type.
    pub const fn set_option_type(&mut self, ot: OptionType) {
        self.ot = ot;
        self.phi = ot.sign();
    }

    fn cum_d1(&self, strike: Real) -> Real {
        let normal = CumulativeNormalDistribution::standard();
        let mut cum_d1_pos = 1.0;
        let mut cum_d1_neg = 0.0;
        if self.std_dev >= QL_EPSILON {
            if strike > 0.0 {
                let d1 = (self.forward / strike).ln() / self.std_dev + 0.5 * self.std_dev;
                return normal.value(self.phi * d1);
            }
        } else if self.forward < strike {
            cum_d1_pos = 0.0;
            cum_d1_neg = 1.0;
        } else if close(self.forward, strike) {
            return normal.value(self.phi * 0.5 * self.std_dev);
        }
        if self.phi > 0.0 {
            cum_d1_pos
        } else {
            cum_d1_neg
        }
    }

    fn cum_d2(&self, strike: Real) -> Real {
        let normal = CumulativeNormalDistribution::standard();
        let mut cum_d2_pos = 1.0;
        let mut cum_d2_neg = 0.0;
        if self.std_dev >= QL_EPSILON {
            if strike > 0.0 {
                let d2 = (self.forward / strike).ln() / self.std_dev - 0.5 * self.std_dev;
                return normal.value(self.phi * d2);
            }
        } else if self.forward < strike {
            cum_d2_pos = 0.0;
            cum_d2_neg = 1.0;
        } else if close(self.forward, strike) {
            return normal.value(self.phi * -0.5 * self.std_dev);
        }
        if self.phi > 0.0 {
            cum_d2_pos
        } else {
            cum_d2_neg
        }
    }

    fn n_d2(&self, strike: Real) -> Real {
        if self.std_dev >= QL_EPSILON && strike > 0.0 {
            let d2 = (self.forward / strike).ln() / self.std_dev - 0.5 * self.std_dev;
            CumulativeNormalDistribution::standard().derivative(d2)
        } else {
            0.0
        }
    }

    /// Computes the option delta for `strike`.
    pub fn delta_from_strike(&self, strike: Real) -> Result<Real> {
        ql_require!(
            strike >= 0.0,
            "positive strike value required: {strike} not allowed"
        );
        Ok(match self.dt {
            DeltaType::Spot => self.phi * self.f_discount * self.cum_d1(strike),
            DeltaType::Fwd => self.phi * self.cum_d1(strike),
            DeltaType::PaSpot => {
                self.phi * self.f_discount * self.cum_d2(strike) * strike / self.forward
            }
            DeltaType::PaFwd => self.phi * self.cum_d2(strike) * strike / self.forward,
        })
    }

    /// Inverts the Black delta formula to find the strike corresponding to `delta`.
    pub fn strike_from_delta(&self, delta: Real) -> Result<Real> {
        self.strike_from_delta_with_type(delta, self.dt)
    }

    fn strike_from_delta_with_type(&self, delta: Real, dt: DeltaType) -> Result<Real> {
        ql_require!(
            delta * self.phi >= 0.0,
            "Option type and delta are incoherent."
        );
        let inv_norm = InverseCumulativeNormal::default();
        match dt {
            DeltaType::Spot => {
                ql_require!(delta.abs() <= self.f_discount, "Spot delta out of range.");
                let q = inv_norm.value(self.phi * delta / self.f_discount);
                let arg = -self.phi * q * self.std_dev + 0.5 * self.std_dev * self.std_dev;
                Ok(self.forward * arg.exp())
            }
            DeltaType::Fwd => {
                ql_require!(delta.abs() <= 1.0, "Forward delta out of range.");
                let q = inv_norm.value(self.phi * delta);
                let arg = -self.phi * q * self.std_dev + 0.5 * self.std_dev * self.std_dev;
                Ok(self.forward * arg.exp())
            }
            DeltaType::PaSpot | DeltaType::PaFwd => {
                let right_limit = if dt == DeltaType::PaSpot {
                    self.strike_from_delta_with_type(delta, DeltaType::Spot)?
                } else {
                    self.strike_from_delta_with_type(delta, DeltaType::Fwd)?
                };
                let mut solver = Brent::new();
                solver.set_max_evaluations(1000);
                let accuracy = 1.0e-10;
                if self.phi < 0.0 {
                    solver.solve_with_bracket(
                        |k| self.delta_from_strike(k).map_or(Real::NAN, |d| d - delta),
                        accuracy,
                        right_limit,
                        0.0,
                        self.spot * 100.0,
                    )
                } else {
                    let left_limit = solver.solve_with_bracket(
                        |k| self.cum_d2(k) * self.std_dev - self.n_d2(k),
                        accuracy,
                        right_limit * 0.5,
                        0.0,
                        right_limit,
                    )?;
                    let guess = f64::midpoint(left_limit, right_limit);
                    solver.solve_with_bracket(
                        |k| self.delta_from_strike(k).map_or(Real::NAN, |d| d - delta),
                        accuracy,
                        guess,
                        left_limit,
                        right_limit,
                    )
                }
            }
        }
    }

    /// Computes the ATM strike for the given [`AtmType`].
    pub fn atm_strike(&self, atm_type: AtmType) -> Result<Real> {
        match atm_type {
            AtmType::AtmSpot => Ok(self.spot),
            AtmType::AtmDeltaNeutral => {
                if self.dt == DeltaType::Spot || self.dt == DeltaType::Fwd {
                    Ok(self.f_exp_pos)
                } else {
                    Ok(self.f_exp_neg)
                }
            }
            AtmType::AtmFwd => Ok(self.forward),
            AtmType::AtmGammaMax | AtmType::AtmVegaMax => Ok(self.f_exp_pos),
            AtmType::AtmPutCall50 => {
                ql_require!(
                    self.dt == DeltaType::Fwd,
                    "|PutDelta|=CallDelta=0.50 only possible for forward delta."
                );
                Ok(self.f_exp_pos)
            }
            AtmType::AtmNull => Err(QlError::InvalidArgument(
                "invalid atm type (AtmNull)".into(),
            )),
        }
    }
}

/// Smile interpolation scheme for [`BlackVolatilitySurfaceDelta`]
/// (`QuantLib::BlackVolatilitySurfaceDelta::SmileInterpolationMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SmileInterpolationMethod {
    /// Piecewise linear interpolation across strikes.
    #[default]
    Linear,
    /// Kruger cubic interpolation across strikes.
    NaturalCubic,
    /// Monotonic Kruger cubic interpolation with right first-derivative condition.
    FinancialCubic,
    /// Natural cubic spline across strikes.
    CubicSpline,
}

#[derive(Debug, Clone, Copy)]
struct DeltaStrikeKey(Real);
impl PartialEq for DeltaStrikeKey {
    fn eq(&self, other: &Self) -> bool {
        close(self.0, other.0)
    }
}
impl Eq for DeltaStrikeKey {}
impl PartialOrd for DeltaStrikeKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DeltaStrikeKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if close(self.0, other.0) {
            std::cmp::Ordering::Equal
        } else {
            self.0.total_cmp(&other.0)
        }
    }
}

/// Configuration options for [`BlackVolatilitySurfaceDelta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackVolatilitySurfaceDeltaConfig {
    /// Short-term delta convention.
    pub delta_type: DeltaType,
    /// Short-term ATM convention.
    pub atm_type: AtmType,
    /// Optional override delta convention for ATM calculation.
    pub atm_delta_type: Option<DeltaType>,
    /// Smile interpolation scheme across strikes.
    pub interpolation_method: SmileInterpolationMethod,
    /// Whether to extrapolate flat in strike beyond outermost delta strikes.
    pub flat_strike_extrapolation: bool,
    /// Time extrapolation policy beyond the last expiry.
    pub time_extrapolation: BlackVolTimeExtrapolation,
    /// Optional tenor beyond which long-term conventions apply.
    pub switch_tenor: Option<Period>,
    /// Long-term delta convention beyond `switch_tenor`.
    pub long_term_delta_type: DeltaType,
    /// Long-term ATM convention beyond `switch_tenor`.
    pub long_term_atm_type: AtmType,
    /// Optional override delta convention for long-term ATM calculation.
    pub long_term_atm_delta_type: Option<DeltaType>,
}

impl Default for BlackVolatilitySurfaceDeltaConfig {
    fn default() -> Self {
        Self {
            delta_type: DeltaType::Spot,
            atm_type: AtmType::AtmDeltaNeutral,
            atm_delta_type: None,
            interpolation_method: SmileInterpolationMethod::Linear,
            flat_strike_extrapolation: false,
            time_extrapolation: BlackVolTimeExtrapolation::FlatVolatility,
            switch_tenor: None,
            long_term_delta_type: DeltaType::Fwd,
            long_term_atm_type: AtmType::AtmDeltaNeutral,
            long_term_atm_delta_type: None,
        }
    }
}

/// Black volatility surface parameterized by FX delta quotes
/// (`QuantLib::BlackVolatilitySurfaceDelta`).
#[derive(Clone)]
pub struct BlackVolatilitySurfaceDelta {
    header: TermStructureHeader,
    dates: Vec<Date>,
    times: Vec<Time>,
    put_deltas: Vec<Real>,
    call_deltas: Vec<Real>,
    has_atm: bool,
    interpolators: Vec<BlackVarianceCurve>,
    spot: Arc<dyn Quote>,
    domestic_ts: Arc<dyn YieldTermStructure>,
    foreign_ts: Arc<dyn YieldTermStructure>,
    delta_type: DeltaType,
    atm_type: AtmType,
    atm_delta_type: DeltaType,
    interpolation_method: SmileInterpolationMethod,
    flat_strike_extrapolation: bool,
    time_extrapolation: BlackVolTimeExtrapolation,
    long_term_delta_type: DeltaType,
    long_term_atm_type: AtmType,
    long_term_atm_delta_type: DeltaType,
    switch_time: Time,
}

impl std::fmt::Debug for BlackVolatilitySurfaceDelta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackVolatilitySurfaceDelta")
            .field("reference_date", &self.header.reference_date())
            .field("dates", &self.dates)
            .field("put_deltas", &self.put_deltas)
            .field("call_deltas", &self.call_deltas)
            .field("has_atm", &self.has_atm)
            .field("interpolation_method", &self.interpolation_method)
            .finish_non_exhaustive()
    }
}

impl BlackVolatilitySurfaceDelta {
    /// Creates a `BlackVolatilitySurfaceDelta` with default [`BlackVolatilitySurfaceDeltaConfig`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        reference_date: Date,
        dates: Vec<Date>,
        put_deltas: Vec<Real>,
        call_deltas: Vec<Real>,
        has_atm: bool,
        black_vol_matrix: &Matrix,
        day_counter: DayCounter,
        calendar: Calendar,
        spot: Arc<dyn Quote>,
        domestic_ts: Arc<dyn YieldTermStructure>,
        foreign_ts: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        Self::with_config(
            reference_date,
            dates,
            put_deltas,
            call_deltas,
            has_atm,
            black_vol_matrix,
            day_counter,
            calendar,
            spot,
            domestic_ts,
            foreign_ts,
            BlackVolatilitySurfaceDeltaConfig::default(),
        )
    }

    /// Creates a `BlackVolatilitySurfaceDelta` with explicit [`BlackVolatilitySurfaceDeltaConfig`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_config(
        reference_date: Date,
        dates: Vec<Date>,
        put_deltas: Vec<Real>,
        call_deltas: Vec<Real>,
        has_atm: bool,
        black_vol_matrix: &Matrix,
        day_counter: DayCounter,
        calendar: Calendar,
        spot: Arc<dyn Quote>,
        domestic_ts: Arc<dyn YieldTermStructure>,
        foreign_ts: Arc<dyn YieldTermStructure>,
        config: BlackVolatilitySurfaceDeltaConfig,
    ) -> Result<Self> {
        ql_require!(dates.len() > 1, "at least 2 dates required");
        let mut times = Vec::with_capacity(dates.len());
        for (i, &d) in dates.iter().enumerate() {
            ql_require!(
                reference_date < d,
                "Dates must be greater than reference date"
            );
            let t = day_counter.year_fraction(reference_date, d);
            if i > 0 {
                ql_require!(t > times[i - 1], "dates must be sorted unique!");
            }
            times.push(t);
        }

        let n = put_deltas.len() + usize::from(has_atm) + call_deltas.len();
        ql_require!(n > 0, "Need at least one delta");
        ql_require!(
            black_vol_matrix.columns() == n,
            "Invalid number of columns in blackVolMatrix, got {} but have {n} deltas",
            black_vol_matrix.columns()
        );
        ql_require!(
            black_vol_matrix.rows() == dates.len(),
            "Invalid number of rows in blackVolMatrix, got {} but have {} dates",
            black_vol_matrix.rows(),
            dates.len()
        );

        let mut interpolators = Vec::with_capacity(n);
        for i in 0..n {
            let mut vols = Vec::with_capacity(dates.len());
            for j in 0..dates.len() {
                vols.push(black_vol_matrix[(j, i)]);
            }
            interpolators.push(BlackVarianceCurve::new(
                reference_date,
                &dates,
                &vols,
                day_counter.clone(),
                false,
                config.time_extrapolation,
            )?);
        }

        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        let switch_time = match config.switch_tenor {
            Some(p) if p.length() != 0 => {
                let switch_date = header.calendar().advance_period(
                    header.reference_date(),
                    p,
                    BusinessDayConvention::Following,
                    false,
                )?;
                header
                    .day_counter()
                    .year_fraction(reference_date, switch_date)
            }
            _ => QL_MAX_REAL,
        };

        Ok(Self {
            header,
            dates,
            times,
            put_deltas,
            call_deltas,
            has_atm,
            interpolators,
            spot,
            domestic_ts,
            foreign_ts,
            delta_type: config.delta_type,
            atm_type: config.atm_type,
            atm_delta_type: config.atm_delta_type.unwrap_or(config.delta_type),
            interpolation_method: config.interpolation_method,
            flat_strike_extrapolation: config.flat_strike_extrapolation,
            time_extrapolation: config.time_extrapolation,
            long_term_delta_type: config.long_term_delta_type,
            long_term_atm_type: config.long_term_atm_type,
            long_term_atm_delta_type: config
                .long_term_atm_delta_type
                .unwrap_or(config.long_term_delta_type),
            switch_time,
        })
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }

    /// Returns the input expiry dates.
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Builds a [`SmileSection`] at time `t` from the delta-interpolated curve.
    pub fn black_vol_smile_time(&self, t: Time) -> Result<Arc<dyn SmileSection>> {
        let (strikes, std_devs, atm_level) = self.collect_delta_strikes(t)?;
        self.build_smile_section(t, strikes, &std_devs, atm_level)
    }

    fn collect_delta_strikes(&self, t: Time) -> Result<(Vec<Real>, Vec<Real>, Real)> {
        let spot = self.spot.value()?;
        let d_discount = self.domestic_ts.discount_time(t, true)?;
        let f_discount = self.foreign_ts.discount_time(t, true)?;
        let sqrt_t = t.sqrt();

        let (at, dt, atm_dt) = if t < self.switch_time && !close_enough(t, self.switch_time) {
            (self.atm_type, self.delta_type, self.atm_delta_type)
        } else {
            (
                self.long_term_atm_type,
                self.long_term_delta_type,
                self.long_term_atm_delta_type,
            )
        };

        let mut smile_map: BTreeMap<DeltaStrikeKey, Real> = BTreeMap::new();
        let mut idx = 0;
        let mut atm_level = 1.0;

        for &delta in &self.put_deltas {
            let vol = self.interpolators[idx].black_vol_time(t, 1.0, true)?;
            let bdc = BlackDeltaCalculator::new(
                OptionType::Put,
                dt,
                spot,
                d_discount,
                f_discount,
                vol * sqrt_t,
            )?;
            let strike = bdc.strike_from_delta(delta)?;
            smile_map.entry(DeltaStrikeKey(strike)).or_insert(vol);
            idx += 1;
        }
        if self.has_atm {
            let vol = self.interpolators[idx].black_vol_time(t, 1.0, true)?;
            atm_level = vol;
            let bdc = BlackDeltaCalculator::new(
                OptionType::Put,
                atm_dt,
                spot,
                d_discount,
                f_discount,
                vol * sqrt_t,
            )?;
            let strike = bdc.atm_strike(at)?;
            smile_map.entry(DeltaStrikeKey(strike)).or_insert(vol);
            idx += 1;
        }
        for &delta in &self.call_deltas {
            let vol = self.interpolators[idx].black_vol_time(t, 1.0, true)?;
            let bdc = BlackDeltaCalculator::new(
                OptionType::Call,
                dt,
                spot,
                d_discount,
                f_discount,
                vol * sqrt_t,
            )?;
            let strike = bdc.strike_from_delta(delta)?;
            smile_map.entry(DeltaStrikeKey(strike)).or_insert(vol);
            idx += 1;
        }

        let mut strikes = Vec::with_capacity(smile_map.len());
        let mut std_devs = Vec::with_capacity(smile_map.len());
        for (k, v) in smile_map {
            strikes.push(k.0);
            std_devs.push(v * sqrt_t);
        }
        ql_require!(
            !std_devs.is_empty(),
            "BlackVolatilitySurfaceDelta::black_vol_smile({t}): no strikes given"
        );
        Ok((strikes, std_devs, atm_level))
    }

    fn build_smile_section(
        &self,
        t: Time,
        strikes: Vec<Real>,
        std_devs: &[Real],
        atm_level: Real,
    ) -> Result<Arc<dyn SmileSection>> {
        if std_devs.len() == 1 {
            let flat = FlatSmileSection::from_time(
                t,
                std_devs[0] / t.sqrt(),
                self.day_counter().clone(),
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )?;
            return Ok(Arc::new(flat));
        }

        let dc = self.day_counter().clone();
        let flat_extrap = self.flat_strike_extrapolation;
        let cubic = match self.interpolation_method {
            SmileInterpolationMethod::Linear => {
                let sec = InterpolatedSmileSection::from_time(
                    t,
                    strikes,
                    std_devs,
                    Some(atm_level),
                    &Linear,
                    dc,
                    VolatilityType::ShiftedLognormal,
                    0.0,
                    flat_extrap,
                )?;
                return Ok(Arc::new(sec));
            }
            SmileInterpolationMethod::NaturalCubic => Cubic::new(
                DerivativeApprox::Kruger,
                false,
                BoundaryCondition::SecondDerivative,
                0.0,
                BoundaryCondition::SecondDerivative,
                0.0,
            ),
            SmileInterpolationMethod::FinancialCubic => Cubic::new(
                DerivativeApprox::Kruger,
                true,
                BoundaryCondition::SecondDerivative,
                0.0,
                BoundaryCondition::FirstDerivative,
                0.0,
            ),
            SmileInterpolationMethod::CubicSpline => Cubic::new(
                DerivativeApprox::Spline,
                false,
                BoundaryCondition::SecondDerivative,
                0.0,
                BoundaryCondition::SecondDerivative,
                0.0,
            ),
        };
        let sec = InterpolatedSmileSection::from_time(
            t,
            strikes,
            std_devs,
            Some(atm_level),
            &cubic,
            dc,
            VolatilityType::ShiftedLognormal,
            0.0,
            flat_extrap,
        )?;
        Ok(Arc::new(sec))
    }

    /// Convenience method building a [`SmileSection`] at date `d`.
    pub fn black_vol_smile(&self, d: Date) -> Result<Arc<dyn SmileSection>> {
        self.black_vol_smile_time(self.time_from_reference(d))
    }

    /// Returns a [`BlackVolSmileSection`] backed by `this` at maturity `d`.
    pub fn smile_section(
        this: &Arc<Self>,
        d: Date,
        extrapolate: bool,
    ) -> Result<BlackVolSmileSection> {
        let ts: Arc<dyn BlackVolTermStructure> = Arc::clone(this) as Arc<dyn BlackVolTermStructure>;
        BlackVolSmileSection::from_date(ts, d, extrapolate)
    }
}

impl_term_structure_boilerplate!(BlackVolatilitySurfaceDelta);

impl VolatilityTermStructure for BlackVolatilitySurfaceDelta {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for BlackVolatilitySurfaceDelta {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        black_volatility_variance_impl(self, t, strike)
    }

    fn black_vol_impl(&self, t: Time, mut strike: Real) -> Result<Volatility> {
        let last_t = self.times[self.times.len() - 1];
        let tme =
            if t > last_t && self.time_extrapolation == BlackVolTimeExtrapolation::FlatVolatility {
                last_t
            } else {
                t
            };

        if strike == 0.0 {
            if self.has_atm {
                return self.interpolators[self.put_deltas.len()].black_vol_time(tme, 1.0, true);
            }
            strike = self.atm_level(tme).ok_or_else(|| {
                QlError::MissingData("unable to evaluate ATM forward level".into())
            })?;
        }
        self.black_vol_smile_time(tme)?.volatility(strike)
    }

    fn atm_level(&self, t: Time) -> Option<Real> {
        let s = self.spot.value().ok()?;
        let fq = self.foreign_ts.discount_time(t, true).ok()?;
        let dr = self.domestic_ts.discount_time(t, true).ok()?;
        Some(s * fq / dr)
    }
}

impl BlackVolatilityTermStructure for BlackVolatilitySurfaceDelta {}

// ---------------------------------------------------------------------------
// PiecewiseBlackVarianceSurface
// ---------------------------------------------------------------------------

/// Black volatility surface constructed from per-tenor [`SmileSection`]s
/// (`QuantLib::PiecewiseBlackVarianceSurface`).
///
/// Interpolates linearly in total variance between adjacent tenors for a given strike,
/// with linear variance from `(0, 0)` before the first tenor and flat-volatility variance
/// scaling beyond the last tenor.
#[derive(Clone)]
pub struct PiecewiseBlackVarianceSurface {
    header: TermStructureHeader,
    max_date: Date,
    times: Vec<Time>,
    smile_sections: Vec<Arc<dyn SmileSection>>,
}

impl std::fmt::Debug for PiecewiseBlackVarianceSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseBlackVarianceSurface")
            .field("reference_date", &self.header.reference_date())
            .field("max_date", &self.max_date)
            .field("times", &self.times)
            .finish_non_exhaustive()
    }
}

impl PiecewiseBlackVarianceSurface {
    /// Creates a `PiecewiseBlackVarianceSurface` from sorted expiry `dates` and matching
    /// `smile_sections`.
    pub fn new(
        reference_date: Date,
        dates: &[Date],
        smile_sections: Vec<Arc<dyn SmileSection>>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "at least one date is required");
        ql_require!(
            dates.len() == smile_sections.len(),
            "mismatch between {} dates and {} smile sections",
            dates.len(),
            smile_sections.len()
        );

        let max_date = dates[dates.len() - 1];
        let mut times = Vec::with_capacity(dates.len());
        let t0 = day_counter.year_fraction(reference_date, dates[0]);
        ql_require!(
            t0 > 0.0,
            "first date ({}) must be after reference date ({reference_date})",
            dates[0]
        );
        times.push(t0);

        for i in 1..dates.len() {
            let ti = day_counter.year_fraction(reference_date, dates[i]);
            ql_require!(
                ti > times[i - 1],
                "dates must be sorted and unique, but date {} (t={ti}) is not after date {} (t={})",
                dates[i],
                dates[i - 1],
                times[i - 1]
            );
            times.push(ti);
        }

        Ok(Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            max_date,
            times,
            smile_sections,
        })
    }

    /// Creates a single-tenor `PiecewiseBlackVarianceSurface`.
    pub fn from_single_section(
        reference_date: Date,
        date: Date,
        smile_section: Arc<dyn SmileSection>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::new(reference_date, &[date], vec![smile_section], day_counter)
    }

    /// Builds a `PiecewiseBlackVarianceSurface` from a rectangular `(strikes x dates)` matrix
    /// of Black volatilities, creating one linear [`InterpolatedSmileSection`] per tenor.
    pub fn make_from_grid(
        reference_date: Date,
        dates: &[Date],
        strikes: &[Real],
        black_vols: &Matrix,
        dc: DayCounter,
    ) -> Result<Self> {
        ql_require!(
            black_vols.rows() == strikes.len(),
            "mismatch between {} strikes and {} matrix rows",
            strikes.len(),
            black_vols.rows()
        );
        ql_require!(
            black_vols.columns() == dates.len(),
            "mismatch between {} dates and {} matrix columns",
            dates.len(),
            black_vols.columns()
        );

        let mut sections: Vec<Arc<dyn SmileSection>> = Vec::with_capacity(dates.len());
        for (j, &date) in dates.iter().enumerate() {
            let t = dc.year_fraction(reference_date, date);
            ql_require!(
                t > 0.0,
                "date {date} must be after reference date {reference_date}"
            );
            let sqrt_t = t.sqrt();
            let mut std_devs = Vec::with_capacity(strikes.len());
            for i in 0..strikes.len() {
                std_devs.push(black_vols[(i, j)] * sqrt_t);
            }
            let section = InterpolatedSmileSection::from_date(
                date,
                strikes.to_vec(),
                &std_devs,
                None,
                dc.clone(),
                &Linear,
                reference_date,
                VolatilityType::ShiftedLognormal,
                0.0,
                false,
            )?;
            sections.push(Arc::new(section));
        }

        Self::new(reference_date, dates, sections, dc)
    }

    /// Returns the maximum date of the surface.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    /// Returns the [`SmileSection`] at date `d` — returning the stored [`SmileSection`] directly
    /// when `d` matches an input tenor, or a [`BlackVolSmileSection`] adapter otherwise.
    pub fn smile_section(
        this: &Arc<Self>,
        d: Date,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        this.check_range(d, extrapolate)?;
        let t = this.time_from_reference(d);
        Self::smile_section_time(this, t, extrapolate)
    }

    /// Returns the [`SmileSection`] at time `t` — returning the stored [`SmileSection`] directly
    /// when `t` matches an input tenor, or a [`BlackVolSmileSection`] adapter otherwise.
    pub fn smile_section_time(
        this: &Arc<Self>,
        t: Time,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        this.check_range_time(t, extrapolate)?;
        let idx = this.times.partition_point(|&ti| ti < t);
        if idx < this.times.len() && close_enough(t, this.times[idx]) {
            return Ok(Arc::clone(&this.smile_sections[idx]));
        }
        let ts: Arc<dyn BlackVolTermStructure> = Arc::clone(this) as Arc<dyn BlackVolTermStructure>;
        Ok(Arc::new(BlackVolSmileSection::from_time(
            ts,
            t,
            extrapolate,
        )?))
    }

    fn section_variance(&self, i: Size, strike: Real) -> Result<Real> {
        let s = &self.smile_sections[i];
        ql_require!(
            self.allows_extrapolation() || (strike >= s.min_strike() && strike <= s.max_strike()),
            "strike ({strike}) is outside the range of smile section {i} [{}, {}]",
            s.min_strike(),
            s.max_strike()
        );
        s.variance(strike)
    }
}

impl_term_structure_boilerplate!(PiecewiseBlackVarianceSurface);

impl VolatilityTermStructure for PiecewiseBlackVarianceSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for PiecewiseBlackVarianceSurface {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        if t == 0.0 {
            return Ok(0.0);
        }
        let first_t = self.times[0];
        if t <= first_t {
            let var1 = self.section_variance(0, strike)?;
            return Ok(var1 * t / first_t);
        }
        let last_idx = self.times.len() - 1;
        let last_t = self.times[last_idx];
        if t >= last_t {
            let var_n = self.section_variance(last_idx, strike)?;
            return Ok(var_n * t / last_t);
        }
        let hi = self.times.partition_point(|&ti| ti <= t);
        let lo = hi - 1;
        let var_lo = self.section_variance(lo, strike)?;
        let var_hi = self.section_variance(hi, strike)?;
        let alpha = (t - self.times[lo]) / (self.times[hi] - self.times[lo]);
        Ok(var_lo + (var_hi - var_lo) * alpha)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
}

impl BlackVarianceTermStructure for PiecewiseBlackVarianceSurface {}

// ---------------------------------------------------------------------------
// SabrVolTermStructure
// ---------------------------------------------------------------------------

/// Black volatility surface backed by a SABR model with deterministic exponential forward
/// (`QuantLib::SABRVolTermStructure`).
#[derive(Debug, Clone)]
pub struct SabrVolTermStructure {
    header: TermStructureHeader,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    s0: Real,
    r: Rate,
}

impl SabrVolTermStructure {
    /// Creates a `SabrVolTermStructure`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        alpha: Real,
        beta: Real,
        nu: Real,
        rho: Real,
        s0: Real,
        r: Rate,
        reference_date: Date,
        dc: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                dc,
            ),
            alpha,
            beta,
            nu,
            rho,
            s0,
            r,
        }
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(SabrVolTermStructure);

impl VolatilityTermStructure for SabrVolTermStructure {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for SabrVolTermStructure {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        black_volatility_variance_impl(self, t, strike)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let fwd = self.s0 * (self.r * t).exp();
        sabr_volatility(
            strike,
            fwd,
            t,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            VolatilityType::ShiftedLognormal,
        )
    }
}

impl BlackVolatilityTermStructure for SabrVolTermStructure {}
