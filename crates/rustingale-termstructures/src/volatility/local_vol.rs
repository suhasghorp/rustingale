//! Local volatility term structures matching
//! `ql/termstructures/volatility/equityfx/localvoltermstructure.{hpp,cpp}`,
//! `localconstantvol.hpp`, `localvolcurve.hpp`, `localvolsurface.{hpp,cpp}`,
//! `noexceptlocalvolsurface.hpp`,
//! and `fixedlocalvolsurface.{hpp,cpp}`.

use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::black_vol_term_structure::BlackVolTermStructure;
use crate::volatility::equityfx_surfaces::{BlackVarianceCurve, BlackVarianceSurfaceExtrapolation};
use crate::volatility::vol_term_structure::VolatilityTermStructure;
use crate::yields::YieldTermStructure;
use rustingale_core::{
    Natural, QL_MAX_REAL, QL_MIN_REAL, Quote, Rate, Real, Result, SimpleQuote, Size, Time,
    Volatility, close_enough, ql_require,
};
use rustingale_math::interpolations::{Extrapolator, Interpolation, Interpolator, Linear};
use rustingale_math::matrix::Matrix;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::year_fraction_to_date;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// LocalVolTermStructure trait
// ---------------------------------------------------------------------------

/// Local volatility term structure (`QuantLib::LocalVolTermStructure`).
///
/// Volatilities are expressed on an annual basis.
pub trait LocalVolTermStructure: VolatilityTermStructure {
    /// Calculates local volatility at time `t` and `strike`.
    ///
    /// Range checks have already been performed; implementations should assume extrapolation
    /// is permitted if `t > max_time()`.
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility>;

    /// Returns local volatility at date `d` and `underlying_level`.
    fn local_vol(&self, d: Date, underlying_level: Real, extrapolate: bool) -> Result<Volatility> {
        self.check_range(d, extrapolate)?;
        self.check_strike(underlying_level, extrapolate)?;
        let t = self.time_from_reference(d);
        self.local_vol_impl(t, underlying_level)
    }

    /// Returns local volatility at time `t` and `underlying_level`.
    fn local_vol_time(
        &self,
        t: Time,
        underlying_level: Real,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_range_time(t, extrapolate)?;
        self.check_strike(underlying_level, extrapolate)?;
        self.local_vol_impl(t, underlying_level)
    }
}

// ---------------------------------------------------------------------------
// LocalConstantVol
// ---------------------------------------------------------------------------

/// Constant local volatility, no time- or strike-dependence (`QuantLib::LocalConstantVol`).
#[derive(Clone)]
pub struct LocalConstantVol {
    header: TermStructureHeader,
    volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for LocalConstantVol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalConstantVol")
            .field("reference_date", &self.header.reference_date())
            .field("day_counter", &self.header.day_counter())
            .finish_non_exhaustive()
    }
}

impl LocalConstantVol {
    /// Creates a `LocalConstantVol` with fixed `reference_date` and scalar `volatility`.
    pub fn new(reference_date: Date, volatility: Volatility, day_counter: DayCounter) -> Self {
        Self::with_quote(
            reference_date,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `LocalConstantVol` with fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            volatility,
        }
    }

    /// Creates a `LocalConstantVol` computing `reference_date` from `(eval_date, settlement_days, calendar)`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        volatility: Volatility,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `LocalConstantVol` computing `reference_date` from `(eval_date, settlement_days, calendar)`
    /// and a [`Quote`].
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self { header, volatility })
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(LocalConstantVol);

impl VolatilityTermStructure for LocalConstantVol {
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

impl LocalVolTermStructure for LocalConstantVol {
    fn local_vol_impl(&self, _t: Time, _strike: Real) -> Result<Volatility> {
        self.volatility.value()
    }
}

// ---------------------------------------------------------------------------
// LocalVolCurve
// ---------------------------------------------------------------------------

/// Local volatility curve derived from a [`BlackVarianceCurve`] (`QuantLib::LocalVolCurve`).
#[derive(Debug, Clone)]
pub struct LocalVolCurve {
    curve: Arc<BlackVarianceCurve>,
    extrapolate: bool,
}

impl LocalVolCurve {
    /// Creates a `LocalVolCurve` wrapping `curve`.
    pub const fn new(curve: Arc<BlackVarianceCurve>) -> Self {
        Self {
            curve,
            extrapolate: false,
        }
    }
}

impl Extrapolator for LocalVolCurve {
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

impl TermStructure for LocalVolCurve {
    fn day_counter(&self) -> &DayCounter {
        self.curve.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }

    fn max_date(&self) -> Date {
        self.curve.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.curve.calendar()
    }
}

impl VolatilityTermStructure for LocalVolCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.curve.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl LocalVolTermStructure for LocalVolCurve {
    fn local_vol_impl(&self, t: Time, dummy: Real) -> Result<Volatility> {
        let dt = 1.0 / 365.0;
        let var1 = self.curve.black_variance_time(t, dummy, true)?;
        let var2 = self.curve.black_variance_time(t + dt, dummy, true)?;
        let derivative = (var2 - var1) / dt;
        ql_require!(
            derivative >= 0.0,
            "negative local variance derivative ({derivative}) at time {t}"
        );
        Ok(derivative.sqrt())
    }
}

// ---------------------------------------------------------------------------
// LocalVolSurface
// ---------------------------------------------------------------------------

/// Local volatility surface derived from a Black volatility surface via Gatheral's
/// Dupire formula (`QuantLib::LocalVolSurface`).
#[derive(Clone)]
pub struct LocalVolSurface {
    black_ts: Arc<dyn BlackVolTermStructure>,
    risk_free_ts: Arc<dyn YieldTermStructure>,
    dividend_ts: Arc<dyn YieldTermStructure>,
    underlying: Arc<dyn Quote>,
    extrapolate: bool,
}

impl std::fmt::Debug for LocalVolSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalVolSurface")
            .field("reference_date", &self.black_ts.reference_date())
            .field("max_date", &self.black_ts.max_date())
            .finish_non_exhaustive()
    }
}

impl LocalVolSurface {
    /// Creates a `LocalVolSurface` with a scalar `underlying` spot value.
    pub fn new(
        black_ts: Arc<dyn BlackVolTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        underlying: Real,
    ) -> Self {
        Self::with_quote(
            black_ts,
            risk_free_ts,
            dividend_ts,
            Arc::new(SimpleQuote::new(underlying)),
        )
    }

    /// Creates a `LocalVolSurface` with a [`Quote`] for `underlying`.
    pub fn with_quote(
        black_ts: Arc<dyn BlackVolTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        underlying: Arc<dyn Quote>,
    ) -> Self {
        Self {
            black_ts,
            risk_free_ts,
            dividend_ts,
            underlying,
            extrapolate: false,
        }
    }
}

impl Extrapolator for LocalVolSurface {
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

impl TermStructure for LocalVolSurface {
    fn day_counter(&self) -> &DayCounter {
        self.black_ts.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.black_ts.reference_date()
    }

    fn max_date(&self) -> Date {
        self.black_ts.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.black_ts.calendar()
    }
}

impl VolatilityTermStructure for LocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.black_ts.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.black_ts.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.black_ts.max_strike()
    }
}

impl LocalVolTermStructure for LocalVolSurface {
    fn local_vol_impl(&self, t: Time, underlying_level: Real) -> Result<Volatility> {
        let dr = self.risk_free_ts.discount_time(t, true)?;
        let dq = self.dividend_ts.discount_time(t, true)?;
        let forward_value = self.underlying.value()? * dq / dr;

        let strike = underlying_level;
        let y = (strike / forward_value).ln();
        let dy = if y.abs() > 0.001 {
            y * 0.0001
        } else {
            0.000_001
        };
        let strikep = strike * dy.exp();
        let strikem = strike / dy.exp();

        let w = self.black_ts.black_variance_time(t, strike, true)?;
        let wp = self.black_ts.black_variance_time(t, strikep, true)?;
        let wm = self.black_ts.black_variance_time(t, strikem, true)?;
        let dwdy = (wp - wm) / (2.0 * dy);
        let d2wdy2 = (wp - 2.0 * w + wm) / (dy * dy);

        let dwdt = if t == 0.0 {
            let dt = 0.0001;
            let drpt = self.risk_free_ts.discount_time(t + dt, true)?;
            let dqpt = self.dividend_ts.discount_time(t + dt, true)?;
            let strikept = strike * dr * dqpt / (drpt * dq);
            let wpt = self.black_ts.black_variance_time(t + dt, strikept, true)?;
            ql_require!(
                wpt >= w,
                "decreasing variance at strike {strike} between time {t} and time {}",
                t + dt
            );
            (wpt - w) / dt
        } else {
            let dt = 0.0001_f64.min(0.5 * t);
            let drpt = self.risk_free_ts.discount_time(t + dt, true)?;
            let drmt = self.risk_free_ts.discount_time(t - dt, true)?;
            let dqpt = self.dividend_ts.discount_time(t + dt, true)?;
            let dqmt = self.dividend_ts.discount_time(t - dt, true)?;
            let strikept = strike * dr * dqpt / (drpt * dq);
            let strikemt = strike * dr * dqmt / (drmt * dq);

            let wpt = self.black_ts.black_variance_time(t + dt, strikept, true)?;
            let wmt = self.black_ts.black_variance_time(t - dt, strikemt, true)?;
            ql_require!(
                wpt >= w,
                "decreasing variance at strike {strike} between time {t} and time {}",
                t + dt
            );
            ql_require!(
                w >= wmt,
                "decreasing variance at strike {strike} between time {} and time {t}",
                t - dt
            );
            (wpt - wmt) / (2.0 * dt)
        };

        if dwdy == 0.0 && d2wdy2 == 0.0 {
            return Ok(dwdt.sqrt());
        }

        let den1 = 1.0 - y / w * dwdy;
        let den2 = 0.25 * (-0.25 - 1.0 / w + y * y / (w * w)) * dwdy * dwdy;
        let den3 = 0.5 * d2wdy2;
        let den = den1 + den2 + den3;
        let result = dwdt / den;
        ql_require!(
            result >= 0.0,
            "negative local vol^2 ({result}) at strike {strike} and time {t}; the black vol surface is not smooth enough"
        );
        Ok(result.sqrt())
    }
}

// ---------------------------------------------------------------------------
// NoExceptLocalVolSurface
// ---------------------------------------------------------------------------

/// [`LocalVolSurface`] that gives a fixed volatility where the local
/// volatility cannot be computed from the Black surface
/// (`QuantLib::NoExceptLocalVolSurface`).
#[derive(Debug, Clone)]
pub struct NoExceptLocalVolSurface {
    surface: LocalVolSurface,
    illegal_local_vol_overwrite: Volatility,
}

impl NoExceptLocalVolSurface {
    /// `surface`, with `illegal_local_vol_overwrite` where it has no value.
    pub const fn new(surface: LocalVolSurface, illegal_local_vol_overwrite: Volatility) -> Self {
        Self {
            surface,
            illegal_local_vol_overwrite,
        }
    }
}

impl Extrapolator for NoExceptLocalVolSurface {
    fn enable_extrapolation(&mut self) {
        self.surface.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.surface.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.surface.allows_extrapolation()
    }
}

impl TermStructure for NoExceptLocalVolSurface {
    fn day_counter(&self) -> &DayCounter {
        self.surface.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.surface.reference_date()
    }

    fn max_date(&self) -> Date {
        self.surface.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.surface.calendar()
    }
}

impl VolatilityTermStructure for NoExceptLocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.surface.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.surface.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.surface.max_strike()
    }
}

impl LocalVolTermStructure for NoExceptLocalVolSurface {
    fn local_vol_impl(&self, t: Time, underlying_level: Real) -> Result<Volatility> {
        Ok(self
            .surface
            .local_vol_impl(t, underlying_level)
            .unwrap_or(self.illegal_local_vol_overwrite))
    }
}

// ---------------------------------------------------------------------------
// FixedLocalVolSurface
// ---------------------------------------------------------------------------

/// Local volatility surface backed by a fixed matrix of local volatilities with 1-D strike
/// interpolation per time slice and linear time interpolation (`QuantLib::FixedLocalVolSurface`).
#[derive(Debug, Clone)]
pub struct FixedLocalVolSurface {
    header: TermStructureHeader,
    max_date: Date,
    times: Vec<Time>,
    local_vol_matrix: Matrix,
    strikes: Vec<Vec<Real>>,
    local_vol_interpol: Vec<Interpolation>,
    lower_extrapolation: BlackVarianceSurfaceExtrapolation,
    upper_extrapolation: BlackVarianceSurfaceExtrapolation,
}

impl FixedLocalVolSurface {
    /// Creates a `FixedLocalVolSurface` from `dates` and a shared `strikes` grid.
    pub fn from_dates(
        reference_date: Date,
        dates: &[Date],
        strikes: &[Real],
        local_vol_matrix: Matrix,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "at least one date required");
        ql_require!(
            dates[0] >= reference_date,
            "cannot have dates[0] < referenceDate"
        );
        let times: Vec<Time> = dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();
        let strike_slices = vec![strikes.to_vec(); dates.len()];
        Self::construct(
            reference_date,
            dates[dates.len() - 1],
            times,
            strike_slices,
            local_vol_matrix,
            day_counter,
            lower_extrapolation,
            upper_extrapolation,
        )
    }

    /// Creates a `FixedLocalVolSurface` from `times` and a shared `strikes` grid.
    pub fn from_times(
        reference_date: Date,
        times: &[Time],
        strikes: &[Real],
        local_vol_matrix: Matrix,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        let strike_slices = vec![strikes.to_vec(); times.len()];
        Self::from_times_and_strikes(
            reference_date,
            times,
            strike_slices,
            local_vol_matrix,
            day_counter,
            lower_extrapolation,
            upper_extrapolation,
        )
    }

    /// Creates a `FixedLocalVolSurface` from `times` and per-slice `strikes` vectors.
    pub fn from_times_and_strikes(
        reference_date: Date,
        times: &[Time],
        strikes: Vec<Vec<Real>>,
        local_vol_matrix: Matrix,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        ql_require!(!times.is_empty(), "at least one time required");
        ql_require!(times[0] >= 0.0, "cannot have times[0] < 0");
        ql_require!(
            times.len() == strikes.len(),
            "need strikes for every time step"
        );
        let max_date = year_fraction_to_date(&day_counter, reference_date, times[times.len() - 1]);
        Self::construct(
            reference_date,
            max_date,
            times.to_vec(),
            strikes,
            local_vol_matrix,
            day_counter,
            lower_extrapolation,
            upper_extrapolation,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal unified constructor")]
    fn construct(
        reference_date: Date,
        max_date: Date,
        times: Vec<Time>,
        strikes: Vec<Vec<Real>>,
        local_vol_matrix: Matrix,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        ql_require!(
            times.len() == local_vol_matrix.columns(),
            "mismatch between date vector and vol matrix columns"
        );
        for slice in &strikes {
            ql_require!(
                slice.len() == local_vol_matrix.rows(),
                "mismatch between money-strike vector and vol matrix rows"
            );
            for w in slice.windows(2) {
                ql_require!(w[1] >= w[0], "strikes must be sorted");
            }
        }
        for w in times.windows(2) {
            ql_require!(w[1] > w[0], "dates must be sorted unique!");
        }

        let mut surface = Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            max_date,
            times,
            local_vol_matrix,
            strikes,
            local_vol_interpol: Vec::new(),
            lower_extrapolation,
            upper_extrapolation,
        };
        surface.set_interpolation(&Linear)?;
        Ok(surface)
    }

    fn build_slice_interpolator(
        strikes: &[Real],
        col: &[Real],
        interpolator: &impl Interpolator,
    ) -> Result<Interpolation> {
        if strikes.len() >= 2 && strikes[0] < strikes[strikes.len() - 1] {
            interpolator.interpolate(strikes.to_vec(), col.to_vec())
        } else {
            let mid = col[col.len() / 2];
            Linear.interpolate(vec![0.0, 1.0], vec![mid, mid])
        }
    }

    /// Sets the 1-D strike interpolator used along each time slice (defaults to [`Linear`]).
    pub fn set_interpolation(&mut self, interpolator: &impl Interpolator) -> Result<()> {
        let mut interps = Vec::with_capacity(self.times.len());
        let n_rows = self.local_vol_matrix.rows();
        let mut col = vec![0.0; n_rows];
        for j in 0..self.times.len() {
            for (i, dst) in col.iter_mut().enumerate() {
                *dst = self.local_vol_matrix[(i, j)];
            }
            interps.push(Self::build_slice_interpolator(
                &self.strikes[j],
                &col,
                interpolator,
            )?);
        }
        self.local_vol_interpol = interps;
        Ok(())
    }

    /// Updates a single time column `col` (and optionally its strike slice) and
    /// rebuilds only that slice's 1-D linear interpolator in $O(\text{rows})$ time.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `col` is out of range, `values` or `strikes`
    /// length mismatches the matrix row count, or updated strikes are not non-decreasing.
    pub fn update_slice(
        &mut self,
        col: Size,
        strikes: Option<Vec<Real>>,
        values: &[Real],
    ) -> Result<()> {
        ql_require!(
            col < self.times.len(),
            "slice column {col} out of range (len={})",
            self.times.len()
        );
        let n_rows = self.local_vol_matrix.rows();
        ql_require!(
            values.len() == n_rows,
            "mismatch between slice value length ({}) and vol matrix rows ({n_rows})",
            values.len()
        );
        if let Some(new_strikes) = strikes {
            ql_require!(
                new_strikes.len() == n_rows,
                "mismatch between strike slice length ({}) and vol matrix rows ({n_rows})",
                new_strikes.len()
            );
            for w in new_strikes.windows(2) {
                ql_require!(w[1] >= w[0], "strikes must be sorted");
            }
            self.strikes[col] = new_strikes;
        }
        for (i, &v) in values.iter().enumerate() {
            self.local_vol_matrix[(i, col)] = v;
        }
        self.local_vol_interpol[col] =
            Self::build_slice_interpolator(&self.strikes[col], values, &Linear)?;
        Ok(())
    }

    /// Returns the maximum date of the surface.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    /// Returns the maximum time of the surface.
    #[inline]
    pub fn max_time(&self) -> Time {
        self.times[self.times.len() - 1]
    }
}

impl_term_structure_boilerplate!(FixedLocalVolSurface);

impl VolatilityTermStructure for FixedLocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        let last = &self.strikes[self.strikes.len() - 1];
        last[0]
    }

    fn max_strike(&self) -> Rate {
        let last = &self.strikes[self.strikes.len() - 1];
        last[last.len() - 1]
    }
}

impl LocalVolTermStructure for FixedLocalVolSurface {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let clamped_t = t.min(self.times[self.times.len() - 1]).max(self.times[0]);
        let idx = self.times.partition_point(|&ti| ti < clamped_t);

        if idx == 0 || close_enough(clamped_t, self.times[idx]) {
            let slice = &self.strikes[idx];
            if slice[0] < slice[slice.len() - 1] {
                let mut adj_strike = strike;
                if self.lower_extrapolation
                    == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
                    && adj_strike < slice[0]
                {
                    adj_strike = slice[0];
                }
                if self.upper_extrapolation
                    == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
                    && adj_strike > slice[slice.len() - 1]
                {
                    adj_strike = slice[slice.len() - 1];
                }
                self.local_vol_interpol[idx].value_with_extrapolation(adj_strike, true)
            } else {
                Ok(self.local_vol_matrix[(self.local_vol_matrix.rows() / 2, idx)])
            }
        } else {
            let prev = idx - 1;
            let mut earlier_strike = strike;
            let mut later_strike = strike;
            let s_prev = &self.strikes[prev];
            let s_curr = &self.strikes[idx];

            if self.lower_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
            {
                if strike < s_prev[0] {
                    earlier_strike = s_prev[0];
                }
                if strike < s_curr[0] {
                    later_strike = s_curr[0];
                }
            }
            if self.upper_extrapolation == BlackVarianceSurfaceExtrapolation::ConstantExtrapolation
            {
                if strike > s_prev[s_prev.len() - 1] {
                    earlier_strike = s_prev[s_prev.len() - 1];
                }
                if strike > s_curr[s_curr.len() - 1] {
                    later_strike = s_curr[s_curr.len() - 1];
                }
            }

            let early_vol = if s_prev[0] < s_prev[s_prev.len() - 1] {
                self.local_vol_interpol[prev].value_with_extrapolation(earlier_strike, true)?
            } else {
                self.local_vol_matrix[(self.local_vol_matrix.rows() / 2, prev)]
            };
            let later_vol =
                self.local_vol_interpol[idx].value_with_extrapolation(later_strike, true)?;

            Ok(early_vol
                + (later_vol - early_vol) / (self.times[idx] - self.times[prev])
                    * (clamped_t - self.times[prev]))
        }
    }
}
