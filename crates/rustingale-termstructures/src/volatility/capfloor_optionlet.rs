//! Cap/floor term volatility structures, stripped optionlet adapters, and optionlet strippers
//! matching `ql/termstructures/volatility/capfloor/*` and
//! `ql/termstructures/volatility/optionlet/*`.

use crate::black_formula::{bachelier_black_formula_implied_vol, black_formula_implied_std_dev};
use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::black_vol_term_structure::BlackVolTermStructure;
use crate::volatility::equityfx_surfaces::{BlackVarianceCurve, BlackVolTimeExtrapolation};
use crate::volatility::optionlet_vol_structure::OptionletVolatilityStructure;
use crate::volatility::smile_section::{FlatSmileSection, SmileSection};
use crate::volatility::smiles::{InterpolatedSmileSection, SpreadedSmileSection};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    DiscountFactor, Natural, OptionType, QL_MAX_REAL, QL_MIN_REAL, QlError, Quote, Rate, Real,
    Result, SimpleQuote, Time, Volatility, close, ql_require,
};
use rustingale_math::interpolations::{
    Bicubic, BoundaryCondition, Cubic, DerivativeApprox, Extrapolator, Interpolation,
    Interpolation2D, Interpolator, Interpolator2D, Linear,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::solvers1d::Brent;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::sync::{Arc, RwLock};

fn read_lock_err() -> QlError {
    QlError::InvalidOperation("rwlock poisoned".into())
}

// ---------------------------------------------------------------------------
// CapFloorTermVolatilityStructure
// ---------------------------------------------------------------------------

/// Cap/floor term-volatility structure (`QuantLib::CapFloorTermVolatilityStructure`).
pub trait CapFloorTermVolatilityStructure: VolatilityTermStructure {
    /// Implements the volatility lookup for cap/floor `length` and `strike`.
    fn volatility_impl(&self, length: Time, strike: Rate) -> Result<Volatility>;

    /// Returns the volatility for a given cap/floor `option_tenor` and `strike`.
    fn volatility_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let d = self.option_date_from_tenor(option_tenor)?;
        self.volatility(d, strike, extrapolate)
    }

    /// Returns the volatility for a given cap/floor end `date` and `strike`.
    fn volatility(&self, end: Date, strike: Rate, extrapolate: bool) -> Result<Volatility> {
        self.check_range(end, extrapolate)?;
        let t = self.time_from_reference(end);
        self.volatility_time(t, strike, extrapolate)
    }

    /// Returns the volatility for a given end time `t` and `strike`.
    fn volatility_time(&self, t: Time, strike: Rate, extrapolate: bool) -> Result<Volatility> {
        self.check_range_time(t, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.volatility_impl(t, strike)
    }
}

// ---------------------------------------------------------------------------
// ConstantCapFloorTermVol
// ---------------------------------------------------------------------------

/// Constant cap/floor term volatility, no time- or strike-dependence
/// (`QuantLib::ConstantCapFloorTermVolatility`).
#[derive(Clone)]
pub struct ConstantCapFloorTermVol {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    volatility: Arc<dyn Quote>,
}

/// QuantLib C++ name alias for [`ConstantCapFloorTermVol`].
pub type ConstantCapFloorTermVolatility = ConstantCapFloorTermVol;

impl std::fmt::Debug for ConstantCapFloorTermVol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstantCapFloorTermVol")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .finish_non_exhaustive()
    }
}

impl ConstantCapFloorTermVol {
    /// Creates a `ConstantCapFloorTermVol` with a fixed `reference_date` and scalar `volatility`.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Volatility,
        day_counter: DayCounter,
    ) -> Self {
        Self::with_quote(
            reference_date,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `ConstantCapFloorTermVol` with a fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            bdc,
            volatility,
        }
    }

    /// Creates a `ConstantCapFloorTermVol` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and scalar `volatility`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Volatility,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `ConstantCapFloorTermVol` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a [`Quote`].
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self {
            header,
            bdc,
            volatility,
        })
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(ConstantCapFloorTermVol);

impl VolatilityTermStructure for ConstantCapFloorTermVol {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl CapFloorTermVolatilityStructure for ConstantCapFloorTermVol {
    fn volatility_impl(&self, _length: Time, _strike: Rate) -> Result<Volatility> {
        self.volatility.value()
    }
}

// ---------------------------------------------------------------------------
// CapFloorTermVolCurve
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CurveInterpCache {
    vols: Vec<Volatility>,
    interpolation: Interpolation,
}

fn build_cap_curve_interpolation(times: &[Time], vols: &[Volatility]) -> Result<Interpolation> {
    Cubic::new(
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    )
    .interpolate(times.to_vec(), vols.to_vec())
}

fn compute_option_dates_and_times(
    header: &TermStructureHeader,
    bdc: BusinessDayConvention,
    tenors: &[Period],
) -> Result<(Vec<Date>, Vec<Time>)> {
    let ref_date = header.reference_date();
    let cal = header.calendar();
    let dc = header.day_counter();
    let mut dates = Vec::with_capacity(tenors.len());
    let mut times = Vec::with_capacity(tenors.len());
    for &tenor in tenors {
        let d = cal.advance_period(ref_date, tenor, bdc, false)?;
        times.push(dc.year_fraction(ref_date, d));
        dates.push(d);
    }
    Ok((dates, times))
}

fn validate_option_tenors(option_tenors: &[Period], vols_len: usize) -> Result<()> {
    ql_require!(!option_tenors.is_empty(), "empty option tenor vector");
    ql_require!(
        option_tenors.len() == vols_len,
        "mismatch between number of option tenors ({}) and number of volatilities ({vols_len})",
        option_tenors.len()
    );
    ql_require!(
        option_tenors[0] > Period::new(0, TimeUnit::Days),
        "non-positive first option tenor: {}",
        option_tenors[0]
    );
    for i in 1..option_tenors.len() {
        ql_require!(
            option_tenors[i] > option_tenors[i - 1],
            "non-increasing option tenor at index {i}: {} after {}",
            option_tenors[i],
            option_tenors[i - 1]
        );
    }
    Ok(())
}

/// Cap/floor at-the-money term-volatility curve (`QuantLib::CapFloorTermVolCurve`).
pub struct CapFloorTermVolCurve {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    option_tenors: Vec<Period>,
    option_dates: Vec<Date>,
    option_times: Vec<Time>,
    vol_quotes: Vec<Arc<dyn Quote>>,
    cache: RwLock<CurveInterpCache>,
}

impl std::fmt::Debug for CapFloorTermVolCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapFloorTermVolCurve")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .field("option_tenors", &self.option_tenors)
            .finish_non_exhaustive()
    }
}

impl CapFloorTermVolCurve {
    /// Creates a `CapFloorTermVolCurve` with a fixed `reference_date` and scalar `vols`.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        vols: &[Volatility],
        day_counter: DayCounter,
    ) -> Result<Self> {
        let quotes = vols
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        Self::with_quotes(
            reference_date,
            calendar,
            bdc,
            option_tenors,
            quotes,
            day_counter,
        )
    }

    /// Creates a `CapFloorTermVolCurve` with a fixed `reference_date` and [`Quote`] handles.
    pub fn with_quotes(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        vol_quotes: Vec<Arc<dyn Quote>>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        Self::build(header, bdc, option_tenors, vol_quotes)
    }

    /// Creates a `CapFloorTermVolCurve` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and scalar `vols`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        vols: &[Volatility],
        day_counter: DayCounter,
    ) -> Result<Self> {
        let quotes = vols
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        Self::from_settlement_days_with_quotes(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            option_tenors,
            quotes,
            day_counter,
        )
    }

    /// Creates a `CapFloorTermVolCurve` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and [`Quote`] handles.
    pub fn from_settlement_days_with_quotes(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        vol_quotes: Vec<Arc<dyn Quote>>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Self::build(header, bdc, option_tenors, vol_quotes)
    }

    fn build(
        header: TermStructureHeader,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        vol_quotes: Vec<Arc<dyn Quote>>,
    ) -> Result<Self> {
        validate_option_tenors(option_tenors, vol_quotes.len())?;
        let (option_dates, option_times) =
            compute_option_dates_and_times(&header, bdc, option_tenors)?;
        let vols: Vec<Volatility> = vol_quotes
            .iter()
            .map(Quote::value)
            .collect::<Result<Vec<_>>>()?;
        let interpolation = build_cap_curve_interpolation(&option_times, &vols)?;
        Ok(Self {
            header,
            bdc,
            option_tenors: option_tenors.to_vec(),
            option_dates,
            option_times,
            vol_quotes,
            cache: RwLock::new(CurveInterpCache {
                vols,
                interpolation,
            }),
        })
    }

    fn current_vols(&self) -> Result<Vec<Volatility>> {
        self.vol_quotes.iter().map(Quote::value).collect()
    }

    /// Returns the maximum date for which the curve can return values.
    #[inline]
    pub fn max_date(&self) -> Date {
        self.option_dates[self.option_dates.len() - 1]
    }

    /// Returns the option tenors.
    #[inline]
    pub fn option_tenors(&self) -> &[Period] {
        &self.option_tenors
    }

    /// Returns the option dates.
    #[inline]
    pub fn option_dates(&self) -> &[Date] {
        &self.option_dates
    }

    /// Returns the option times.
    #[inline]
    pub fn option_times(&self) -> &[Time] {
        &self.option_times
    }

    /// Returns the current volatility values.
    pub fn vols(&self) -> Result<Vec<Volatility>> {
        self.current_vols()
    }
}

impl_term_structure_boilerplate!(CapFloorTermVolCurve);

impl VolatilityTermStructure for CapFloorTermVolCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl CapFloorTermVolatilityStructure for CapFloorTermVolCurve {
    fn volatility_impl(&self, length: Time, _strike: Rate) -> Result<Volatility> {
        let fresh = self.current_vols()?;
        {
            let guard = self.cache.read().map_err(|_| read_lock_err())?;
            if guard.vols == fresh {
                return guard.interpolation.value_with_extrapolation(length, true);
            }
        }
        let mut guard = self.cache.write().map_err(|_| read_lock_err())?;
        if guard.vols != fresh {
            guard.interpolation = build_cap_curve_interpolation(&self.option_times, &fresh)?;
            guard.vols = fresh;
        }
        guard.interpolation.value_with_extrapolation(length, true)
    }
}

// ---------------------------------------------------------------------------
// CapFloorTermVolSurface
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SurfaceInterpCache {
    vols: Matrix,
    interpolation: Interpolation2D,
}

fn build_cap_surface_interpolation(
    strikes: &[Rate],
    option_times: &[Time],
    vols: &Matrix,
) -> Result<Interpolation2D> {
    Bicubic.interpolate(strikes.to_vec(), option_times.to_vec(), vols.clone())
}

/// Cap/floor smile volatility surface (`QuantLib::CapFloorTermVolSurface`).
pub struct CapFloorTermVolSurface {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    option_tenors: Vec<Period>,
    option_dates: Vec<Date>,
    option_times: Vec<Time>,
    strikes: Vec<Rate>,
    vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
    cache: RwLock<SurfaceInterpCache>,
}

impl std::fmt::Debug for CapFloorTermVolSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapFloorTermVolSurface")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .field("option_tenors", &self.option_tenors)
            .field("strikes", &self.strikes)
            .finish_non_exhaustive()
    }
}

impl CapFloorTermVolSurface {
    /// Creates a `CapFloorTermVolSurface` with a fixed `reference_date` and a volatility [`Matrix`].
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        strikes: &[Rate],
        vols: &Matrix,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let quotes = Self::matrix_to_quotes(vols);
        Self::with_quotes(
            reference_date,
            calendar,
            bdc,
            option_tenors,
            strikes,
            quotes,
            day_counter,
        )
    }

    /// Creates a `CapFloorTermVolSurface` with a fixed `reference_date` and [`Quote`] matrix.
    pub fn with_quotes(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        strikes: &[Rate],
        vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        Self::build(header, bdc, option_tenors, strikes, vol_quotes)
    }

    /// Creates a `CapFloorTermVolSurface` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a volatility [`Matrix`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        strikes: &[Rate],
        vols: &Matrix,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let quotes = Self::matrix_to_quotes(vols);
        Self::from_settlement_days_with_quotes(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            option_tenors,
            strikes,
            quotes,
            day_counter,
        )
    }

    /// Creates a `CapFloorTermVolSurface` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a [`Quote`] matrix.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days_with_quotes(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        strikes: &[Rate],
        vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Self::build(header, bdc, option_tenors, strikes, vol_quotes)
    }

    fn matrix_to_quotes(vols: &Matrix) -> Vec<Vec<Arc<dyn Quote>>> {
        (0..vols.rows())
            .map(|i| {
                (0..vols.columns())
                    .map(|j| Arc::new(SimpleQuote::new(vols[(i, j)])) as Arc<dyn Quote>)
                    .collect()
            })
            .collect()
    }

    fn build(
        header: TermStructureHeader,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        strikes: &[Rate],
        vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
    ) -> Result<Self> {
        validate_option_tenors(option_tenors, vol_quotes.len())?;
        ql_require!(strikes.len() >= 2, "at least two strikes required");
        for (i, row) in vol_quotes.iter().enumerate() {
            ql_require!(
                row.len() == strikes.len(),
                "row {i} has {} vol quotes instead of {}",
                row.len(),
                strikes.len()
            );
        }
        for j in 1..strikes.len() {
            ql_require!(
                strikes[j - 1] < strikes[j],
                "non-increasing strikes at index {j}: {} after {}",
                strikes[j],
                strikes[j - 1]
            );
        }
        let (option_dates, option_times) =
            compute_option_dates_and_times(&header, bdc, option_tenors)?;
        let vols = Self::eval_matrix(&vol_quotes, option_tenors.len(), strikes.len())?;
        let interpolation = build_cap_surface_interpolation(strikes, &option_times, &vols)?;
        Ok(Self {
            header,
            bdc,
            option_tenors: option_tenors.to_vec(),
            option_dates,
            option_times,
            strikes: strikes.to_vec(),
            vol_quotes,
            cache: RwLock::new(SurfaceInterpCache {
                vols,
                interpolation,
            }),
        })
    }

    fn eval_matrix(quotes: &[Vec<Arc<dyn Quote>>], rows: usize, cols: usize) -> Result<Matrix> {
        let mut mat = Matrix::zeros(rows, cols);
        for (i, row) in quotes.iter().enumerate() {
            for (j, q) in row.iter().enumerate() {
                mat[(i, j)] = q.value()?;
            }
        }
        Ok(mat)
    }

    /// Returns the maximum date for which the surface can return values.
    #[inline]
    pub fn max_date(&self) -> Date {
        self.option_dates[self.option_dates.len() - 1]
    }

    /// Returns the option tenors.
    #[inline]
    pub fn option_tenors(&self) -> &[Period] {
        &self.option_tenors
    }

    /// Returns the option dates.
    #[inline]
    pub fn option_dates(&self) -> &[Date] {
        &self.option_dates
    }

    /// Returns the option times.
    #[inline]
    pub fn option_times(&self) -> &[Time] {
        &self.option_times
    }

    /// Returns the surface strikes.
    #[inline]
    pub fn strikes(&self) -> &[Rate] {
        &self.strikes
    }

    /// Returns the current volatility matrix.
    pub fn vols(&self) -> Result<Matrix> {
        Self::eval_matrix(
            &self.vol_quotes,
            self.option_tenors.len(),
            self.strikes.len(),
        )
    }
}

impl_term_structure_boilerplate!(CapFloorTermVolSurface);

impl VolatilityTermStructure for CapFloorTermVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        self.strikes[0]
    }

    fn max_strike(&self) -> Rate {
        self.strikes[self.strikes.len() - 1]
    }
}

impl CapFloorTermVolatilityStructure for CapFloorTermVolSurface {
    fn volatility_impl(&self, t: Time, strike: Rate) -> Result<Volatility> {
        let fresh = self.vols()?;
        {
            let guard = self.cache.read().map_err(|_| read_lock_err())?;
            if guard.vols == fresh {
                return guard
                    .interpolation
                    .value_with_extrapolation(strike, t, true);
            }
        }
        let mut guard = self.cache.write().map_err(|_| read_lock_err())?;
        if guard.vols != fresh {
            guard.interpolation =
                build_cap_surface_interpolation(&self.strikes, &self.option_times, &fresh)?;
            guard.vols = fresh;
        }
        guard
            .interpolation
            .value_with_extrapolation(strike, t, true)
    }
}

// ---------------------------------------------------------------------------
// CapletVarianceCurve
// ---------------------------------------------------------------------------

/// Caplet volatility curve modeled as a Black variance curve
/// (`QuantLib::CapletVarianceCurve`).
#[derive(Debug, Clone)]
pub struct CapletVarianceCurve {
    black_curve: BlackVarianceCurve,
    vol_type: VolatilityType,
    displacement: Real,
}

impl CapletVarianceCurve {
    /// Creates a `CapletVarianceCurve` from `dates` and `caplet_vol_curve`.
    pub fn new(
        reference_date: Date,
        dates: &[Date],
        caplet_vol_curve: &[Volatility],
        day_counter: DayCounter,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Result<Self> {
        let black_curve = BlackVarianceCurve::new(
            reference_date,
            dates,
            caplet_vol_curve,
            day_counter,
            false,
            BlackVolTimeExtrapolation::FlatVolatility,
        )?;
        Ok(Self {
            black_curve,
            vol_type,
            displacement,
        })
    }
}

impl Extrapolator for CapletVarianceCurve {
    fn enable_extrapolation(&mut self) {
        self.black_curve.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.black_curve.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.black_curve.allows_extrapolation()
    }
}

impl TermStructure for CapletVarianceCurve {
    fn day_counter(&self) -> &DayCounter {
        self.black_curve.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.black_curve.reference_date()
    }

    fn max_date(&self) -> Date {
        self.black_curve.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.black_curve.calendar()
    }
}

impl VolatilityTermStructure for CapletVarianceCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        self.black_curve.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.black_curve.max_strike()
    }
}

impl OptionletVolatilityStructure for CapletVarianceCurve {
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.black_curve.black_vol_time(option_time, 0.05, true)?;
        let section = FlatSmileSection::from_time(
            option_time,
            atm_vol,
            self.day_counter().clone(),
            None,
            self.vol_type,
            self.displacement,
        )?;
        Ok(Arc::new(section))
    }

    fn volatility_impl(&self, option_time: Time, strike: Rate) -> Result<Volatility> {
        self.black_curve.black_vol_time(option_time, strike, true)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn displacement(&self) -> Real {
        self.displacement
    }
}

// ---------------------------------------------------------------------------
// StrippedOptionletBase & StrippedOptionlet
// ---------------------------------------------------------------------------

/// Abstract interface for a time-indexed vector of strike-indexed optionlet
/// volatilities (`QuantLib::StrippedOptionletBase`).
pub trait StrippedOptionletBase: Send + Sync {
    /// Returns the strikes for the `i`-th optionlet maturity.
    fn optionlet_strikes(&self, i: usize) -> Result<Vec<Rate>>;

    /// Returns the volatilities for the `i`-th optionlet maturity.
    fn optionlet_volatilities(&self, i: usize) -> Result<Vec<Volatility>>;

    /// Returns the optionlet fixing dates.
    fn optionlet_fixing_dates(&self) -> Result<Vec<Date>>;

    /// Returns the optionlet fixing times.
    fn optionlet_fixing_times(&self) -> Result<Vec<Time>>;

    /// Returns the number of optionlet maturities.
    fn optionlet_maturities(&self) -> usize;

    /// Returns the ATM forward rates for each optionlet.
    fn atm_optionlet_rates(&self) -> Result<Vec<Rate>>;

    /// Returns the day counter.
    fn day_counter(&self) -> &DayCounter;

    /// Returns the calendar.
    fn calendar(&self) -> &Calendar;

    /// Returns the reference date.
    fn reference_date(&self) -> Date;

    /// Returns the settlement days.
    fn settlement_days(&self) -> Natural;

    /// Returns the business day convention.
    fn business_day_convention(&self) -> BusinessDayConvention;

    /// Returns the volatility type.
    fn volatility_type(&self) -> VolatilityType;

    /// Returns the displacement (shift).
    fn displacement(&self) -> Real;
}

/// Callback or provider supplying ATM forward rates for [`StrippedOptionlet`].
pub trait OptionletAtmRateProvider: Send + Sync {
    /// Computes the ATM forward rate for each optionlet fixing date.
    fn atm_rates(&self, fixing_dates: &[Date]) -> Result<Vec<Rate>>;
}

/// Container wrapping exogenously supplied optionlet volatility smiles
/// (`QuantLib::StrippedOptionlet`).
pub struct StrippedOptionlet {
    header: TermStructureHeader,
    settlement_days: Natural,
    bdc: BusinessDayConvention,
    vol_type: VolatilityType,
    displacement: Real,
    optionlet_dates: Vec<Date>,
    optionlet_times: Vec<Time>,
    optionlet_strikes: Vec<Vec<Rate>>,
    optionlet_vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
    atm_rates: Vec<Rate>,
    atm_provider: Option<Arc<dyn OptionletAtmRateProvider>>,
}

impl std::fmt::Debug for StrippedOptionlet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrippedOptionlet")
            .field("reference_date", &self.header.reference_date())
            .field("settlement_days", &self.settlement_days)
            .field("bdc", &self.bdc)
            .field("vol_type", &self.vol_type)
            .field("displacement", &self.displacement)
            .field("n_dates", &self.optionlet_dates.len())
            .finish_non_exhaustive()
    }
}

impl StrippedOptionlet {
    /// Creates a `StrippedOptionlet` with a shared strike grid across all dates.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        optionlet_dates: &[Date],
        strikes: &[Rate],
        vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        displacement: Real,
        atm_rates: Vec<Rate>,
    ) -> Result<Self> {
        let strike_grid = vec![strikes.to_vec(); optionlet_dates.len()];
        Self::with_strike_grid(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            optionlet_dates,
            strike_grid,
            vol_quotes,
            day_counter,
            vol_type,
            displacement,
            atm_rates,
        )
    }

    /// Creates a `StrippedOptionlet` with per-date strike slices.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_strike_grid(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        optionlet_dates: &[Date],
        optionlet_strikes: Vec<Vec<Rate>>,
        vol_quotes: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        displacement: Real,
        atm_rates: Vec<Rate>,
    ) -> Result<Self> {
        ql_require!(!optionlet_dates.is_empty(), "empty optionlet date vector");
        ql_require!(
            optionlet_dates.len() == vol_quotes.len(),
            "mismatch between number of optionlet dates ({}) and vol rows ({})",
            optionlet_dates.len(),
            vol_quotes.len()
        );
        ql_require!(
            optionlet_dates[0] > eval_date,
            "first option date ({}) is in the past",
            optionlet_dates[0]
        );
        for i in 1..optionlet_dates.len() {
            ql_require!(
                optionlet_dates[i] > optionlet_dates[i - 1],
                "non-increasing optionlet dates at index {i}"
            );
        }
        ql_require!(
            optionlet_dates.len() == optionlet_strikes.len(),
            "mismatch between number of optionlet dates and strike rows"
        );
        for (i, (ks, vs)) in optionlet_strikes.iter().zip(vol_quotes.iter()).enumerate() {
            ql_require!(
                ks.len() == vs.len(),
                "mismatch between strikes and vol quotes at date index {i}"
            );
            for j in 1..ks.len() {
                ql_require!(
                    ks[j - 1] < ks[j],
                    "non-increasing strikes at date index {i}"
                );
            }
        }
        ql_require!(
            atm_rates.is_empty() || atm_rates.len() == optionlet_dates.len(),
            "ATM rates count mismatch"
        );

        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let dc = header.day_counter();
        let optionlet_times = optionlet_dates
            .iter()
            .map(|&d| dc.year_fraction(ref_date, d))
            .collect();

        Ok(Self {
            header,
            settlement_days,
            bdc,
            vol_type,
            displacement,
            optionlet_dates: optionlet_dates.to_vec(),
            optionlet_times,
            optionlet_strikes,
            optionlet_vol_quotes: vol_quotes,
            atm_rates,
            atm_provider: None,
        })
    }

    /// Attaches a dynamic [`OptionletAtmRateProvider`].
    #[must_use]
    pub fn with_atm_provider(mut self, provider: Arc<dyn OptionletAtmRateProvider>) -> Self {
        self.atm_provider = Some(provider);
        self
    }
}

impl StrippedOptionletBase for StrippedOptionlet {
    fn optionlet_strikes(&self, i: usize) -> Result<Vec<Rate>> {
        ql_require!(
            i < self.optionlet_strikes.len(),
            "index ({i}) must be less than optionlet_strikes size ({})",
            self.optionlet_strikes.len()
        );
        Ok(self.optionlet_strikes[i].clone())
    }

    fn optionlet_volatilities(&self, i: usize) -> Result<Vec<Volatility>> {
        ql_require!(
            i < self.optionlet_vol_quotes.len(),
            "index ({i}) must be less than optionlet_volatilities size ({})",
            self.optionlet_vol_quotes.len()
        );
        self.optionlet_vol_quotes[i]
            .iter()
            .map(Quote::value)
            .collect()
    }

    fn optionlet_fixing_dates(&self) -> Result<Vec<Date>> {
        Ok(self.optionlet_dates.clone())
    }

    fn optionlet_fixing_times(&self) -> Result<Vec<Time>> {
        Ok(self.optionlet_times.clone())
    }

    fn optionlet_maturities(&self) -> usize {
        self.optionlet_dates.len()
    }

    fn atm_optionlet_rates(&self) -> Result<Vec<Rate>> {
        if let Some(ref provider) = self.atm_provider {
            provider.atm_rates(&self.optionlet_dates)
        } else if self.atm_rates.is_empty() {
            Err(QlError::MissingData(
                "ATM optionlet rates not supplied".into(),
            ))
        } else {
            Ok(self.atm_rates.clone())
        }
    }

    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn settlement_days(&self) -> Natural {
        self.settlement_days
    }

    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn displacement(&self) -> Real {
        self.displacement
    }
}

// ---------------------------------------------------------------------------
// StrippedOptionletAdapter
// ---------------------------------------------------------------------------

/// Adapter turning a [`StrippedOptionletBase`] into an
/// [`OptionletVolatilityStructure`] (`QuantLib::StrippedOptionletAdapter`).
pub struct StrippedOptionletAdapter {
    header: TermStructureHeader,
    optionlet_stripper: Arc<dyn StrippedOptionletBase>,
    n_interpolations: usize,
    strike_interpolations: RwLock<Vec<Interpolation>>,
    optionlet_times: Vec<Time>,
    max_date: Date,
    min_strike: Rate,
    max_strike: Rate,
}

impl std::fmt::Debug for StrippedOptionletAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrippedOptionletAdapter")
            .field("reference_date", &self.header.reference_date())
            .field("n_interpolations", &self.n_interpolations)
            .field("max_date", &self.max_date)
            .finish_non_exhaustive()
    }
}

impl StrippedOptionletAdapter {
    /// Creates a `StrippedOptionletAdapter` wrapping `optionlet_stripper`.
    pub fn new(optionlet_stripper: Arc<dyn StrippedOptionletBase>) -> Result<Self> {
        let header = TermStructureHeader::from_reference_date(
            optionlet_stripper.reference_date(),
            optionlet_stripper.calendar().clone(),
            optionlet_stripper.day_counter().clone(),
        );
        let n_interpolations = optionlet_stripper.optionlet_maturities();
        ql_require!(
            n_interpolations > 0,
            "stripped optionlet source has zero maturities"
        );
        let fixing_dates = optionlet_stripper.optionlet_fixing_dates()?;
        let optionlet_times = optionlet_stripper.optionlet_fixing_times()?;
        let max_date = fixing_dates[fixing_dates.len() - 1];
        let first_strikes = optionlet_stripper.optionlet_strikes(0)?;
        ql_require!(
            !first_strikes.is_empty(),
            "stripped optionlet source has empty strike grid"
        );
        let min_strike = first_strikes[0];
        let max_strike = first_strikes[first_strikes.len() - 1];

        let mut strike_interpolations = Vec::with_capacity(n_interpolations);
        for i in 0..n_interpolations {
            let ks = optionlet_stripper.optionlet_strikes(i)?;
            let vs = optionlet_stripper.optionlet_volatilities(i)?;
            strike_interpolations.push(Linear.interpolate(ks, vs)?);
        }

        Ok(Self {
            header,
            optionlet_stripper,
            n_interpolations,
            strike_interpolations: RwLock::new(strike_interpolations),
            optionlet_times,
            max_date,
            min_strike,
            max_strike,
        })
    }

    /// Recomputes strike-slice interpolations from the underlying stripper.
    pub fn recalculate(&self) -> Result<()> {
        let mut interps = Vec::with_capacity(self.n_interpolations);
        for i in 0..self.n_interpolations {
            let ks = self.optionlet_stripper.optionlet_strikes(i)?;
            let vs = self.optionlet_stripper.optionlet_volatilities(i)?;
            interps.push(Linear.interpolate(ks, vs)?);
        }
        let mut guard = self
            .strike_interpolations
            .write()
            .map_err(|_| read_lock_err())?;
        *guard = interps;
        Ok(())
    }

    /// Returns the underlying [`StrippedOptionletBase`].
    #[inline]
    pub fn optionlet_stripper(&self) -> &Arc<dyn StrippedOptionletBase> {
        &self.optionlet_stripper
    }

    /// Returns the maximum date for which the adapter can return volatilities.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }
}

impl Extrapolator for StrippedOptionletAdapter {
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

impl TermStructure for StrippedOptionletAdapter {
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
        Some(self.optionlet_stripper.settlement_days())
    }
}

impl VolatilityTermStructure for StrippedOptionletAdapter {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.optionlet_stripper.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.min_strike
    }

    fn max_strike(&self) -> Rate {
        self.max_strike
    }
}

impl OptionletVolatilityStructure for StrippedOptionletAdapter {
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>> {
        let optionlet_strikes = self.optionlet_stripper.optionlet_strikes(0)?;
        let sqrt_t = option_time.sqrt();
        let mut std_devs = Vec::with_capacity(optionlet_strikes.len());
        for &k in &optionlet_strikes {
            std_devs.push(self.volatility_impl(option_time, k)? * sqrt_t);
        }
        let bc = if optionlet_strikes.len() >= 4 {
            BoundaryCondition::Lagrange
        } else {
            BoundaryCondition::SecondDerivative
        };
        let cubic = Cubic::new(DerivativeApprox::Spline, false, bc, 0.0, bc, 0.0);
        let section = InterpolatedSmileSection::from_time(
            option_time,
            optionlet_strikes,
            &std_devs,
            None,
            &cubic,
            self.day_counter().clone(),
            self.volatility_type(),
            self.displacement(),
            false,
        )?;
        Ok(Arc::new(section))
    }

    fn volatility_impl(&self, length: Time, strike: Rate) -> Result<Volatility> {
        let guard = self
            .strike_interpolations
            .read()
            .map_err(|_| read_lock_err())?;
        let mut vols = Vec::with_capacity(self.n_interpolations);
        for interp in &*guard {
            vols.push(interp.value_with_extrapolation(strike, true)?);
        }
        drop(guard);
        let time_interp = Linear.interpolate(self.optionlet_times.clone(), vols)?;
        time_interp.value_with_extrapolation(length, true)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.optionlet_stripper.volatility_type()
    }

    fn displacement(&self) -> Real {
        self.optionlet_stripper.displacement()
    }
}

// ---------------------------------------------------------------------------
// SpreadedOptionletVolatility
// ---------------------------------------------------------------------------

/// Optionlet volatility structure with a parallel additive volatility spread
/// (`QuantLib::SpreadedOptionletVolatility`).
#[derive(Clone)]
pub struct SpreadedOptionletVolatility {
    base_vol: Arc<dyn OptionletVolatilityStructure>,
    spread: Arc<dyn Quote>,
    allows_extrapolation: bool,
}

impl std::fmt::Debug for SpreadedOptionletVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpreadedOptionletVolatility")
            .field("allows_extrapolation", &self.allows_extrapolation)
            .finish_non_exhaustive()
    }
}

impl SpreadedOptionletVolatility {
    /// Creates a `SpreadedOptionletVolatility` adding `spread` quote to `base_vol`.
    pub fn with_quote(
        base_vol: Arc<dyn OptionletVolatilityStructure>,
        spread: Arc<dyn Quote>,
    ) -> Self {
        let allows_extrapolation = base_vol.allows_extrapolation();
        Self {
            base_vol,
            spread,
            allows_extrapolation,
        }
    }

    /// Creates a `SpreadedOptionletVolatility` adding a constant scalar `spread` to `base_vol`.
    pub fn new(base_vol: Arc<dyn OptionletVolatilityStructure>, spread: Volatility) -> Self {
        Self::with_quote(base_vol, Arc::new(SimpleQuote::new(spread)))
    }
}

impl Extrapolator for SpreadedOptionletVolatility {
    fn enable_extrapolation(&mut self) {
        self.allows_extrapolation = true;
    }

    fn disable_extrapolation(&mut self) {
        self.allows_extrapolation = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.allows_extrapolation
    }
}

impl TermStructure for SpreadedOptionletVolatility {
    fn day_counter(&self) -> &DayCounter {
        self.base_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_vol.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.base_vol.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.base_vol.settlement_days()
    }
}

impl VolatilityTermStructure for SpreadedOptionletVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.base_vol.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.base_vol.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.base_vol.max_strike()
    }
}

impl OptionletVolatilityStructure for SpreadedOptionletVolatility {
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>> {
        let base_smile = self.base_vol.smile_section_time(option_time, true)?;
        Ok(Arc::new(SpreadedSmileSection::new(
            base_smile,
            Arc::clone(&self.spread),
        )))
    }

    fn smile_section_date_impl(&self, option_date: Date) -> Result<Arc<dyn SmileSection>> {
        let base_smile = self.base_vol.smile_section(option_date, true)?;
        Ok(Arc::new(SpreadedSmileSection::new(
            base_smile,
            Arc::clone(&self.spread),
        )))
    }

    fn volatility_impl(&self, option_time: Time, strike: Rate) -> Result<Volatility> {
        Ok(self.base_vol.volatility_time(option_time, strike, true)? + self.spread.value()?)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.base_vol.volatility_type()
    }

    fn displacement(&self) -> Real {
        self.base_vol.displacement()
    }
}

// ---------------------------------------------------------------------------
// Decoupled Cap/Floor Provider & OptionletStripper / 1 / 2
// ---------------------------------------------------------------------------

/// Metadata for a single optionlet (caplet/floorlet) in a cap/floor strip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionletInfo {
    /// Fixing date of the optionlet.
    pub fixing_date: Date,
    /// Payment date of the optionlet.
    pub payment_date: Date,
    /// Accrual period (year fraction) of the optionlet.
    pub accrual_period: Time,
    /// Forward (ATM) rate for the optionlet.
    pub atm_rate: Rate,
    /// Discount factor to `payment_date` on the discounting curve.
    pub discount_factor: DiscountFactor,
}

/// Metadata for an ATM cap/floor leg used by [`OptionletStripper2`].
#[derive(Debug, Clone)]
pub struct AtmCapLegInfo {
    /// Fixing dates of every coupon in the leg.
    pub fixing_dates: Vec<Date>,
    /// Par / ATM swap strike of the leg on the forwarding curve.
    pub atm_strike: Rate,
}

/// Decoupled cap/floor pricing and schedule provider for [`OptionletStripper1`]
/// and [`OptionletStripper2`].
///
/// Implemented in tests and downstream crates using `rustingale-indexes` (`IborIndex`,
/// `OvernightIndex`) and `rustingale-cashflows` (`IborLeg`, `OvernightLeg`) so
/// `rustingale-termstructures` remains free of index/cashflow crate dependencies.
pub trait OptionletCapProvider: Send + Sync {
    /// Returns the index accrual tenor (or optionlet frequency for overnight indexes).
    fn index_tenor(&self) -> Period;

    /// Returns `true` if the underlying index is an overnight compounded index.
    fn is_overnight_index(&self) -> bool;

    /// Returns a state version number for cache invalidation (e.g. when a relinkable
    /// yield curve is updated). Default returns `0`.
    fn state_version(&self) -> u64 {
        0
    }

    /// Returns [`OptionletInfo`] for the `optionlet_index`-th optionlet in the strip.
    fn optionlet_info(
        &self,
        optionlet_index: usize,
        cap_floor_length: Period,
        payment_lag: Natural,
    ) -> Result<OptionletInfo>;

    /// Prices a Cap (`is_cap = true`) or Floor (`is_cap = false`) of length `cap_floor_length`
    /// with flat constant `volatility`.
    #[expect(clippy::too_many_arguments, reason = "cap/floor pricing inputs")]
    fn cap_floor_price_constant_vol(
        &self,
        is_cap: bool,
        optionlet_index: usize,
        cap_floor_length: Period,
        strike: Rate,
        volatility: Volatility,
        vol_type: VolatilityType,
        displacement: Real,
        vol_reference_date: Date,
        vol_day_counter: &DayCounter,
        payment_lag: Natural,
        use_forwarding_discount: bool,
    ) -> Result<Real>;

    /// Returns coupon fixing dates and ATM strike for a Cap of length `tenor`
    /// (used by [`OptionletStripper2`]).
    fn atm_cap_leg_info(&self, tenor: Period, payment_lag: Natural) -> Result<AtmCapLegInfo>;

    /// Prices a Cap of length `tenor` on the forwarding curve under an arbitrary
    /// [`OptionletVolatilityStructure`] (used by [`OptionletStripper2`]).
    fn atm_cap_price_with_vol_surface(
        &self,
        tenor: Period,
        strike: Rate,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        payment_lag: Natural,
    ) -> Result<Real>;
}

/// Shared base metadata for [`OptionletStripper1`] and [`OptionletStripper2`]
/// (`QuantLib::OptionletStripper`).
#[derive(Clone)]
pub struct OptionletStripper {
    term_vol_surface: Arc<CapFloorTermVolSurface>,
    provider: Arc<dyn OptionletCapProvider>,
    n_strikes: usize,
    n_optionlet_tenors: usize,
    optionlet_tenors: Vec<Period>,
    cap_floor_lengths: Vec<Period>,
    volatility_type: VolatilityType,
    displacement: Real,
    optionlet_frequency: Option<Period>,
    payment_lag: Natural,
    is_overnight_index: bool,
}

impl std::fmt::Debug for OptionletStripper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptionletStripper")
            .field("n_strikes", &self.n_strikes)
            .field("n_optionlet_tenors", &self.n_optionlet_tenors)
            .field("volatility_type", &self.volatility_type)
            .field("displacement", &self.displacement)
            .field("payment_lag", &self.payment_lag)
            .field("is_overnight_index", &self.is_overnight_index)
            .finish_non_exhaustive()
    }
}

impl OptionletStripper {
    /// Validates inputs and builds the optionlet tenor and cap/floor length grids.
    pub fn new(
        term_vol_surface: Arc<CapFloorTermVolSurface>,
        provider: Arc<dyn OptionletCapProvider>,
        volatility_type: VolatilityType,
        displacement: Real,
        optionlet_frequency: Option<Period>,
        payment_lag: Natural,
    ) -> Result<Self> {
        if volatility_type == VolatilityType::Normal {
            ql_require!(
                displacement == 0.0,
                "non-null displacement is not allowed with Normal model"
            );
        }
        let is_overnight_index = provider.is_overnight_index();
        if is_overnight_index {
            ql_require!(
                optionlet_frequency.is_some(),
                "an optionlet frequency is required when using an overnight index"
            );
        }

        let index_tenor = optionlet_frequency.unwrap_or_else(|| provider.index_tenor());
        let max_cap_floor_tenor = *term_vol_surface
            .option_tenors()
            .last()
            .ok_or_else(|| QlError::MissingData("empty cap/floor option tenors".into()))?;

        let mut optionlet_tenors = Vec::new();
        let mut cap_floor_lengths = Vec::new();
        if is_overnight_index {
            let mut next_cap_floor_length = index_tenor;
            ql_require!(
                max_cap_floor_tenor >= next_cap_floor_length,
                "too short ({max_cap_floor_tenor}) capfloor term vol surface"
            );
            while next_cap_floor_length <= max_cap_floor_tenor {
                optionlet_tenors.push(next_cap_floor_length);
                cap_floor_lengths.push(next_cap_floor_length);
                next_cap_floor_length += index_tenor;
            }
        } else {
            optionlet_tenors.push(index_tenor);
            let second = index_tenor + index_tenor;
            cap_floor_lengths.push(second);
            ql_require!(
                max_cap_floor_tenor >= second,
                "too short ({max_cap_floor_tenor}) capfloor term vol surface"
            );
            let mut next_cap_floor_length = second + index_tenor;
            while next_cap_floor_length <= max_cap_floor_tenor {
                let prev = *cap_floor_lengths
                    .last()
                    .ok_or_else(|| QlError::InvalidOperation("empty cap floor lengths".into()))?;
                optionlet_tenors.push(prev);
                cap_floor_lengths.push(next_cap_floor_length);
                next_cap_floor_length += index_tenor;
            }
        }

        let n_strikes = term_vol_surface.strikes().len();
        let n_optionlet_tenors = optionlet_tenors.len();

        Ok(Self {
            term_vol_surface,
            provider,
            n_strikes,
            n_optionlet_tenors,
            optionlet_tenors,
            cap_floor_lengths,
            volatility_type,
            displacement,
            optionlet_frequency,
            payment_lag,
            is_overnight_index,
        })
    }

    /// Returns the optionlet fixing tenors.
    #[inline]
    pub fn optionlet_fixing_tenors(&self) -> &[Period] {
        &self.optionlet_tenors
    }

    /// Returns the cap/floor lengths corresponding to each optionlet.
    #[inline]
    pub fn cap_floor_lengths(&self) -> &[Period] {
        &self.cap_floor_lengths
    }

    /// Returns the underlying [`CapFloorTermVolSurface`].
    #[inline]
    pub fn term_vol_surface(&self) -> &Arc<CapFloorTermVolSurface> {
        &self.term_vol_surface
    }

    /// Returns the underlying [`OptionletCapProvider`].
    #[inline]
    pub fn provider(&self) -> &Arc<dyn OptionletCapProvider> {
        &self.provider
    }

    /// Returns the optional optionlet frequency override.
    #[inline]
    pub const fn optionlet_frequency(&self) -> Option<Period> {
        self.optionlet_frequency
    }

    /// Returns the payment lag in business days.
    #[inline]
    pub const fn payment_lag(&self) -> Natural {
        self.payment_lag
    }

    /// Returns `true` if stripping for an overnight index.
    #[inline]
    pub const fn is_overnight_index(&self) -> bool {
        self.is_overnight_index
    }

    /// Returns the volatility type.
    #[inline]
    pub const fn volatility_type(&self) -> VolatilityType {
        self.volatility_type
    }

    /// Returns the displacement (shift).
    #[inline]
    pub const fn displacement(&self) -> Real {
        self.displacement
    }
}

// ---------------------------------------------------------------------------
// OptionletStripper1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OptionletStripper1State {
    provider_version: u64,
    cap_floor_prices: Matrix,
    optionlet_prices: Matrix,
    cap_floor_vols: Matrix,
    caplet_vols: Matrix,
    optionlet_strikes: Vec<Vec<Rate>>,
    optionlet_volatilities: Vec<Vec<Volatility>>,
    optionlet_times: Vec<Time>,
    optionlet_dates: Vec<Date>,
    atm_optionlet_rates: Vec<Rate>,
    optionlet_payment_dates: Vec<Date>,
    optionlet_accrual_periods: Vec<Time>,
    switch_strike: Rate,
}

/// Optionlet (caplet/floorlet) volatility stripper bootstrapping forward-forward
/// volatilities from a [`CapFloorTermVolSurface`] (`QuantLib::OptionletStripper1`).
pub struct OptionletStripper1 {
    base: OptionletStripper,
    floating_switch_strike: bool,
    switch_strike_input: Option<Rate>,
    accuracy: Real,
    max_iter: Natural,
    dont_throw: bool,
    state: RwLock<OptionletStripper1State>,
}

impl std::fmt::Debug for OptionletStripper1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptionletStripper1")
            .field("base", &self.base)
            .field("floating_switch_strike", &self.floating_switch_strike)
            .field("accuracy", &self.accuracy)
            .field("max_iter", &self.max_iter)
            .field("dont_throw", &self.dont_throw)
            .finish_non_exhaustive()
    }
}

impl OptionletStripper1 {
    /// Creates and calibrates an `OptionletStripper1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        term_vol_surface: Arc<CapFloorTermVolSurface>,
        provider: Arc<dyn OptionletCapProvider>,
        switch_strike: Option<Rate>,
        accuracy: Real,
        max_iter: Natural,
        vol_type: VolatilityType,
        displacement: Real,
        dont_throw: bool,
        optionlet_frequency: Option<Period>,
        payment_lag: Natural,
    ) -> Result<Self> {
        let base = OptionletStripper::new(
            term_vol_surface,
            provider,
            vol_type,
            displacement,
            optionlet_frequency,
            payment_lag,
        )?;
        let floating_switch_strike = switch_strike.is_none();
        let initial_state = Self::compute_state(
            &base,
            floating_switch_strike,
            switch_strike,
            accuracy,
            max_iter,
            dont_throw,
        )?;
        Ok(Self {
            base,
            floating_switch_strike,
            switch_strike_input: switch_strike,
            accuracy,
            max_iter,
            dont_throw,
            state: RwLock::new(initial_state),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "faithful port of QuantLib OptionletStripper1::performCalculations"
    )]
    fn compute_state(
        base: &OptionletStripper,
        floating_switch_strike: bool,
        switch_strike_input: Option<Rate>,
        accuracy: Real,
        max_iter: Natural,
        dont_throw: bool,
    ) -> Result<OptionletStripper1State> {
        let n_tenors = base.n_optionlet_tenors;
        let n_strikes = base.n_strikes;
        let ref_date = base.term_vol_surface.reference_date();
        let dc = base.term_vol_surface.day_counter();
        let strikes = base.term_vol_surface.strikes();
        let provider_version = base.provider.state_version();

        let mut optionlet_dates = Vec::with_capacity(n_tenors);
        let mut optionlet_payment_dates = Vec::with_capacity(n_tenors);
        let mut optionlet_accrual_periods = Vec::with_capacity(n_tenors);
        let mut optionlet_times = Vec::with_capacity(n_tenors);
        let mut atm_optionlet_rates = Vec::with_capacity(n_tenors);
        let mut discount_factors = Vec::with_capacity(n_tenors);

        for (i, &len) in base.cap_floor_lengths.iter().enumerate() {
            let info = base.provider.optionlet_info(i, len, base.payment_lag)?;
            optionlet_dates.push(info.fixing_date);
            optionlet_payment_dates.push(info.payment_date);
            optionlet_accrual_periods.push(info.accrual_period);
            optionlet_times.push(dc.year_fraction(ref_date, info.fixing_date));
            atm_optionlet_rates.push(info.atm_rate);
            discount_factors.push(info.discount_factor);
        }

        let switch_strike = if floating_switch_strike {
            atm_optionlet_rates.iter().sum::<Real>() / (n_tenors as Real)
        } else {
            switch_strike_input.unwrap_or(0.0)
        };

        let mut cap_floor_prices = Matrix::zeros(n_tenors, n_strikes);
        let mut optionlet_prices = Matrix::zeros(n_tenors, n_strikes);
        let mut cap_floor_vols = Matrix::zeros(n_tenors, n_strikes);
        let caplet_vols = Matrix::zeros(n_tenors, n_strikes);
        let mut optionlet_st_devs = Matrix::from_elem(n_tenors, n_strikes, 0.14);
        let optionlet_strikes = vec![strikes.to_vec(); n_tenors];
        let mut optionlet_volatilities = vec![vec![0.0; n_strikes]; n_tenors];

        for (j, &strike) in strikes.iter().enumerate() {
            let is_cap = strike >= switch_strike;
            let optionlet_type = if is_cap {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let mut prev_cap_floor_price = 0.0;

            for (i, &cap_floor_len) in base.cap_floor_lengths.iter().enumerate() {
                let cf_vol = base
                    .term_vol_surface
                    .volatility_tenor(cap_floor_len, strike, true)?;
                cap_floor_vols[(i, j)] = cf_vol;

                let cf_price = base.provider.cap_floor_price_constant_vol(
                    is_cap,
                    i,
                    cap_floor_len,
                    strike,
                    cf_vol,
                    base.volatility_type,
                    base.displacement,
                    ref_date,
                    dc,
                    base.payment_lag,
                    false,
                )?;
                cap_floor_prices[(i, j)] = cf_price;
                let opt_price = cf_price - prev_cap_floor_price;
                optionlet_prices[(i, j)] = opt_price;
                prev_cap_floor_price = cf_price;

                let annuity = optionlet_accrual_periods[i] * discount_factors[i];
                let implied_std_dev = match base.volatility_type {
                    VolatilityType::ShiftedLognormal => black_formula_implied_std_dev(
                        optionlet_type,
                        strike,
                        atm_optionlet_rates[i],
                        opt_price,
                        annuity,
                        base.displacement,
                        Some(optionlet_st_devs[(i, j)]),
                        accuracy,
                        max_iter,
                    ),
                    VolatilityType::Normal => bachelier_black_formula_implied_vol(
                        optionlet_type,
                        strike,
                        atm_optionlet_rates[i],
                        optionlet_times[i],
                        opt_price,
                        annuity,
                    )
                    .map(|vol| optionlet_times[i].sqrt() * vol),
                    other => Err(QlError::InvalidOperation(format!(
                        "unknown volatility type: {other}"
                    ))),
                };

                let std_dev = match implied_std_dev {
                    Ok(v) => v,
                    Err(err) => {
                        if dont_throw {
                            0.0
                        } else {
                            return Err(QlError::NotConverged(format!(
                                "could not bootstrap optionlet (type={optionlet_type}, strike={strike}, atm={}, price={opt_price}, annuity={annuity}, expiry={}): {err}",
                                atm_optionlet_rates[i], optionlet_dates[i]
                            )));
                        }
                    }
                };
                optionlet_st_devs[(i, j)] = std_dev;
                optionlet_volatilities[i][j] = std_dev / optionlet_times[i].sqrt();
            }
        }

        Ok(OptionletStripper1State {
            provider_version,
            cap_floor_prices,
            optionlet_prices,
            cap_floor_vols,
            caplet_vols,
            optionlet_strikes,
            optionlet_volatilities,
            optionlet_times,
            optionlet_dates,
            atm_optionlet_rates,
            optionlet_payment_dates,
            optionlet_accrual_periods,
            switch_strike,
        })
    }

    fn ensure_calculated(&self) -> Result<()> {
        let cur_ver = self.base.provider.state_version();
        {
            let guard = self.state.read().map_err(|_| read_lock_err())?;
            if guard.provider_version == cur_ver {
                return Ok(());
            }
        }
        let fresh = Self::compute_state(
            &self.base,
            self.floating_switch_strike,
            self.switch_strike_input,
            self.accuracy,
            self.max_iter,
            self.dont_throw,
        )?;
        let mut guard = self.state.write().map_err(|_| read_lock_err())?;
        *guard = fresh;
        Ok(())
    }

    /// Forces recalculation from the underlying surface and provider.
    pub fn recalculate(&self) -> Result<()> {
        let fresh = Self::compute_state(
            &self.base,
            self.floating_switch_strike,
            self.switch_strike_input,
            self.accuracy,
            self.max_iter,
            self.dont_throw,
        )?;
        let mut guard = self.state.write().map_err(|_| read_lock_err())?;
        *guard = fresh;
        Ok(())
    }

    /// Returns the shared [`OptionletStripper`] configuration.
    #[inline]
    pub const fn base(&self) -> &OptionletStripper {
        &self.base
    }

    /// Returns the stripped cap/floor market prices matrix `(optionlet_tenors x strikes)`.
    pub fn cap_floor_prices(&self) -> Result<Matrix> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .cap_floor_prices
            .clone())
    }

    /// Returns the caplet volatilities matrix.
    pub fn caplet_vols(&self) -> Result<Matrix> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .caplet_vols
            .clone())
    }

    /// Returns the cap/floor term volatilities matrix `(optionlet_tenors x strikes)`.
    pub fn cap_floor_volatilities(&self) -> Result<Matrix> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .cap_floor_vols
            .clone())
    }

    /// Returns the stripped optionlet prices matrix `(optionlet_tenors x strikes)`.
    pub fn optionlet_prices(&self) -> Result<Matrix> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_prices
            .clone())
    }

    /// Returns the switch strike separating floorlets (`K < switch_strike`) from caplets.
    pub fn switch_strike(&self) -> Result<Rate> {
        if self.floating_switch_strike {
            self.ensure_calculated()?;
        }
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .switch_strike)
    }

    /// Returns the optionlet fixing tenors.
    #[inline]
    pub fn optionlet_fixing_tenors(&self) -> &[Period] {
        self.base.optionlet_fixing_tenors()
    }

    /// Returns the optionlet payment dates.
    pub fn optionlet_payment_dates(&self) -> Result<Vec<Date>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_payment_dates
            .clone())
    }

    /// Returns the optionlet accrual periods.
    pub fn optionlet_accrual_periods(&self) -> Result<Vec<Time>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_accrual_periods
            .clone())
    }
}

impl StrippedOptionletBase for OptionletStripper1 {
    fn optionlet_strikes(&self, i: usize) -> Result<Vec<Rate>> {
        self.ensure_calculated()?;
        let guard = self.state.read().map_err(|_| read_lock_err())?;
        ql_require!(
            i < guard.optionlet_strikes.len(),
            "index ({i}) must be less than optionlet_strikes size ({})",
            guard.optionlet_strikes.len()
        );
        Ok(guard.optionlet_strikes[i].clone())
    }

    fn optionlet_volatilities(&self, i: usize) -> Result<Vec<Volatility>> {
        self.ensure_calculated()?;
        let guard = self.state.read().map_err(|_| read_lock_err())?;
        ql_require!(
            i < guard.optionlet_volatilities.len(),
            "index ({i}) must be less than optionlet_volatilities size ({})",
            guard.optionlet_volatilities.len()
        );
        Ok(guard.optionlet_volatilities[i].clone())
    }

    fn optionlet_fixing_dates(&self) -> Result<Vec<Date>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_dates
            .clone())
    }

    fn optionlet_fixing_times(&self) -> Result<Vec<Time>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_times
            .clone())
    }

    fn optionlet_maturities(&self) -> usize {
        self.base.n_optionlet_tenors
    }

    fn atm_optionlet_rates(&self) -> Result<Vec<Rate>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .atm_optionlet_rates
            .clone())
    }

    fn day_counter(&self) -> &DayCounter {
        self.base.term_vol_surface.day_counter()
    }

    fn calendar(&self) -> &Calendar {
        self.base.term_vol_surface.calendar()
    }

    fn reference_date(&self) -> Date {
        self.base.term_vol_surface.reference_date()
    }

    fn settlement_days(&self) -> Natural {
        self.base.term_vol_surface.settlement_days().unwrap_or(0)
    }

    fn business_day_convention(&self) -> BusinessDayConvention {
        self.base.term_vol_surface.business_day_convention()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.base.volatility_type
    }

    fn displacement(&self) -> Real {
        self.base.displacement
    }
}

// ---------------------------------------------------------------------------
// OptionletStripper2
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OptionletStripper2State {
    provider_version: u64,
    optionlet_strikes: Vec<Vec<Rate>>,
    optionlet_volatilities: Vec<Vec<Volatility>>,
    optionlet_times: Vec<Time>,
    optionlet_dates: Vec<Date>,
    atm_optionlet_rates: Vec<Rate>,
    optionlet_payment_dates: Vec<Date>,
    optionlet_accrual_periods: Vec<Time>,
    atm_cap_floor_strikes: Vec<Rate>,
    atm_cap_floor_prices: Vec<Real>,
    spreads_vol_implied: Vec<Volatility>,
}

/// Optionlet volatility stripper extending [`OptionletStripper1`] with an ATM
/// [`CapFloorTermVolCurve`] spread calibration (`QuantLib::OptionletStripper2`).
pub struct OptionletStripper2 {
    base: OptionletStripper,
    stripper1: Arc<OptionletStripper1>,
    atm_curve: Arc<CapFloorTermVolCurve>,
    max_evaluations: usize,
    accuracy: Real,
    state: RwLock<OptionletStripper2State>,
}

impl std::fmt::Debug for OptionletStripper2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptionletStripper2")
            .field("base", &self.base)
            .field("n_option_expiries", &self.atm_curve.option_tenors().len())
            .finish_non_exhaustive()
    }
}

impl OptionletStripper2 {
    /// Creates and calibrates an `OptionletStripper2` extending `stripper1` to match
    /// `atm_cap_floor_term_vol_curve`.
    pub fn new(
        stripper1: Arc<OptionletStripper1>,
        atm_cap_floor_term_vol_curve: Arc<CapFloorTermVolCurve>,
    ) -> Result<Self> {
        ql_require!(
            stripper1.day_counter() == atm_cap_floor_term_vol_curve.day_counter(),
            "different day counters provided"
        );
        let base = stripper1.base().clone();
        let max_evaluations = 10_000;
        let accuracy = 1.0e-6;
        let state = Self::compute_state(
            &base,
            &stripper1,
            &atm_cap_floor_term_vol_curve,
            max_evaluations,
            accuracy,
        )?;
        Ok(Self {
            base,
            stripper1,
            atm_curve: atm_cap_floor_term_vol_curve,
            max_evaluations,
            accuracy,
            state: RwLock::new(state),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "faithful port of QuantLib OptionletStripper2::performCalculations"
    )]
    fn compute_state(
        base: &OptionletStripper,
        stripper1: &Arc<OptionletStripper1>,
        atm_curve: &CapFloorTermVolCurve,
        max_evaluations: usize,
        accuracy: Real,
    ) -> Result<OptionletStripper2State> {
        stripper1.ensure_calculated()?;
        let s1 = stripper1.state.read().map_err(|_| read_lock_err())?.clone();
        let provider_version = s1.provider_version;

        let mut optionlet_strikes = s1.optionlet_strikes;
        let mut optionlet_volatilities = s1.optionlet_volatilities;
        let optionlet_times = s1.optionlet_times;
        let optionlet_dates = s1.optionlet_dates;
        let atm_optionlet_rates = s1.atm_optionlet_rates;
        let optionlet_payment_dates = s1.optionlet_payment_dates;
        let optionlet_accrual_periods = s1.optionlet_accrual_periods;

        let option_expiries_tenors = atm_curve.option_tenors();
        let option_expiries_times = atm_curve.option_times();
        let n_option_expiries = option_expiries_tenors.len();

        let mut cap_optionlet_counts = Vec::with_capacity(n_option_expiries);
        let mut atm_cap_floor_strikes = Vec::with_capacity(n_option_expiries);
        let mut atm_cap_floor_prices = Vec::with_capacity(n_option_expiries);
        let mut cap_fixing_dates = Vec::with_capacity(n_option_expiries);

        let vol_ref_date = base.term_vol_surface.reference_date();
        let vol_dc = base.term_vol_surface.day_counter();

        for (j, (&tenor, &expiry_time)) in option_expiries_tenors
            .iter()
            .zip(option_expiries_times.iter())
            .enumerate()
        {
            let atm_option_vol = atm_curve.volatility_time(expiry_time, 33.3333, true)?;
            let leg_info = base.provider.atm_cap_leg_info(tenor, base.payment_lag)?;
            if base.is_overnight_index {
                ql_require!(
                    leg_info.fixing_dates.len() <= optionlet_volatilities.len(),
                    "ATM cap/floor for expiry {tenor} extends beyond the source optionlet surface"
                );
            }
            let mut count = leg_info
                .fixing_dates
                .len()
                .min(optionlet_volatilities.len());
            let first_fixing = *leg_info
                .fixing_dates
                .first()
                .ok_or_else(|| QlError::InvalidArgument("empty ATM cap/floor leg".into()))?;
            if first_fixing < optionlet_dates[0] {
                ql_require!(
                    optionlet_volatilities.len() >= 2,
                    "cannot extrapolate an ATM cap/floor fixing before the first optionlet date from fewer than two optionlet nodes"
                );
                count = count.max(2);
            }
            cap_optionlet_counts.push(count);
            let atm_strike = leg_info.atm_strike;
            atm_cap_floor_strikes.push(atm_strike);
            cap_fixing_dates.push(leg_info.fixing_dates);

            let cap_price = base.provider.cap_floor_price_constant_vol(
                true,
                j,
                tenor,
                atm_strike,
                atm_option_vol,
                base.volatility_type,
                base.displacement,
                vol_ref_date,
                vol_dc,
                base.payment_lag,
                true,
            )?;
            atm_cap_floor_prices.push(cap_price);
        }

        let mut adapter_concrete =
            StrippedOptionletAdapter::new(Arc::clone(stripper1) as Arc<dyn StrippedOptionletBase>)?;
        adapter_concrete.enable_extrapolation();
        let adapter: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter_concrete);

        let spreads_vol_implied = Self::spreads_vol_implied(
            base,
            &adapter,
            option_expiries_tenors,
            &cap_fixing_dates,
            &atm_cap_floor_strikes,
            &atm_cap_floor_prices,
            max_evaluations,
            accuracy,
        )?;

        for j in 0..n_option_expiries {
            let atm_strike = atm_cap_floor_strikes[j];
            let spread = spreads_vol_implied[j];
            for i in 0..cap_optionlet_counts[j] {
                let unadjusted_vol =
                    adapter.volatility_time(optionlet_times[i], atm_strike, true)?;
                let adjusted_vol = unadjusted_vol + spread;
                let insert_idx = optionlet_strikes[i].partition_point(|&k| k < atm_strike);
                optionlet_strikes[i].insert(insert_idx, atm_strike);
                optionlet_volatilities[i].insert(insert_idx, adjusted_vol);
            }
        }

        Ok(OptionletStripper2State {
            provider_version,
            optionlet_strikes,
            optionlet_volatilities,
            optionlet_times,
            optionlet_dates,
            atm_optionlet_rates,
            optionlet_payment_dates,
            optionlet_accrual_periods,
            atm_cap_floor_strikes,
            atm_cap_floor_prices,
            spreads_vol_implied,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal spread calibration helper"
    )]
    fn spreads_vol_implied(
        base: &OptionletStripper,
        base_volatility: &Arc<dyn OptionletVolatilityStructure>,
        option_expiries_tenors: &[Period],
        cap_fixing_dates: &[Vec<Date>],
        atm_cap_floor_strikes: &[Rate],
        atm_cap_floor_prices: &[Real],
        max_evaluations: usize,
        accuracy: Real,
    ) -> Result<Vec<Volatility>> {
        let mut solver = Brent::new();
        solver.set_max_evaluations(max_evaluations);
        let max_spread: Volatility = 0.1;
        let mut result = Vec::with_capacity(option_expiries_tenors.len());

        for j in 0..option_expiries_tenors.len() {
            let strike = atm_cap_floor_strikes[j];
            let target_price = atm_cap_floor_prices[j];
            let tenor = option_expiries_tenors[j];

            let mut min_base_vol = QL_MAX_REAL;
            for &fixing_date in &cap_fixing_dates[j] {
                let v = base_volatility.volatility(fixing_date, strike, true)?;
                min_base_vol = min_base_vol.min(v);
            }
            ql_require!(
                min_base_vol != QL_MAX_REAL,
                "empty cap/floor leg for option expiry {tenor}"
            );
            ql_require!(
                min_base_vol >= 0.0,
                "negative optionlet volatility at ATM strike {strike}"
            );

            let last_err: std::cell::Cell<Option<QlError>> = std::cell::Cell::new(None);
            let eval_fn = |s: Volatility| -> Real {
                let spreaded: Arc<dyn OptionletVolatilityStructure> = Arc::new(
                    SpreadedOptionletVolatility::new(Arc::clone(base_volatility), s),
                );
                match base.provider.atm_cap_price_with_vol_surface(
                    tenor,
                    strike,
                    &spreaded,
                    base.payment_lag,
                ) {
                    Ok(px) => px - target_price,
                    Err(err) => {
                        last_err.set(Some(err));
                        Real::NAN
                    }
                }
            };

            let value_at_zero = eval_fn(0.0);
            if let Some(err) = last_err.take() {
                return Err(err);
            }

            let spread = if close(value_at_zero, 0.0) {
                0.0
            } else if value_at_zero > 0.0 {
                ql_require!(
                    min_base_vol > 0.0,
                    "ATM cap/floor price for option expiry {tenor} is below the minimum attainable price"
                );
                let min_spread = -min_base_vol;
                let value_at_min_spread = eval_fn(min_spread);
                if let Some(err) = last_err.take() {
                    return Err(err);
                }
                ql_require!(
                    value_at_min_spread <= 0.0,
                    "ATM cap/floor price for option expiry {tenor} is below the minimum attainable price"
                );
                let root = solver.solve_with_bracket(
                    eval_fn,
                    accuracy,
                    0.5 * min_spread,
                    min_spread,
                    0.0,
                )?;
                if let Some(err) = last_err.take() {
                    return Err(err);
                }
                root
            } else {
                let value_at_max_spread = eval_fn(max_spread);
                if let Some(err) = last_err.take() {
                    return Err(err);
                }
                ql_require!(
                    value_at_max_spread >= 0.0,
                    "ATM cap/floor price for option expiry {tenor} requires a volatility spread greater than {max_spread}"
                );
                let root = solver.solve_with_bracket(
                    eval_fn,
                    accuracy,
                    0.5 * max_spread,
                    0.0,
                    max_spread,
                )?;
                if let Some(err) = last_err.take() {
                    return Err(err);
                }
                root
            };

            result.push(spread);
        }

        Ok(result)
    }

    fn ensure_calculated(&self) -> Result<()> {
        let cur_ver = self.base.provider.state_version();
        {
            let guard = self.state.read().map_err(|_| read_lock_err())?;
            if guard.provider_version == cur_ver {
                return Ok(());
            }
        }
        let fresh = Self::compute_state(
            &self.base,
            &self.stripper1,
            &self.atm_curve,
            self.max_evaluations,
            self.accuracy,
        )?;
        let mut guard = self.state.write().map_err(|_| read_lock_err())?;
        *guard = fresh;
        Ok(())
    }

    /// Returns the ATM cap/floor strikes corresponding to the ATM term vol curve tenors.
    pub fn atm_cap_floor_strikes(&self) -> Result<Vec<Rate>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .atm_cap_floor_strikes
            .clone())
    }

    /// Returns the ATM cap/floor prices corresponding to the ATM term vol curve tenors.
    pub fn atm_cap_floor_prices(&self) -> Result<Vec<Real>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .atm_cap_floor_prices
            .clone())
    }

    /// Returns the implied volatility spreads for each ATM cap/floor tenor.
    pub fn spreads_vol(&self) -> Result<Vec<Volatility>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .spreads_vol_implied
            .clone())
    }

    /// Returns the optionlet fixing tenors.
    #[inline]
    pub fn optionlet_fixing_tenors(&self) -> &[Period] {
        self.base.optionlet_fixing_tenors()
    }

    /// Returns the optionlet payment dates.
    pub fn optionlet_payment_dates(&self) -> Result<Vec<Date>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_payment_dates
            .clone())
    }

    /// Returns the optionlet accrual periods.
    pub fn optionlet_accrual_periods(&self) -> Result<Vec<Time>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_accrual_periods
            .clone())
    }
}

impl StrippedOptionletBase for OptionletStripper2 {
    fn optionlet_strikes(&self, i: usize) -> Result<Vec<Rate>> {
        self.ensure_calculated()?;
        let guard = self.state.read().map_err(|_| read_lock_err())?;
        ql_require!(
            i < guard.optionlet_strikes.len(),
            "index ({i}) must be less than optionlet_strikes size ({})",
            guard.optionlet_strikes.len()
        );
        Ok(guard.optionlet_strikes[i].clone())
    }

    fn optionlet_volatilities(&self, i: usize) -> Result<Vec<Volatility>> {
        self.ensure_calculated()?;
        let guard = self.state.read().map_err(|_| read_lock_err())?;
        ql_require!(
            i < guard.optionlet_volatilities.len(),
            "index ({i}) must be less than optionlet_volatilities size ({})",
            guard.optionlet_volatilities.len()
        );
        Ok(guard.optionlet_volatilities[i].clone())
    }

    fn optionlet_fixing_dates(&self) -> Result<Vec<Date>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_dates
            .clone())
    }

    fn optionlet_fixing_times(&self) -> Result<Vec<Time>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .optionlet_times
            .clone())
    }

    fn optionlet_maturities(&self) -> usize {
        self.base.n_optionlet_tenors
    }

    fn atm_optionlet_rates(&self) -> Result<Vec<Rate>> {
        self.ensure_calculated()?;
        Ok(self
            .state
            .read()
            .map_err(|_| read_lock_err())?
            .atm_optionlet_rates
            .clone())
    }

    fn day_counter(&self) -> &DayCounter {
        self.stripper1.day_counter()
    }

    fn calendar(&self) -> &Calendar {
        self.stripper1.calendar()
    }

    fn reference_date(&self) -> Date {
        self.stripper1.reference_date()
    }

    fn settlement_days(&self) -> Natural {
        self.stripper1.settlement_days()
    }

    fn business_day_convention(&self) -> BusinessDayConvention {
        self.stripper1.business_day_convention()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.stripper1.volatility_type()
    }

    fn displacement(&self) -> Real {
        self.stripper1.displacement()
    }
}
