//! Shared helper logic and inflation volatility surfaces matching
//! `ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.{hpp,cpp}`
//! and `ql/termstructures/volatility/inflation/cpivolatilitystructure.{hpp,cpp}` +
//! `constantcpivolatility.{hpp,cpp}`.

use crate::inflation::inflation_term_structure::inflation_period;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    Natural, QL_MAX_REAL, QL_MIN_REAL, QlError, Quote, Rate, Real, Result, SimpleQuote, Time,
    Volatility, close_enough, ql_require,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, TimeUnit,
};
use std::sync::Arc;

#[derive(Debug, Clone)]
struct InflationVolParams {
    bdc: BusinessDayConvention,
    observation_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
    base_level: Option<Volatility>,
}

fn effective_obs_lag(obs_lag: Period, default_lag: Period) -> Period {
    if obs_lag == Period::new(-1, TimeUnit::Days) {
        default_lag
    } else {
        obs_lag
    }
}

fn inflation_vol_base_date(
    reference_date: Date,
    obs_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
) -> Result<Date> {
    let d = reference_date.checked_sub_period(obs_lag)?;
    if index_is_interpolated {
        Ok(d)
    } else {
        Ok(inflation_period(d, frequency)?.0)
    }
}

fn inflation_vol_effective_date(
    maturity_date: Date,
    obs_lag: Period,
    default_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
) -> Result<Date> {
    let use_lag = effective_obs_lag(obs_lag, default_lag);
    let lagged = maturity_date.checked_sub_period(use_lag)?;
    if index_is_interpolated {
        Ok(lagged)
    } else {
        Ok(inflation_period(lagged, frequency)?.0)
    }
}

fn inflation_vol_check_range<T: VolatilityTermStructure + ?Sized>(
    ts: &T,
    base_date: Date,
    d: Date,
    strike: Rate,
    extrapolate: bool,
) -> Result<()> {
    if d < base_date {
        return Err(QlError::OutOfRange(format!(
            "date ({d}) is before base date ({base_date})"
        )));
    }
    let max_d = ts.max_date();
    if !extrapolate && !ts.allows_extrapolation() && d > max_d {
        return Err(QlError::OutOfRange(format!(
            "date ({d}) is past max curve date ({max_d})"
        )));
    }
    ts.check_strike(strike, extrapolate)
}

fn inflation_vol_check_range_time<T: VolatilityTermStructure + ?Sized>(
    ts: &T,
    base_date: Date,
    t: Time,
    strike: Rate,
    extrapolate: bool,
) -> Result<()> {
    let base_t = ts.time_from_reference(base_date);
    ql_require!(t >= base_t, "time ({t}) is before base date");
    let max_t = ts.max_time();
    if !extrapolate && !ts.allows_extrapolation() && t > max_t {
        return Err(QlError::OutOfRange(format!(
            "time ({t}) is past max curve time ({max_t})"
        )));
    }
    ts.check_strike(strike, extrapolate)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared internal helper across YoY and CPI vol surfaces"
)]
fn inflation_vol_lookup<T, F>(
    ts: &T,
    base_date: Date,
    default_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
    maturity_date: Date,
    strike: Rate,
    obs_lag: Period,
    extrapolate: bool,
    vol_impl: F,
) -> Result<Volatility>
where
    T: VolatilityTermStructure + ?Sized,
    F: FnOnce(Time, Rate) -> Result<Volatility>,
{
    let eff_date = inflation_vol_effective_date(
        maturity_date,
        obs_lag,
        default_lag,
        frequency,
        index_is_interpolated,
    )?;
    inflation_vol_check_range(ts, base_date, eff_date, strike, extrapolate)?;
    let t = ts.time_from_reference(eff_date);
    vol_impl(t, strike)
}

/// Year-on-year inflation optionlet volatility surface
/// (`QuantLib::YoYOptionletVolatilitySurface`).
pub trait YoYOptionletVolatilitySurface: VolatilityTermStructure {
    /// Implements the volatility surface lookup for `length` and `strike`.
    fn volatility_impl(&self, length: Time, strike: Rate) -> Result<Volatility>;

    /// Returns the default observation lag.
    fn observation_lag(&self) -> Period;

    /// Returns the inflation index frequency.
    fn frequency(&self) -> Frequency;

    /// Returns `true` if the underlying index is interpolated.
    fn index_is_interpolated(&self) -> bool;

    /// Returns the volatility type (`ShiftedLognormal` or `Normal`).
    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::ShiftedLognormal
    }

    /// Returns the displacement (`0.0` or `1.0`).
    fn displacement(&self) -> Real {
        0.0
    }

    /// Returns the base volatility level for `base_date()`, if set.
    fn base_level(&self) -> Result<Volatility> {
        Err(QlError::MissingData(
            "Base volatility, for baseDate(), not set.".into(),
        ))
    }

    /// Returns the surface base date (in the past due to observation lag).
    fn base_date(&self) -> Result<Date> {
        inflation_vol_base_date(
            self.reference_date(),
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
        )
    }

    /// Returns the year fraction from [`Self::base_date`] to the effective date of `date`
    /// under `obs_lag` (pass `Period::new(-1, TimeUnit::Days)` to use the surface's lag).
    fn time_from_base(&self, date: Date, obs_lag: Period) -> Result<Time> {
        let use_date = inflation_vol_effective_date(
            date,
            obs_lag,
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
        )?;
        Ok(self
            .day_counter()
            .year_fraction(self.base_date()?, use_date))
    }

    /// Validates date and strike range against `base_date()` and `max_date()`.
    fn check_yoy_range(&self, d: Date, strike: Rate, extrapolate: bool) -> Result<()> {
        inflation_vol_check_range(self, self.base_date()?, d, strike, extrapolate)
    }

    /// Validates time and strike range against `base_date()` and `max_time()`.
    fn check_yoy_range_time(&self, t: Time, strike: Rate, extrapolate: bool) -> Result<()> {
        inflation_vol_check_range_time(self, self.base_date()?, t, strike, extrapolate)
    }

    /// Returns the volatility for `maturity_date`, `strike`, and `obs_lag`
    /// (pass `Period::new(-1, TimeUnit::Days)` to use the surface's default observation lag).
    fn volatility(
        &self,
        maturity_date: Date,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Volatility> {
        inflation_vol_lookup(
            self,
            self.base_date()?,
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
            maturity_date,
            strike,
            obs_lag,
            extrapolate,
            |t, k| self.volatility_impl(t, k),
        )
    }

    /// Returns the volatility for `option_tenor`, `strike`, and `obs_lag`.
    fn volatility_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let maturity_date = self.option_date_from_tenor(option_tenor)?;
        self.volatility(maturity_date, strike, obs_lag, extrapolate)
    }

    /// Returns the volatility for `time` and `strike` directly (no lag/interpolation adjustment).
    fn volatility_time(&self, time: Time, strike: Rate) -> Result<Volatility> {
        self.volatility_impl(time, strike)
    }

    /// Returns total integrated variance for `exercise_date`, `strike`, and `obs_lag`.
    fn total_variance(
        &self,
        exercise_date: Date,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Real> {
        let vol = self.volatility(exercise_date, strike, obs_lag, extrapolate)?;
        let t = self.time_from_base(exercise_date, obs_lag)?;
        Ok(vol * vol * t)
    }

    /// Returns total integrated variance for `option_tenor`, `strike`, and `obs_lag`.
    fn total_variance_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Real> {
        let maturity_date = self.option_date_from_tenor(option_tenor)?;
        self.total_variance(maturity_date, strike, obs_lag, extrapolate)
    }
}

/// Constant year-on-year optionlet volatility surface
/// (`QuantLib::ConstantYoYOptionletVolatility`).
#[derive(Clone)]
pub struct ConstantYoYOptionletVolatility {
    header: TermStructureHeader,
    params: InflationVolParams,
    vol_type: VolatilityType,
    displacement: Real,
    volatility: Arc<dyn Quote>,
    min_strike: Rate,
    max_strike: Rate,
}

impl std::fmt::Debug for ConstantYoYOptionletVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstantYoYOptionletVolatility")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.params.observation_lag)
            .field("frequency", &self.params.frequency)
            .field("index_is_interpolated", &self.params.index_is_interpolated)
            .field("vol_type", &self.vol_type)
            .field("displacement", &self.displacement)
            .field("min_strike", &self.min_strike)
            .field("max_strike", &self.max_strike)
            .finish_non_exhaustive()
    }
}

impl ConstantYoYOptionletVolatility {
    /// Creates a `ConstantYoYOptionletVolatility` from an evaluation date and settlement days
    /// using a constant scalar `volatility`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days(
        volatility: Volatility,
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        min_strike: Rate,
        max_strike: Rate,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            Arc::new(SimpleQuote::new(volatility)),
            eval_date,
            settlement_days,
            calendar,
            bdc,
            day_counter,
            observation_lag,
            frequency,
            index_is_interpolated,
            min_strike,
            max_strike,
            vol_type,
            displacement,
        )
    }

    /// Creates a `ConstantYoYOptionletVolatility` from an evaluation date and settlement days
    /// using a [`Quote`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days_with_quote(
        volatility: Arc<dyn Quote>,
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        min_strike: Rate,
        max_strike: Rate,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Result<Self> {
        ql_require!(
            close_enough(displacement, 0.0) || close_enough(displacement, 1.0),
            "YoYOptionletVolatilitySurface: displacement ({displacement}) must be 0 or 1"
        );
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self {
            header,
            params: InflationVolParams {
                bdc,
                observation_lag,
                frequency,
                index_is_interpolated,
                base_level: None,
            },
            vol_type,
            displacement,
            volatility,
            min_strike,
            max_strike,
        })
    }

    /// Creates a `ConstantYoYOptionletVolatility` with a fixed `reference_date`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        volatility: Volatility,
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        min_strike: Rate,
        max_strike: Rate,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Result<Self> {
        ql_require!(
            close_enough(displacement, 0.0) || close_enough(displacement, 1.0),
            "YoYOptionletVolatilitySurface: displacement ({displacement}) must be 0 or 1"
        );
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        Ok(Self {
            header,
            params: InflationVolParams {
                bdc,
                observation_lag,
                frequency,
                index_is_interpolated,
                base_level: None,
            },
            vol_type,
            displacement,
            volatility: Arc::new(SimpleQuote::new(volatility)),
            min_strike,
            max_strike,
        })
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(ConstantYoYOptionletVolatility);

impl VolatilityTermStructure for ConstantYoYOptionletVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.params.bdc
    }

    fn min_strike(&self) -> Rate {
        self.min_strike
    }

    fn max_strike(&self) -> Rate {
        self.max_strike
    }
}

impl YoYOptionletVolatilitySurface for ConstantYoYOptionletVolatility {
    fn volatility_impl(&self, _length: Time, _strike: Rate) -> Result<Volatility> {
        self.volatility.value()
    }

    fn observation_lag(&self) -> Period {
        self.params.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.params.frequency
    }

    fn index_is_interpolated(&self) -> bool {
        self.params.index_is_interpolated
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn displacement(&self) -> Real {
        self.displacement
    }

    fn base_level(&self) -> Result<Volatility> {
        self.params
            .base_level
            .ok_or_else(|| QlError::MissingData("Base volatility, for baseDate(), not set.".into()))
    }
}

/// Zero-inflation (CPI/RPI/HICP) volatility surface (`QuantLib::CPIVolatilitySurface`).
pub trait CPIVolatilitySurface: VolatilityTermStructure {
    /// Implements the volatility surface lookup for `length` and `strike`.
    fn volatility_impl(&self, length: Time, strike: Rate) -> Result<Volatility>;

    /// Returns the default observation lag.
    fn observation_lag(&self) -> Period;

    /// Returns the inflation index frequency.
    fn frequency(&self) -> Frequency;

    /// Returns `true` if the underlying index is interpolated.
    fn index_is_interpolated(&self) -> bool;

    /// Returns the base volatility level for `base_date()`, if set.
    fn base_level(&self) -> Result<Volatility> {
        Err(QlError::MissingData(
            "Base volatility, for baseDate(), not set.".into(),
        ))
    }

    /// Returns the surface base date (in the past due to observation lag).
    fn base_date(&self) -> Result<Date> {
        inflation_vol_base_date(
            self.reference_date(),
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
        )
    }

    /// Returns the year fraction from [`Self::base_date`] to the effective date of `date`.
    fn time_from_base(&self, date: Date, obs_lag: Period) -> Result<Time> {
        let use_date = inflation_vol_effective_date(
            date,
            obs_lag,
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
        )?;
        Ok(self
            .day_counter()
            .year_fraction(self.base_date()?, use_date))
    }

    /// Validates date and strike range against `base_date()` and `max_date()`.
    fn check_cpi_range(&self, d: Date, strike: Rate, extrapolate: bool) -> Result<()> {
        inflation_vol_check_range(self, self.base_date()?, d, strike, extrapolate)
    }

    /// Validates time and strike range against `base_date()` and `max_time()`.
    fn check_cpi_range_time(&self, t: Time, strike: Rate, extrapolate: bool) -> Result<()> {
        inflation_vol_check_range_time(self, self.base_date()?, t, strike, extrapolate)
    }

    /// Returns the volatility for `maturity_date`, `strike`, and `obs_lag`.
    fn volatility(
        &self,
        maturity_date: Date,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Volatility> {
        inflation_vol_lookup(
            self,
            self.base_date()?,
            self.observation_lag(),
            self.frequency(),
            self.index_is_interpolated(),
            maturity_date,
            strike,
            obs_lag,
            extrapolate,
            |t, k| self.volatility_impl(t, k),
        )
    }

    /// Returns the volatility for `option_tenor`, `strike`, and `obs_lag`.
    fn volatility_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let maturity_date = self.option_date_from_tenor(option_tenor)?;
        self.volatility(maturity_date, strike, obs_lag, extrapolate)
    }

    /// Returns the volatility for `time` and `strike` directly.
    fn volatility_time(&self, time: Time, strike: Rate) -> Result<Volatility> {
        self.volatility_impl(time, strike)
    }

    /// Returns total integrated variance for `exercise_date`, `strike`, and `obs_lag`.
    fn total_variance(
        &self,
        exercise_date: Date,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Real> {
        let vol = self.volatility(exercise_date, strike, obs_lag, extrapolate)?;
        let t = self.time_from_base(exercise_date, obs_lag)?;
        Ok(vol * vol * t)
    }

    /// Returns total integrated variance for `option_tenor`, `strike`, and `obs_lag`.
    fn total_variance_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        obs_lag: Period,
        extrapolate: bool,
    ) -> Result<Real> {
        let maturity_date = self.option_date_from_tenor(option_tenor)?;
        self.total_variance(maturity_date, strike, obs_lag, extrapolate)
    }
}

/// Constant CPI volatility surface (`QuantLib::ConstantCPIVolatility`).
#[derive(Clone)]
pub struct ConstantCPIVolatility {
    header: TermStructureHeader,
    params: InflationVolParams,
    volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for ConstantCPIVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstantCPIVolatility")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.params.observation_lag)
            .field("frequency", &self.params.frequency)
            .field("index_is_interpolated", &self.params.index_is_interpolated)
            .finish_non_exhaustive()
    }
}

impl ConstantCPIVolatility {
    /// Creates a `ConstantCPIVolatility` from an evaluation date and settlement days
    /// using a scalar `volatility`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days(
        volatility: Volatility,
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            Arc::new(SimpleQuote::new(volatility)),
            eval_date,
            settlement_days,
            calendar,
            bdc,
            day_counter,
            observation_lag,
            frequency,
            index_is_interpolated,
        )
    }

    /// Creates a `ConstantCPIVolatility` from an evaluation date and settlement days
    /// using a [`Quote`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days_with_quote(
        volatility: Arc<dyn Quote>,
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self {
            header,
            params: InflationVolParams {
                bdc,
                observation_lag,
                frequency,
                index_is_interpolated,
                base_level: None,
            },
            volatility,
        })
    }

    /// Creates a `ConstantCPIVolatility` with a fixed `reference_date`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        volatility: Volatility,
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            params: InflationVolParams {
                bdc,
                observation_lag,
                frequency,
                index_is_interpolated,
                base_level: None,
            },
            volatility: Arc::new(SimpleQuote::new(volatility)),
        }
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(ConstantCPIVolatility);

impl VolatilityTermStructure for ConstantCPIVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.params.bdc
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl CPIVolatilitySurface for ConstantCPIVolatility {
    fn volatility_impl(&self, _length: Time, _strike: Rate) -> Result<Volatility> {
        self.volatility.value()
    }

    fn observation_lag(&self) -> Period {
        self.params.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.params.frequency
    }

    fn index_is_interpolated(&self) -> bool {
        self.params.index_is_interpolated
    }

    fn base_level(&self) -> Result<Volatility> {
        self.params
            .base_level
            .ok_or_else(|| QlError::MissingData("Base volatility, for baseDate(), not set.".into()))
    }
}
