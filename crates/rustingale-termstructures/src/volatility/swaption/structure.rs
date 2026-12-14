//! Base swaption volatility traits and discrete tenor/date grids matching
//! `ql/termstructures/volatility/swaption/swaptionvolstructure.{hpp,cpp}` and
//! `ql/termstructures/volatility/swaption/swaptionvoldiscrete.{hpp,cpp}`.

use crate::volatility::smile_section::SmileSection;
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{QlError, Rate, Real, Result, Rounding, Time, Volatility, ql_require};
use rustingale_math::interpolations::{Extrapolator, Interpolation, Interpolator, Linear};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, SerialNumber, TimeUnit,
};
use std::sync::Arc;

/// Base interface for swaption volatility term structures
/// (`QuantLib::SwaptionVolatilityStructure`).
pub trait SwaptionVolatilityStructure: VolatilityTermStructure {
    /// Returns the largest swap tenor for which the term structure can return volatilities.
    fn max_swap_tenor(&self) -> Period;

    /// Implements smile section lookup at `(option_time, swap_length)`.
    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>>;

    /// Implements volatility lookup at `(option_time, swap_length, strike)`.
    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility>;

    /// Returns this structure as a [`SwaptionVolatilityDiscrete`] if it exposes discrete grids.
    fn as_discrete(&self) -> Option<&dyn SwaptionVolatilityDiscrete> {
        None
    }

    /// Returns the volatility quoting convention (`ShiftedLognormal` or `Normal`).
    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::ShiftedLognormal
    }

    /// Implements smile section lookup at `(option_date, swap_tenor)`.
    fn smile_section_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        self.smile_section_impl(
            self.time_from_reference(option_date),
            self.swap_length(swap_tenor)?,
        )
    }

    /// Implements volatility lookup at `(option_date, swap_tenor, strike)`.
    fn volatility_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
    ) -> Result<Volatility> {
        self.volatility_impl(
            self.time_from_reference(option_date),
            self.swap_length(swap_tenor)?,
            strike,
        )
    }

    /// Implements shift lookup at `(option_date, swap_tenor)`.
    fn shift_date_impl(&self, option_date: Date, swap_tenor: Period) -> Result<Real> {
        self.shift_impl(
            self.time_from_reference(option_date),
            self.swap_length(swap_tenor)?,
        )
    }

    /// Implements shift lookup at `(option_time, swap_length)`.
    fn shift_impl(&self, _option_time: Time, _swap_length: Time) -> Result<Real> {
        ql_require!(
            self.volatility_type() == VolatilityType::ShiftedLognormal,
            "shift parameter only makes sense for lognormal volatilities"
        );
        Ok(0.0)
    }

    /// Converts a swap `Period` into a year-denominated swap length (`Time`).
    fn swap_length(&self, swap_tenor: Period) -> Result<Time> {
        ql_require!(
            swap_tenor.length() > 0,
            "non-positive swap tenor ({swap_tenor}) given"
        );
        match swap_tenor.units() {
            TimeUnit::Months => Ok(Real::from(swap_tenor.length()) / 12.0),
            TimeUnit::Years => Ok(Real::from(swap_tenor.length())),
            other => Err(QlError::InvalidArgument(format!(
                "invalid Time Unit ({other}) for swap length"
            ))),
        }
    }

    /// Converts a swap `(start, end)` date pair into a rounded year-denominated swap length.
    fn swap_length_dates(&self, start: Date, end: Date) -> Result<Time> {
        ql_require!(
            end > start,
            "swap end date ({end}) must be greater than start ({start})"
        );
        let result = Real::from(end - start) / 365.25 * 12.0;
        let rounded = Rounding::closest(0).round(result);
        Ok(rounded / 12.0)
    }

    /// Returns the largest swap length (in years) supported by this structure.
    fn max_swap_length(&self) -> Result<Time> {
        self.swap_length(self.max_swap_tenor())
    }

    /// Validates that `swap_tenor` is positive and within `max_swap_tenor` unless extrapolated.
    fn check_swap_tenor(&self, swap_tenor: Period, extrapolate: bool) -> Result<()> {
        ql_require!(
            swap_tenor.length() > 0,
            "non-positive swap tenor ({swap_tenor}) given"
        );
        let max_tenor = self.max_swap_tenor();
        ql_require!(
            extrapolate || self.allows_extrapolation() || swap_tenor <= max_tenor,
            "swap tenor ({swap_tenor}) is past max tenor ({max_tenor})"
        );
        Ok(())
    }

    /// Validates that `swap_length` is positive and within `max_swap_length` unless extrapolated.
    fn check_swap_length(&self, swap_length: Time, extrapolate: bool) -> Result<()> {
        ql_require!(
            swap_length > 0.0,
            "non-positive swap length ({swap_length}) given"
        );
        let max_len = self.max_swap_length()?;
        ql_require!(
            extrapolate || self.allows_extrapolation() || swap_length <= max_len,
            "swap tenor ({swap_length}) is past max tenor ({max_len})"
        );
        Ok(())
    }

    /// Returns the volatility for `(option_tenor, swap_tenor, strike)`.
    fn volatility_tenor(
        &self,
        option_tenor: Period,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.volatility(option_date, swap_tenor, strike, extrapolate)
    }

    /// Returns the volatility for `(option_date, swap_tenor, strike)`.
    fn volatility(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.volatility_date_impl(option_date, swap_tenor, strike)
    }

    /// Returns the volatility for `(option_time, swap_tenor, strike)`.
    fn volatility_time(
        &self,
        option_time: Time,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        let length = self.swap_length(swap_tenor)?;
        self.volatility_impl(option_time, length, strike)
    }

    /// Returns the volatility for `(option_tenor, swap_length, strike)`.
    fn volatility_tenor_length(
        &self,
        option_tenor: Period,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.volatility_date_length(option_date, swap_length, strike, extrapolate)
    }

    /// Returns the volatility for `(option_date, swap_length, strike)`.
    fn volatility_date_length(
        &self,
        option_date: Date,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        let option_time = self.time_from_reference(option_date);
        self.volatility_impl(option_time, swap_length, strike)
    }

    /// Returns the volatility for `(option_time, swap_length, strike)`.
    fn volatility_time_length(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.volatility_impl(option_time, swap_length, strike)
    }

    /// Returns the Black variance for `(option_tenor, swap_tenor, strike)`.
    fn black_variance_tenor(
        &self,
        option_tenor: Period,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.black_variance(option_date, swap_tenor, strike, extrapolate)
    }

    /// Returns the Black variance for `(option_date, swap_tenor, strike)`.
    fn black_variance(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let v = self.volatility(option_date, swap_tenor, strike, extrapolate)?;
        let option_time = self.time_from_reference(option_date);
        Ok(v * v * option_time)
    }

    /// Returns the Black variance for `(option_time, swap_tenor, strike)`.
    fn black_variance_time(
        &self,
        option_time: Time,
        swap_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let v = self.volatility_time(option_time, swap_tenor, strike, extrapolate)?;
        Ok(v * v * option_time)
    }

    /// Returns the Black variance for `(option_tenor, swap_length, strike)`.
    fn black_variance_tenor_length(
        &self,
        option_tenor: Period,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.black_variance_date_length(option_date, swap_length, strike, extrapolate)
    }

    /// Returns the Black variance for `(option_date, swap_length, strike)`.
    fn black_variance_date_length(
        &self,
        option_date: Date,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let v = self.volatility_date_length(option_date, swap_length, strike, extrapolate)?;
        let option_time = self.time_from_reference(option_date);
        Ok(v * v * option_time)
    }

    /// Returns the Black variance for `(option_time, swap_length, strike)`.
    fn black_variance_time_length(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let v = self.volatility_time_length(option_time, swap_length, strike, extrapolate)?;
        Ok(v * v * option_time)
    }

    /// Returns the shift for `(option_tenor, swap_tenor)`.
    fn shift_tenor(
        &self,
        option_tenor: Period,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<Real> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.shift(option_date, swap_tenor, extrapolate)
    }

    /// Returns the shift for `(option_date, swap_tenor)`.
    fn shift(&self, option_date: Date, swap_tenor: Period, extrapolate: bool) -> Result<Real> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        self.shift_date_impl(option_date, swap_tenor)
    }

    /// Returns the shift for `(option_time, swap_tenor)`.
    fn shift_time(&self, option_time: Time, swap_tenor: Period, extrapolate: bool) -> Result<Real> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        let length = self.swap_length(swap_tenor)?;
        self.shift_impl(option_time, length)
    }

    /// Returns the shift for `(option_tenor, swap_length)`.
    fn shift_tenor_length(
        &self,
        option_tenor: Period,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Real> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.shift_date_length(option_date, swap_length, extrapolate)
    }

    /// Returns the shift for `(option_date, swap_length)`.
    fn shift_date_length(
        &self,
        option_date: Date,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Real> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        let option_time = self.time_from_reference(option_date);
        self.shift_impl(option_time, swap_length)
    }

    /// Returns the shift for `(option_time, swap_length)`.
    fn shift_time_length(
        &self,
        option_time: Time,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Real> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        self.shift_impl(option_time, swap_length)
    }

    /// Returns the smile section for `(option_tenor, swap_tenor)`.
    fn smile_section_tenor(
        &self,
        option_tenor: Period,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.smile_section(option_date, swap_tenor, extrapolate)
    }

    /// Returns the smile section for `(option_date, swap_tenor)`.
    fn smile_section(
        &self,
        option_date: Date,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        self.smile_section_date_impl(option_date, swap_tenor)
    }

    /// Returns the smile section for `(option_time, swap_tenor)`.
    fn smile_section_time(
        &self,
        option_time: Time,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        let length = self.swap_length(swap_tenor)?;
        self.smile_section_impl(option_time, length)
    }

    /// Returns the smile section for `(option_tenor, swap_length)`.
    fn smile_section_tenor_length(
        &self,
        option_tenor: Period,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_swap_length(swap_length, extrapolate)?;
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.check_range(option_date, extrapolate)?;
        self.smile_section_impl(self.time_from_reference(option_date), swap_length)
    }

    /// Returns the smile section for `(option_date, swap_length)`.
    fn smile_section_date_length(
        &self,
        option_date: Date,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        self.smile_section_impl(self.time_from_reference(option_date), swap_length)
    }

    /// Returns the smile section for `(option_time, swap_length)`.
    fn smile_section_time_length(
        &self,
        option_time: Time,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        self.smile_section_impl(option_time, swap_length)
    }
}

/// Discretized swaption volatility structure exposing option/swap tenor grids
/// (`QuantLib::SwaptionVolatilityDiscrete`).
pub trait SwaptionVolatilityDiscrete: SwaptionVolatilityStructure {
    /// Returns the discrete option tenors (empty if constructed directly from option dates).
    fn option_tenors(&self) -> &[Period];

    /// Returns the discrete option exercise dates.
    fn option_dates(&self) -> &[Date];

    /// Returns the discrete option exercise times.
    fn option_times(&self) -> &[Time];

    /// Returns the discrete swap tenors.
    fn swap_tenors(&self) -> &[Period];

    /// Returns the discrete swap lengths (in years).
    fn swap_lengths(&self) -> &[Time];

    /// Maps an `option_time` back to an approximate [`Date`] via piecewise-linear interpolation.
    fn option_date_from_time(&self, option_time: Time) -> Result<Date>;
}

/// Shared discrete tenor/date grid storage matching `QuantLib::SwaptionVolatilityDiscrete`.
#[derive(Debug, Clone)]
pub(crate) struct DiscreteSwaptionGrid {
    pub(crate) option_tenors: Vec<Period>,
    pub(crate) option_dates: Vec<Date>,
    pub(crate) option_times: Vec<Time>,
    pub(crate) option_interpolator: Interpolation,
    pub(crate) swap_tenors: Vec<Period>,
    pub(crate) swap_lengths: Vec<Time>,
}

impl DiscreteSwaptionGrid {
    pub(crate) fn from_tenors(
        option_tenors: &[Period],
        swap_tenors: &[Period],
        reference_date: Date,
        calendar: &Calendar,
        bdc: BusinessDayConvention,
        day_counter: &DayCounter,
    ) -> Result<Self> {
        check_option_tenors(option_tenors)?;
        check_swap_tenors(swap_tenors)?;

        let mut option_dates = Vec::with_capacity(option_tenors.len());
        for &tenor in option_tenors {
            option_dates.push(calendar.advance_period(reference_date, tenor, bdc, false)?);
        }

        let (option_times, option_interpolator) =
            build_option_times_and_interpolator(reference_date, &option_dates, day_counter)?;
        let swap_lengths = build_swap_lengths(swap_tenors)?;

        Ok(Self {
            option_tenors: option_tenors.to_vec(),
            option_dates,
            option_times,
            option_interpolator,
            swap_tenors: swap_tenors.to_vec(),
            swap_lengths,
        })
    }

    pub(crate) fn from_dates(
        option_dates: &[Date],
        swap_tenors: &[Period],
        reference_date: Date,
        day_counter: &DayCounter,
    ) -> Result<Self> {
        check_option_dates(option_dates, reference_date)?;
        check_swap_tenors(swap_tenors)?;

        let (option_times, option_interpolator) =
            build_option_times_and_interpolator(reference_date, option_dates, day_counter)?;
        let swap_lengths = build_swap_lengths(swap_tenors)?;

        Ok(Self {
            option_tenors: Vec::new(),
            option_dates: option_dates.to_vec(),
            option_times,
            option_interpolator,
            swap_tenors: swap_tenors.to_vec(),
            swap_lengths,
        })
    }

    pub(crate) fn option_date_from_time(&self, option_time: Time) -> Result<Date> {
        let serial_real = self
            .option_interpolator
            .value_with_extrapolation(option_time, true)?;
        Date::from_serial(serial_real as SerialNumber)
    }

    pub(crate) fn max_date(&self) -> Date {
        self.option_dates
            .last()
            .copied()
            .unwrap_or_else(Date::max_date)
    }

    pub(crate) fn max_swap_tenor(&self) -> Period {
        self.swap_tenors.last().copied().unwrap_or_default()
    }
}

fn check_option_tenors(option_tenors: &[Period]) -> Result<()> {
    ql_require!(!option_tenors.is_empty(), "empty option tenors");
    let zero = Period::new(0, TimeUnit::Days);
    ql_require!(
        option_tenors[0] > zero,
        "first option tenor is negative ({})",
        option_tenors[0]
    );
    for (i, w) in option_tenors.windows(2).enumerate() {
        ql_require!(
            w[1] > w[0],
            "non increasing option tenor: index {} is {}, index {} is {}",
            i,
            w[0],
            i + 1,
            w[1]
        );
    }
    Ok(())
}

fn check_option_dates(option_dates: &[Date], reference: Date) -> Result<()> {
    ql_require!(!option_dates.is_empty(), "empty option dates");
    ql_require!(
        option_dates[0] > reference,
        "first option date ({}) must be greater than reference date ({reference})",
        option_dates[0]
    );
    for (i, w) in option_dates.windows(2).enumerate() {
        ql_require!(
            w[1] > w[0],
            "non increasing option dates: index {} is {}, index {} is {}",
            i,
            w[0],
            i + 1,
            w[1]
        );
    }
    Ok(())
}

fn check_swap_tenors(swap_tenors: &[Period]) -> Result<()> {
    ql_require!(!swap_tenors.is_empty(), "empty swap tenors");
    let zero = Period::new(0, TimeUnit::Days);
    ql_require!(
        swap_tenors[0] > zero,
        "first swap tenor is negative ({})",
        swap_tenors[0]
    );
    for (i, w) in swap_tenors.windows(2).enumerate() {
        ql_require!(
            w[1] > w[0],
            "non increasing swap tenor: index {} is {}, index {} is {}",
            i,
            w[0],
            i + 1,
            w[1]
        );
    }
    Ok(())
}

fn build_option_times_and_interpolator(
    reference_date: Date,
    option_dates: &[Date],
    day_counter: &DayCounter,
) -> Result<(Vec<Time>, Interpolation)> {
    let n = option_dates.len();
    let mut option_times = Vec::with_capacity(n);
    let mut interp_times = Vec::with_capacity(n + 1);
    let mut interp_dates = Vec::with_capacity(n + 1);
    interp_times.push(0.0);
    interp_dates.push(Real::from(reference_date.serial_number()));

    for &d in option_dates {
        let t = day_counter.year_fraction(reference_date, d);
        option_times.push(t);
        interp_times.push(t);
        interp_dates.push(Real::from(d.serial_number()));
    }

    let mut option_interpolator = Linear.interpolate(interp_times, interp_dates)?;
    option_interpolator.enable_extrapolation();
    Ok((option_times, option_interpolator))
}

fn build_swap_lengths(swap_tenors: &[Period]) -> Result<Vec<Time>> {
    let mut swap_lengths = Vec::with_capacity(swap_tenors.len());
    for &p in swap_tenors {
        let len = match p.units() {
            TimeUnit::Months => Real::from(p.length()) / 12.0,
            TimeUnit::Years => Real::from(p.length()),
            other => {
                return Err(QlError::InvalidArgument(format!(
                    "invalid Time Unit ({other}) for swap length"
                )));
            }
        };
        swap_lengths.push(len);
    }
    Ok(swap_lengths)
}
