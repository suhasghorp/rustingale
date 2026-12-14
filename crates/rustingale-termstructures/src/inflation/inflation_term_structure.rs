//! Inflation term-structure base traits and date utilities matching
//! `ql/termstructures/inflationtermstructure.hpp` and
//! `ql/termstructures/inflationtermstructure.cpp`.

use crate::inflation::seasonality::Seasonality;
use crate::termstructure::TermStructure;
use rustingale_core::{QlError, Rate, Result, Time, ql_require};
use rustingale_time::{Date, DayCounter, Frequency, Month, Period, TimeUnit};
use std::sync::Arc;

/// Returns the `(start, end)` dates of the inflation period containing `d`
/// for the given `frequency` (`QuantLib::inflationPeriod`).
pub fn inflation_period(d: Date, frequency: Frequency) -> Result<(Date, Date)> {
    let month = d.month().number();
    let year = d.year();

    let (start_month, end_month) = match frequency {
        Frequency::Annual
        | Frequency::Semiannual
        | Frequency::EveryFourthMonth
        | Frequency::Quarterly
        | Frequency::Bimonthly => {
            let n_months = 12 / frequency.as_i32();
            let start = month - (month - 1) % n_months;
            let end = start + n_months - 1;
            (Month::from_number(start)?, Month::from_number(end)?)
        }
        Frequency::Monthly => (d.month(), d.month()),
        _ => {
            return Err(QlError::InvalidArgument(format!(
                "frequency not handled in inflation_period: {frequency}"
            )));
        }
    };

    let start = Date::new(1, start_month, year)?;
    let end = Date::new(1, end_month, year)?.end_of_month();
    Ok((start, end))
}

/// Returns the year fraction between `d1` and `d2` according to `frequency`,
/// `index_is_interpolated`, and `day_counter` (`QuantLib::inflationYearFraction`).
pub fn inflation_year_fraction(
    frequency: Frequency,
    index_is_interpolated: bool,
    day_counter: &DayCounter,
    d1: Date,
    d2: Date,
) -> Result<Time> {
    if index_is_interpolated {
        Ok(day_counter.year_fraction(d1, d2))
    } else {
        let lim_d1 = inflation_period(d1, frequency)?;
        let lim_d2 = inflation_period(d2, frequency)?;
        Ok(day_counter.year_fraction(lim_d1.0, lim_d2.0))
    }
}

/// Base interface for inflation term structures (`QuantLib::InflationTermStructure`).
pub trait InflationTermStructure: TermStructure {
    /// Returns the inflation index frequency.
    fn frequency(&self) -> Frequency;

    /// Returns the base inflation rate, if available.
    fn base_rate(&self) -> Result<Rate>;

    /// Returns the minimum (base) date for which information is available.
    fn base_date(&self) -> Date;

    /// Returns the optional seasonality adjustment attached to this curve.
    fn seasonality(&self) -> Option<&Arc<dyn Seasonality>>;

    /// Returns `true` if a seasonality adjustment is attached.
    fn has_seasonality(&self) -> bool {
        self.seasonality().is_some()
    }

    /// Upcasts `&self` to `&dyn InflationTermStructure` (compatible with Rust 1.85 MSRV).
    fn as_inflation_term_structure(&self) -> &dyn InflationTermStructure;

    /// Validates that date `d` lies within `[base_date, max_date]` unless extrapolated.
    fn check_inflation_range(&self, d: Date, extrapolate: bool) -> Result<()> {
        let base = self.base_date();
        if d < base {
            return Err(QlError::OutOfRange(format!(
                "date ({d}) is before base date ({base})"
            )));
        }
        let max_d = self.max_date();
        if !extrapolate && !self.allows_extrapolation() && d > max_d {
            return Err(QlError::OutOfRange(format!(
                "date ({d}) is past max curve date ({max_d})"
            )));
        }
        Ok(())
    }

    /// Validates that time `t` lies within `[time_from_reference(base_date), max_time]`
    /// unless extrapolated.
    fn check_inflation_range_time(&self, t: Time, extrapolate: bool) -> Result<()> {
        let base_t = self.time_from_reference(self.base_date());
        ql_require!(t >= base_t, "time ({t}) is before base date");
        let max_t = self.max_time();
        if !extrapolate && !self.allows_extrapolation() && t > max_t {
            return Err(QlError::OutOfRange(format!(
                "time ({t}) is past max curve time ({max_t})"
            )));
        }
        Ok(())
    }
}

/// Interface for zero-coupon inflation term structures (`QuantLib::ZeroInflationTermStructure`).
pub trait ZeroInflationTermStructure: InflationTermStructure {
    /// Calculates the unadjusted zero-coupon inflation rate at time `t`.
    fn zero_rate_impl(&self, t: Time) -> Result<Rate>;

    /// An owned copy of this curve as it stands, for bootstrap helpers that
    /// forecast through an index and so need the curve behind an `Arc`
    /// while it is being bootstrapped (C++ links a handle to the curve
    /// itself instead). `None` (the default) when the curve cannot be
    /// copied.
    fn snapshot(&self) -> Option<Arc<dyn ZeroInflationTermStructure>> {
        None
    }

    /// Returns the zero-coupon inflation rate for date `d` (with 0-day lag).
    fn zero_rate(&self, d: Date, extrapolate: bool) -> Result<Rate> {
        self.zero_rate_with_lag(d, Period::new(0, TimeUnit::Days), false, extrapolate)
    }

    /// Returns the zero-coupon inflation rate for date `d` with observation lag `inst_obs_lag`
    /// and optional linear interpolation across the inflation period.
    fn zero_rate_with_lag(
        &self,
        d: Date,
        inst_obs_lag: Period,
        force_linear_interpolation: bool,
        extrapolate: bool,
    ) -> Result<Rate> {
        let use_lag = if inst_obs_lag == Period::new(-1, TimeUnit::Days) {
            Period::new(0, TimeUnit::Days)
        } else {
            inst_obs_lag
        };
        let d_lagged = d.checked_sub_period(use_lag)?;
        let mut rate = if force_linear_interpolation {
            let (p_start, p_end) = inflation_period(d_lagged, self.frequency())?;
            let p_next = p_end.checked_add_days(1)?;
            let dp = Date::days_between(p_start, p_next);
            let dt = Date::days_between(p_start, d_lagged);
            self.check_inflation_range(d_lagged, extrapolate)?;
            let t1 = self.time_from_reference(p_start);
            let t2 = self.time_from_reference(p_next);
            let z1 = self.zero_rate_impl(t1)?;
            let z2 = self.zero_rate_impl(t2)?;
            z1 + (z2 - z1) * (dt / dp)
        } else {
            let (p_start, _) = inflation_period(d_lagged, self.frequency())?;
            self.check_inflation_range(p_start, extrapolate)?;
            let t = self.time_from_reference(p_start);
            self.zero_rate_impl(t)?
        };

        if let Some(seas) = self.seasonality() {
            rate = seas.correct_zero_rate(d_lagged, rate, self.as_inflation_term_structure())?;
        }
        Ok(rate)
    }

    /// Returns the zero-coupon inflation rate at year fraction `t` (no lag/seasonality).
    fn zero_rate_time(&self, t: Time, extrapolate: bool) -> Result<Rate> {
        self.check_inflation_range_time(t, extrapolate)?;
        self.zero_rate_impl(t)
    }
}

/// Interface for year-on-year inflation term structures (`QuantLib::YoYInflationTermStructure`).
pub trait YoYInflationTermStructure: InflationTermStructure {
    /// Calculates the unadjusted year-on-year inflation rate at time `t`.
    fn yoy_rate_impl(&self, t: Time) -> Result<Rate>;

    /// An owned copy of this curve as it stands, for bootstrap helpers (see
    /// [`ZeroInflationTermStructure::snapshot`]); `None` by default.
    fn snapshot(&self) -> Option<Arc<dyn YoYInflationTermStructure>> {
        None
    }

    /// Returns the year-on-year inflation rate for date `d` (with 0-day lag).
    fn yoy_rate(&self, d: Date, extrapolate: bool) -> Result<Rate> {
        self.yoy_rate_with_lag(d, Period::new(0, TimeUnit::Days), false, extrapolate)
    }

    /// Returns the year-on-year inflation rate for date `d` with observation lag `inst_obs_lag`
    /// and optional linear interpolation across the inflation period.
    fn yoy_rate_with_lag(
        &self,
        d: Date,
        inst_obs_lag: Period,
        force_linear_interpolation: bool,
        extrapolate: bool,
    ) -> Result<Rate> {
        let use_lag = if inst_obs_lag == Period::new(-1, TimeUnit::Days) {
            Period::new(0, TimeUnit::Days)
        } else {
            inst_obs_lag
        };
        let d_lagged = d.checked_sub_period(use_lag)?;
        let mut rate = if force_linear_interpolation {
            let (p_start, p_end) = inflation_period(d_lagged, self.frequency())?;
            let p_next = p_end.checked_add_days(1)?;
            let dp = Date::days_between(p_start, p_next);
            let dt = Date::days_between(p_start, d_lagged);
            self.check_inflation_range(d_lagged, extrapolate)?;
            let t1 = self.time_from_reference(p_start);
            let t2 = self.time_from_reference(p_next);
            let y1 = self.yoy_rate_impl(t1)?;
            let y2 = self.yoy_rate_impl(t2)?;
            y1 + (y2 - y1) * (dt / dp)
        } else {
            let (p_start, _) = inflation_period(d_lagged, self.frequency())?;
            self.check_inflation_range(p_start, extrapolate)?;
            let t = self.time_from_reference(p_start);
            self.yoy_rate_impl(t)?
        };

        if let Some(seas) = self.seasonality() {
            rate = seas.correct_yoy_rate(d_lagged, rate, self.as_inflation_term_structure())?;
        }
        Ok(rate)
    }

    /// Returns the year-on-year inflation rate at year fraction `t` (no lag/seasonality).
    fn yoy_rate_time(&self, t: Time, extrapolate: bool) -> Result<Rate> {
        self.check_inflation_range_time(t, extrapolate)?;
        self.yoy_rate_impl(t)
    }
}

/// Shared metadata stored by concrete inflation term structures.
#[derive(Clone)]
pub(crate) struct InflationHeader {
    pub(crate) frequency: Frequency,
    pub(crate) base_rate: Option<Rate>,
    pub(crate) base_date: Date,
    pub(crate) seasonality: Option<Arc<dyn Seasonality>>,
}

impl std::fmt::Debug for InflationHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InflationHeader")
            .field("frequency", &self.frequency)
            .field("base_rate", &self.base_rate)
            .field("base_date", &self.base_date)
            .field("has_seasonality", &self.seasonality.is_some())
            .finish()
    }
}

/// Validates and stores optional seasonality on an inflation curve.
pub(crate) fn validate_seasonality(
    seasonality: Option<&Arc<dyn Seasonality>>,
    ts: &dyn InflationTermStructure,
) -> Result<()> {
    if let Some(seas) = seasonality {
        ql_require!(
            seas.is_consistent(ts)?,
            "seasonality inconsistent with inflation term structure"
        );
    }
    Ok(())
}

/// Implements [`InflationTermStructure`] for a concrete struct storing
/// `inflation: InflationHeader`.
macro_rules! impl_inflation_term_structure_boilerplate {
    ($name:ty) => {
        impl crate::inflation::inflation_term_structure::InflationTermStructure for $name {
            fn frequency(&self) -> rustingale_time::Frequency {
                self.inflation.frequency
            }

            fn base_rate(&self) -> rustingale_core::Result<rustingale_core::Rate> {
                self.inflation.base_rate.ok_or_else(|| {
                    rustingale_core::QlError::MissingData("base rate not available".into())
                })
            }

            fn base_date(&self) -> rustingale_time::Date {
                self.inflation.base_date
            }

            fn seasonality(
                &self,
            ) -> Option<&std::sync::Arc<dyn crate::inflation::seasonality::Seasonality>> {
                self.inflation.seasonality.as_ref()
            }

            fn as_inflation_term_structure(
                &self,
            ) -> &dyn crate::inflation::inflation_term_structure::InflationTermStructure {
                self
            }
        }
    };
}

pub(crate) use impl_inflation_term_structure_boilerplate;
