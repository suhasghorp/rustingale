//! Interfaces of at-the-money volatility curves and smile surfaces
//! (`ql/experimental/volatility/{blackatmvolcurve,blackvolsurface,equityfxvolsurface,interestratevolsurface}.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Time, Volatility, ql_require};
use rustingale_indexes::InterestRateIndex;
use rustingale_termstructures::volatility::{SmileSection, VolatilityTermStructure};
use rustingale_time::{BusinessDayConvention, Date, Period};

/// Curve of at-the-money Black volatilities, without smile
/// (`QuantLib::BlackAtmVolCurve`).
///
/// Every [`BlackVolSurface`] is one.
pub trait BlackAtmVolCurve: VolatilityTermStructure {
    /// The at-the-money volatility to time `t`, whose range has been
    /// checked: extrapolation is wanted.
    ///
    /// # Errors
    /// Returns an error if it cannot be computed.
    fn atm_vol_impl(&self, t: Time) -> Result<Volatility>;

    /// The at-the-money variance to time `t`, whose range has been checked.
    ///
    /// # Errors
    /// Returns an error if it cannot be computed.
    fn atm_variance_impl(&self, t: Time) -> Result<Real> {
        let vol = self.atm_vol_impl(t)?;
        Ok(vol * vol * t)
    }

    /// The at-the-money volatility to `maturity`.
    ///
    /// # Errors
    /// Returns an error if the date is out of range.
    fn atm_vol(&self, maturity: Date, extrapolate: bool) -> Result<Volatility> {
        self.atm_vol_time(self.time_from_reference(maturity), extrapolate)
    }

    /// The at-the-money volatility to time `t`.
    ///
    /// # Errors
    /// Returns an error if the time is out of range.
    fn atm_vol_time(&self, t: Time, extrapolate: bool) -> Result<Volatility> {
        self.check_range_time(t, extrapolate)?;
        self.atm_vol_impl(t)
    }

    /// The at-the-money volatility of options of tenor `option_tenor`.
    ///
    /// # Errors
    /// Returns an error if the option date is out of range.
    fn atm_vol_tenor(&self, option_tenor: Period, extrapolate: bool) -> Result<Volatility> {
        self.atm_vol(self.option_date_from_tenor(option_tenor)?, extrapolate)
    }

    /// The at-the-money variance to `maturity`.
    ///
    /// # Errors
    /// Returns an error if the date is out of range.
    fn atm_variance(&self, maturity: Date, extrapolate: bool) -> Result<Real> {
        self.atm_variance_time(self.time_from_reference(maturity), extrapolate)
    }

    /// The at-the-money variance to time `t`.
    ///
    /// # Errors
    /// Returns an error if the time is out of range.
    fn atm_variance_time(&self, t: Time, extrapolate: bool) -> Result<Real> {
        self.check_range_time(t, extrapolate)?;
        self.atm_variance_impl(t)
    }

    /// The at-the-money variance of options of tenor `option_tenor`.
    ///
    /// # Errors
    /// Returns an error if the option date is out of range.
    fn atm_variance_tenor(&self, option_tenor: Period, extrapolate: bool) -> Result<Real> {
        self.atm_variance(self.option_date_from_tenor(option_tenor)?, extrapolate)
    }
}

/// Surface of Black volatilities with a smile at each maturity
/// (`QuantLib::BlackVolSurface`).
///
/// It is also a [`BlackAtmVolCurve`], at the at-the-money level of its
/// smiles.
pub trait BlackVolSurface: VolatilityTermStructure {
    /// The smile at time `t`, whose range has been checked: extrapolation is
    /// wanted.
    ///
    /// # Errors
    /// Returns an error if it cannot be computed.
    fn smile_section_impl(&self, t: Time) -> Result<Arc<dyn SmileSection>>;

    /// The smile at `maturity`.
    ///
    /// # Errors
    /// Returns an error if the date is out of range.
    fn smile_section(&self, maturity: Date, extrapolate: bool) -> Result<Arc<dyn SmileSection>> {
        self.smile_section_time(self.time_from_reference(maturity), extrapolate)
    }

    /// The smile at time `t`.
    ///
    /// # Errors
    /// Returns an error if the time is out of range.
    fn smile_section_time(&self, t: Time, extrapolate: bool) -> Result<Arc<dyn SmileSection>> {
        self.check_range_time(t, extrapolate)?;
        self.smile_section_impl(t)
    }

    /// The smile of options of tenor `option_tenor`.
    ///
    /// # Errors
    /// Returns an error if the option date is out of range.
    fn smile_section_tenor(
        &self,
        option_tenor: Period,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.smile_section(self.option_date_from_tenor(option_tenor)?, extrapolate)
    }
}

impl<T: BlackVolSurface + ?Sized> BlackAtmVolCurve for T {
    fn atm_vol_impl(&self, t: Time) -> Result<Volatility> {
        let section = self.smile_section_impl(t)?;
        section.volatility(atm_level(section.as_ref())?)
    }

    fn atm_variance_impl(&self, t: Time) -> Result<Real> {
        let section = self.smile_section_impl(t)?;
        section.variance(atm_level(section.as_ref())?)
    }
}

fn atm_level(section: &dyn SmileSection) -> Result<Real> {
    section
        .atm_level()
        .ok_or_else(|| QlError::MissingData("the smile has no at-the-money level".into()))
}

/// Equity or FX volatility surface, whose at-the-money variances add up over
/// time (`QuantLib::EquityFXVolSurface`).
pub trait EquityFxVolSurface: BlackVolSurface {
    /// The at-the-money variance between two dates.
    ///
    /// # Errors
    /// Returns an error if the dates or the variances do not increase, or a
    /// date is out of range.
    fn atm_forward_variance(&self, start: Date, end: Date, extrapolate: bool) -> Result<Real> {
        ql_require!(start < end, "wrong dates");
        self.atm_forward_variance_time(
            self.time_from_reference(start),
            self.time_from_reference(end),
            extrapolate,
        )
    }

    /// The at-the-money variance between two times.
    ///
    /// # Errors
    /// Returns an error if the times or the variances do not increase, or a
    /// time is out of range.
    fn atm_forward_variance_time(&self, start: Time, end: Time, extrapolate: bool) -> Result<Real> {
        ql_require!(start < end, "wrong times");
        let before = self.atm_variance_time(start, extrapolate)?;
        let after = self.atm_variance_time(end, extrapolate)?;
        ql_require!(before < after, "non-increasing variances");
        Ok(after - before)
    }

    /// The at-the-money volatility between two dates.
    ///
    /// # Errors
    /// As [`atm_forward_variance`](Self::atm_forward_variance).
    fn atm_forward_vol(&self, start: Date, end: Date, extrapolate: bool) -> Result<Volatility> {
        ql_require!(start < end, "wrong dates");
        self.atm_forward_vol_time(
            self.time_from_reference(start),
            self.time_from_reference(end),
            extrapolate,
        )
    }

    /// The at-the-money volatility between two times.
    ///
    /// # Errors
    /// As [`atm_forward_variance_time`](Self::atm_forward_variance_time).
    fn atm_forward_vol_time(
        &self,
        start: Time,
        end: Time,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let variance = self.atm_forward_variance_time(start, end, extrapolate)?;
        Ok((variance / (end - start)).sqrt())
    }
}

/// Surface of the volatilities of an interest-rate index
/// (`QuantLib::InterestRateVolSurface`).
pub trait InterestRateVolSurface: BlackVolSurface {
    /// The index.
    fn index(&self) -> &Arc<dyn InterestRateIndex>;

    /// The fixing date of the index for an interest period starting
    /// `option_tenor` after the one fixed on the reference date.
    ///
    /// Implementations must return it from
    /// [`VolatilityTermStructure::option_date_from_tenor`] too. C++ only
    /// hides that method, so that smiles and volatilities asked by tenor are
    /// those of another date, counted on the calendar.
    ///
    /// # Errors
    /// Returns an error if the index cannot give the dates.
    fn optionlet_date_from_tenor(&self, option_tenor: Period) -> Result<Date> {
        let index = self.index();
        let today = index
            .fixing_calendar()
            .adjust(self.reference_date(), BusinessDayConvention::Following);
        index.fixing_date(index.value_date(today)?.checked_add_period(option_tenor)?)
    }
}
