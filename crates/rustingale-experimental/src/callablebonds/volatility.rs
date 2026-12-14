//! Volatilities of callable bonds' forward yields
//! (`ql/experimental/callablebonds/callablebondvolstructure.{hpp,cpp}` and
//! `callablebondconstantvol.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    QL_MAX_REAL, QL_MIN_REAL, Quote, Rate, Real, Result, Time, Volatility, ql_require,
};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::{
    FlatSmileSection, SmileSection, TermStructure, TermStructureHeader, VolatilityTermStructure,
    VolatilityType,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};

/// Volatilities by option time, length of the bond after it and strike
/// (`QuantLib::CallableBondVolatilityStructure`).
pub trait CallableBondVolatilityStructure: VolatilityTermStructure {
    /// The longest bond the volatilities cover.
    fn max_bond_tenor(&self) -> Period;

    /// The volatility, within range.
    ///
    /// # Errors
    /// Returns an error if the volatility is not available.
    fn volatility_impl(
        &self,
        option_time: Time,
        bond_length: Time,
        strike: Rate,
    ) -> Result<Volatility>;

    /// The smile, within range.
    ///
    /// # Errors
    /// Returns an error if the volatilities are not available.
    fn smile_section_impl(
        &self,
        option_time: Time,
        bond_length: Time,
    ) -> Result<Arc<dyn SmileSection>>;

    /// The length of the longest bond the volatilities cover.
    ///
    /// # Errors
    /// Returns an error if that bond matures after the last valid date.
    fn max_bond_length(&self) -> Result<Time> {
        let end = self
            .reference_date()
            .checked_add_period(self.max_bond_tenor())?;
        Ok(self.time_from_reference(end))
    }

    /// The option time and bond length of a bond of `bond_tenor` after
    /// `option_date`.
    ///
    /// # Errors
    /// Returns an error if the tenor is not positive or the bond matures
    /// after the last valid date.
    fn convert_dates(&self, option_date: Date, bond_tenor: Period) -> Result<(Time, Time)> {
        let end = option_date.checked_add_period(bond_tenor)?;
        ql_require!(
            end > option_date,
            "negative bond tenor ({bond_tenor}) given"
        );
        Ok((
            self.time_from_reference(option_date),
            self.day_counter().year_fraction(option_date, end),
        ))
    }

    /// The volatility for an option on a bond of `bond_length`.
    ///
    /// # Errors
    /// Returns an error if the arguments are out of range and extrapolation
    /// is not allowed, or if the volatility is not available.
    fn volatility(
        &self,
        option_time: Time,
        bond_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_range_time(option_time, extrapolate)?;
        ql_require!(
            bond_length >= 0.0,
            "negative bond length ({bond_length}) given"
        );
        if !(extrapolate || self.allows_extrapolation()) {
            let max_length = self.max_bond_length()?;
            ql_require!(
                bond_length <= max_length,
                "bond length ({bond_length}) is past max curve bond length ({max_length})"
            );
        }
        self.check_strike(strike, extrapolate)?;
        self.volatility_impl(option_time, bond_length, strike)
    }

    /// The volatility for an option on `option_date` on a bond of
    /// `bond_tenor`.
    ///
    /// # Errors
    /// See [`Self::volatility`].
    fn volatility_date(
        &self,
        option_date: Date,
        bond_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let (option_time, bond_length) = self.convert_dates(option_date, bond_tenor)?;
        self.volatility(option_time, bond_length, strike, extrapolate)
    }

    /// The variance of the forward yield up to `option_time`.
    ///
    /// # Errors
    /// See [`Self::volatility`].
    fn black_variance(
        &self,
        option_time: Time,
        bond_length: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let volatility = self.volatility(option_time, bond_length, strike, extrapolate)?;
        Ok(volatility * volatility * option_time)
    }

    /// The smile for an option on `option_date` on a bond of `bond_tenor`.
    ///
    /// # Errors
    /// Returns an error if the tenor is not positive or the volatilities
    /// are not available.
    fn smile_section(
        &self,
        option_date: Date,
        bond_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        let (option_time, bond_length) = self.convert_dates(option_date, bond_tenor)?;
        self.smile_section_impl(option_time, bond_length)
    }
}

/// The same volatility for all options, bonds and strikes
/// (`QuantLib::CallableBondConstantVolatility`).
#[derive(Clone)]
pub struct CallableBondConstantVolatility {
    header: TermStructureHeader,
    volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for CallableBondConstantVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallableBondConstantVolatility")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

impl CallableBondConstantVolatility {
    /// The volatility quoted by `volatility`, in `day_counter` time from
    /// `reference_date`.
    pub fn with_quote(
        reference_date: Date,
        calendar: Calendar,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            volatility,
        }
    }
}

impl Extrapolator for CallableBondConstantVolatility {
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

impl TermStructure for CallableBondConstantVolatility {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }
}

impl VolatilityTermStructure for CallableBondConstantVolatility {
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

impl CallableBondVolatilityStructure for CallableBondConstantVolatility {
    fn max_bond_tenor(&self) -> Period {
        Period::new(100, TimeUnit::Years)
    }

    fn volatility_impl(&self, _: Time, _: Time, _: Rate) -> Result<Volatility> {
        self.volatility.value()
    }

    fn smile_section_impl(&self, option_time: Time, _: Time) -> Result<Arc<dyn SmileSection>> {
        Ok(Arc::new(FlatSmileSection::from_time(
            option_time,
            self.volatility.value()?,
            self.day_counter().clone(),
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )?))
    }
}
