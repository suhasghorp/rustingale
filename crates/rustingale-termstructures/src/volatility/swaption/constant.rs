//! Constant swaption volatility structure matching
//! `ql/termstructures/volatility/swaption/swaptionconstantvol.{hpp,cpp}`.

use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::smile_section::{FlatSmileSection, SmileSection};
use crate::volatility::swaption::structure::SwaptionVolatilityStructure;
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    Natural, QL_MAX_REAL, QL_MIN_REAL, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility,
    ql_require,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::sync::Arc;

/// Constant swaption volatility with no time-, swap-tenor-, or strike-dependence
/// (`QuantLib::ConstantSwaptionVolatility`).
#[derive(Clone)]
pub struct ConstantSwaptionVolatility {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    volatility: Arc<dyn Quote>,
    max_swap_tenor: Period,
    vol_type: VolatilityType,
    shift: Real,
}

impl std::fmt::Debug for ConstantSwaptionVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstantSwaptionVolatility")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .field("max_swap_tenor", &self.max_swap_tenor)
            .field("vol_type", &self.vol_type)
            .field("shift", &self.shift)
            .finish_non_exhaustive()
    }
}

impl ConstantSwaptionVolatility {
    /// Creates a `ConstantSwaptionVolatility` with a fixed `reference_date` and scalar `volatility`.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Volatility,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
    ) -> Self {
        Self::with_quote(
            reference_date,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            vol_type,
            shift,
        )
    }

    /// Creates a `ConstantSwaptionVolatility` with a fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            bdc,
            volatility,
            max_swap_tenor: Period::new(100, TimeUnit::Years),
            vol_type,
            shift,
        }
    }

    /// Creates a `ConstantSwaptionVolatility` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and scalar `volatility`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Volatility,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            vol_type,
            shift,
        )
    }

    /// Creates a `ConstantSwaptionVolatility` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a [`Quote`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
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
            max_swap_tenor: Period::new(100, TimeUnit::Years),
            vol_type,
            shift,
        })
    }

    /// Overrides the maximum supported swap tenor (defaults to `100Y`).
    #[must_use]
    pub const fn with_max_swap_tenor(mut self, max_swap_tenor: Period) -> Self {
        self.max_swap_tenor = max_swap_tenor;
        self
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(ConstantSwaptionVolatility);

impl VolatilityTermStructure for ConstantSwaptionVolatility {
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

impl SwaptionVolatilityStructure for ConstantSwaptionVolatility {
    fn max_swap_tenor(&self) -> Period {
        self.max_swap_tenor
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn smile_section_date_impl(
        &self,
        option_date: Date,
        _swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.volatility.value()?;
        Ok(Arc::new(FlatSmileSection::from_date(
            option_date,
            atm_vol,
            self.day_counter().clone(),
            self.reference_date(),
            None,
            self.vol_type,
            self.shift,
        )?))
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        _swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.volatility.value()?;
        Ok(Arc::new(FlatSmileSection::from_time(
            option_time,
            atm_vol,
            self.day_counter().clone(),
            None,
            self.vol_type,
            self.shift,
        )?))
    }

    fn volatility_date_impl(
        &self,
        _option_date: Date,
        _swap_tenor: Period,
        _strike: Rate,
    ) -> Result<Volatility> {
        self.volatility.value()
    }

    fn volatility_impl(
        &self,
        _option_time: Time,
        _swap_length: Time,
        _strike: Rate,
    ) -> Result<Volatility> {
        self.volatility.value()
    }

    fn shift_impl(&self, _option_time: Time, _swap_length: Time) -> Result<Real> {
        ql_require!(
            self.vol_type == VolatilityType::ShiftedLognormal,
            "shift parameter only makes sense for lognormal volatilities"
        );
        Ok(self.shift)
    }
}
