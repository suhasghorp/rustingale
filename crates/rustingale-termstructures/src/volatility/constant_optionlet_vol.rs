//! Constant optionlet volatility structure matching
//! `ql/termstructures/volatility/optionlet/constantoptionletvol.{hpp,cpp}`.

use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::optionlet_vol_structure::OptionletVolatilityStructure;
use crate::volatility::smile_section::{FlatSmileSection, SmileSection};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    Natural, QL_MAX_REAL, QL_MIN_REAL, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};
use std::sync::Arc;

/// Constant caplet/floorlet volatility, no time- or strike-dependence
/// (`QuantLib::ConstantOptionletVolatility`).
#[derive(Clone)]
pub struct ConstantOptionletVolatility {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    volatility: Arc<dyn Quote>,
    vol_type: VolatilityType,
    displacement: Real,
    max_date: Date,
}

impl std::fmt::Debug for ConstantOptionletVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstantOptionletVolatility")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .field("vol_type", &self.vol_type)
            .field("displacement", &self.displacement)
            .field("max_date", &self.max_date)
            .finish_non_exhaustive()
    }
}

impl ConstantOptionletVolatility {
    /// Creates a `ConstantOptionletVolatility` with a fixed `reference_date` and scalar `volatility`.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Volatility,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Self {
        Self::with_quote(
            reference_date,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            vol_type,
            displacement,
        )
    }

    /// Creates a `ConstantOptionletVolatility` with a fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            bdc,
            volatility,
            vol_type,
            displacement,
            max_date: Date::max_date(),
        }
    }

    /// Creates a `ConstantOptionletVolatility` computing `reference_date` from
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
        displacement: Real,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            bdc,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            vol_type,
            displacement,
        )
    }

    /// Creates a `ConstantOptionletVolatility` computing `reference_date` from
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
        displacement: Real,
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
            vol_type,
            displacement,
            max_date: Date::max_date(),
        })
    }

    /// Sets an optional custom maximum date (defaults to `Date::max_date()`).
    pub fn with_max_date(mut self, max_date: Date) -> Self {
        self.max_date = max_date;
        self
    }

    /// Returns the maximum date for which the curve can return values.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }
}

impl_term_structure_boilerplate!(ConstantOptionletVolatility);

impl VolatilityTermStructure for ConstantOptionletVolatility {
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

impl OptionletVolatilityStructure for ConstantOptionletVolatility {
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.volatility.value()?;
        let section = FlatSmileSection::from_time(
            option_time,
            atm_vol,
            self.header.day_counter().clone(),
            None,
            self.vol_type,
            self.displacement,
        )?;
        Ok(Arc::new(section))
    }

    fn smile_section_date_impl(&self, option_date: Date) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.volatility.value()?;
        let section = FlatSmileSection::from_date(
            option_date,
            atm_vol,
            self.header.day_counter().clone(),
            self.header.reference_date(),
            None,
            self.vol_type,
            self.displacement,
        )?;
        Ok(Arc::new(section))
    }

    fn volatility_impl(&self, _option_time: Time, _strike: Rate) -> Result<Volatility> {
        self.volatility.value()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn displacement(&self) -> Real {
        self.displacement
    }
}
