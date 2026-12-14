//! Spreaded swaption volatility decorator matching
//! `ql/termstructures/volatility/swaption/spreadedswaptionvol.{hpp,cpp}`.

use crate::termstructure::TermStructure;
use crate::volatility::smile_section::SmileSection;
use crate::volatility::smiles::SpreadedSmileSection;
use crate::volatility::swaption::structure::SwaptionVolatilityStructure;
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{Natural, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility};
use rustingale_math::interpolations::Extrapolator;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};
use std::sync::Arc;

/// Swaption volatility decorator adding a quoted volatility spread to an underlying
/// [`SwaptionVolatilityStructure`] (`QuantLib::SpreadedSwaptionVolatility`).
#[derive(Clone)]
pub struct SpreadedSwaptionVolatility {
    base_vol: Arc<dyn SwaptionVolatilityStructure>,
    spread: Arc<dyn Quote>,
    extrapolate: bool,
}

impl std::fmt::Debug for SpreadedSwaptionVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpreadedSwaptionVolatility")
            .field("reference_date", &self.base_vol.reference_date())
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl SpreadedSwaptionVolatility {
    /// Creates a `SpreadedSwaptionVolatility` adding `spread` to `base_vol`.
    pub fn new(base_vol: Arc<dyn SwaptionVolatilityStructure>, spread: Arc<dyn Quote>) -> Self {
        let extrapolate = base_vol.allows_extrapolation();
        Self {
            base_vol,
            spread,
            extrapolate,
        }
    }

    /// Creates a `SpreadedSwaptionVolatility` adding a scalar `spread` to `base_vol`.
    pub fn with_scalar_spread(
        base_vol: Arc<dyn SwaptionVolatilityStructure>,
        spread: Real,
    ) -> Self {
        Self::new(base_vol, Arc::new(SimpleQuote::new(spread)))
    }

    /// Returns a reference to the underlying swaption volatility structure.
    pub fn base_vol(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
        &self.base_vol
    }

    /// Returns a reference to the volatility spread quote.
    pub fn spread(&self) -> &Arc<dyn Quote> {
        &self.spread
    }
}

impl Extrapolator for SpreadedSwaptionVolatility {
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

impl TermStructure for SpreadedSwaptionVolatility {
    fn day_counter(&self) -> &DayCounter {
        self.base_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_vol.max_date()
    }

    fn max_time(&self) -> Time {
        self.base_vol.max_time()
    }

    fn calendar(&self) -> &Calendar {
        self.base_vol.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.base_vol.settlement_days()
    }
}

impl VolatilityTermStructure for SpreadedSwaptionVolatility {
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

impl SwaptionVolatilityStructure for SpreadedSwaptionVolatility {
    fn max_swap_tenor(&self) -> Period {
        self.base_vol.max_swap_tenor()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.base_vol.volatility_type()
    }

    fn smile_section_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        let base_smile = self.base_vol.smile_section(option_date, swap_tenor, true)?;
        Ok(Arc::new(SpreadedSmileSection::new(
            base_smile,
            Arc::clone(&self.spread),
        )))
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let base_smile = self
            .base_vol
            .smile_section_time_length(option_time, swap_length, true)?;
        Ok(Arc::new(SpreadedSmileSection::new(
            base_smile,
            Arc::clone(&self.spread),
        )))
    }

    fn volatility_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
    ) -> Result<Volatility> {
        Ok(self
            .base_vol
            .volatility(option_date, swap_tenor, strike, true)?
            + self.spread.value()?)
    }

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility> {
        Ok(self
            .base_vol
            .volatility_time_length(option_time, swap_length, strike, true)?
            + self.spread.value()?)
    }

    fn shift_impl(&self, option_time: Time, swap_length: Time) -> Result<Real> {
        self.base_vol
            .shift_time_length(option_time, swap_length, true)
    }
}
