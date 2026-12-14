//! Optionlet (caplet/floorlet) volatility term-structure trait matching
//! `ql/termstructures/volatility/optionlet/optionletvolatilitystructure.{hpp,cpp}`.

use crate::volatility::smile_section::SmileSection;
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{Rate, Real, Result, Time, Volatility};
use rustingale_time::{Date, Period};
use std::sync::Arc;

/// Optionlet (caplet/floorlet) volatility structure (`QuantLib::OptionletVolatilityStructure`).
pub trait OptionletVolatilityStructure: VolatilityTermStructure {
    /// Implements smile section lookup for `option_time`.
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>>;

    /// Implements volatility lookup for `option_time` and `strike`.
    fn volatility_impl(&self, option_time: Time, strike: Rate) -> Result<Volatility>;

    /// Implements smile section lookup for `option_date` (defaults to `smile_section_impl(time_from_reference)`).
    fn smile_section_date_impl(&self, option_date: Date) -> Result<Arc<dyn SmileSection>> {
        self.smile_section_impl(self.time_from_reference(option_date))
    }

    /// Implements volatility lookup for `option_date` and `strike`
    /// (defaults to `volatility_impl(time_from_reference, strike)`).
    fn volatility_date_impl(&self, option_date: Date, strike: Rate) -> Result<Volatility> {
        self.volatility_impl(self.time_from_reference(option_date), strike)
    }

    /// Returns the volatility type (`ShiftedLognormal` or `Normal`).
    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::ShiftedLognormal
    }

    /// Returns the displacement (shift) for shifted-lognormal volatilities (`0.0` by default).
    fn displacement(&self) -> Real {
        0.0
    }

    /// Returns the volatility for a given `option_tenor` and `strike`.
    fn volatility_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.volatility(option_date, strike, extrapolate)
    }

    /// Returns the volatility for a given `option_date` and `strike`.
    fn volatility(&self, option_date: Date, strike: Rate, extrapolate: bool) -> Result<Volatility> {
        self.check_range(option_date, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.volatility_date_impl(option_date, strike)
    }

    /// Returns the volatility for a given `option_time` and `strike`.
    fn volatility_time(
        &self,
        option_time: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_range_time(option_time, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.volatility_impl(option_time, strike)
    }

    /// Returns the Black variance for a given `option_tenor` and `strike`.
    fn black_variance_tenor(
        &self,
        option_tenor: Period,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.black_variance(option_date, strike, extrapolate)
    }

    /// Returns the Black variance for a given `option_date` and `strike`.
    fn black_variance(&self, option_date: Date, strike: Rate, extrapolate: bool) -> Result<Real> {
        let v = self.volatility(option_date, strike, extrapolate)?;
        let t = self.time_from_reference(option_date);
        Ok(v * v * t)
    }

    /// Returns the Black variance for a given `option_time` and `strike`.
    fn black_variance_time(
        &self,
        option_time: Time,
        strike: Rate,
        extrapolate: bool,
    ) -> Result<Real> {
        let v = self.volatility_time(option_time, strike, extrapolate)?;
        Ok(v * v * option_time)
    }

    /// Returns the smile section for a given `option_tenor`.
    fn smile_section_tenor(
        &self,
        option_tenor: Period,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.smile_section(option_date, extrapolate)
    }

    /// Returns the smile section for a given `option_date`.
    fn smile_section(&self, option_date: Date, extrapolate: bool) -> Result<Arc<dyn SmileSection>> {
        self.check_range(option_date, extrapolate)?;
        self.smile_section_date_impl(option_date)
    }

    /// Returns the smile section for a given `option_time`.
    fn smile_section_time(
        &self,
        option_time: Time,
        extrapolate: bool,
    ) -> Result<Arc<dyn SmileSection>> {
        self.check_range_time(option_time, extrapolate)?;
        self.smile_section_impl(option_time)
    }
}
