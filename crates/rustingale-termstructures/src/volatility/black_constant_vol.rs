//! Constant Black volatility term structure matching
//! `ql/termstructures/volatility/equityfx/blackconstantvol.hpp`.

use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::black_vol_term_structure::{
    BlackVolTermStructure, BlackVolatilityTermStructure, black_volatility_variance_impl,
};
use crate::volatility::vol_term_structure::VolatilityTermStructure;
use rustingale_core::{
    Natural, QL_MAX_REAL, QL_MIN_REAL, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};
use std::sync::Arc;

/// Constant Black volatility, no time- or strike-dependence (`QuantLib::BlackConstantVol`).
#[derive(Clone)]
pub struct BlackConstantVol {
    header: TermStructureHeader,
    volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for BlackConstantVol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackConstantVol")
            .field("reference_date", &self.header.reference_date())
            .field("day_counter", &self.header.day_counter())
            .finish_non_exhaustive()
    }
}

impl BlackConstantVol {
    /// Creates a `BlackConstantVol` with a fixed `reference_date` and scalar `volatility`.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        volatility: Volatility,
        day_counter: DayCounter,
    ) -> Self {
        Self::with_quote(
            reference_date,
            calendar,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `BlackConstantVol` with a fixed `reference_date` and a [`Quote`].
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

    /// Creates a `BlackConstantVol` computing `reference_date` from `(eval_date, settlement_days, calendar)`
    /// and a scalar `volatility`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        volatility: Volatility,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
        )
    }

    /// Creates a `BlackConstantVol` computing `reference_date` from `(eval_date, settlement_days, calendar)`
    /// and a [`Quote`].
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self { header, volatility })
    }

    /// Returns `Date::max_date()`.
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(BlackConstantVol);

impl VolatilityTermStructure for BlackConstantVol {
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

impl BlackVolTermStructure for BlackConstantVol {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        black_volatility_variance_impl(self, t, strike)
    }

    fn black_vol_impl(&self, _t: Time, _strike: Real) -> Result<Volatility> {
        self.volatility.value()
    }
}

impl BlackVolatilityTermStructure for BlackConstantVol {}
