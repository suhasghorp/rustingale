//! Flat hazard-rate default-probability term structure matching
//! `ql/termstructures/credit/flathazardrate.{hpp,cpp}`.

use crate::credit::default_term_structure::{
    DefaultJumpData, DefaultProbabilityTermStructure, HazardRateStructure,
    hazard_rate_default_density_impl,
};
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use rustingale_core::{Natural, Probability, Quote, Rate, Real, Result, SimpleQuote, Time};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};
use std::sync::Arc;

/// Flat hazard-rate curve (`QuantLib::FlatHazardRate`).
///
/// Models a constant instantaneous hazard rate `h`, yielding survival probability
/// `S(t) = exp(-h * t)` (multiplied by any configured jump factors).
#[derive(Clone)]
pub struct FlatHazardRate {
    header: TermStructureHeader,
    hazard_rate: Arc<dyn Quote>,
    jumps: DefaultJumpData,
}

impl std::fmt::Debug for FlatHazardRate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatHazardRate")
            .field("reference_date", &self.header.reference_date())
            .field("day_counter", &self.header.day_counter())
            .field("hazard_rate", &self.hazard_rate.value().ok())
            .field("n_jumps", &self.jumps.jump_dates().len())
            .finish_non_exhaustive()
    }
}

impl FlatHazardRate {
    /// Creates a `FlatHazardRate` with a fixed `reference_date` and constant `hazard_rate`.
    pub fn new(reference_date: Date, hazard_rate: Rate, day_counter: DayCounter) -> Self {
        Self::with_quote(
            reference_date,
            Arc::new(SimpleQuote::new(hazard_rate)),
            day_counter,
        )
    }

    /// Creates a `FlatHazardRate` with a fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        hazard_rate: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            hazard_rate,
            jumps: DefaultJumpData::default(),
        }
    }

    /// Creates a `FlatHazardRate` with a fixed `reference_date`, [`Quote`], `calendar`,
    /// and jump-date adjustments.
    pub fn with_jumps(
        reference_date: Date,
        hazard_rate: Arc<dyn Quote>,
        day_counter: DayCounter,
        calendar: Calendar,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
    ) -> Result<Self> {
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        let jumps = DefaultJumpData::new(jumps, jump_dates, reference_date, header.day_counter())?;
        Ok(Self {
            header,
            hazard_rate,
            jumps,
        })
    }

    /// Creates a `FlatHazardRate` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a constant `hazard_rate`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        hazard_rate: Rate,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            Arc::new(SimpleQuote::new(hazard_rate)),
            day_counter,
        )
    }

    /// Creates a `FlatHazardRate` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` and a [`Quote`].
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        hazard_rate: Arc<dyn Quote>,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::from_settlement_days_with_jumps(
            eval_date,
            settlement_days,
            calendar,
            hazard_rate,
            day_counter,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Creates a `FlatHazardRate` computing `reference_date` from
    /// `(eval_date, settlement_days, calendar)` with a [`Quote`] and jump-date adjustments.
    pub fn from_settlement_days_with_jumps(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        hazard_rate: Arc<dyn Quote>,
        day_counter: DayCounter,
        jumps: Vec<Arc<dyn Quote>>,
        jump_dates: Vec<Date>,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let jumps = DefaultJumpData::new(jumps, jump_dates, ref_date, header.day_counter())?;
        Ok(Self {
            header,
            hazard_rate,
            jumps,
        })
    }

    /// Returns the underlying hazard-rate [`Quote`].
    #[inline]
    pub fn hazard_rate_quote(&self) -> &Arc<dyn Quote> {
        &self.hazard_rate
    }

    /// Returns the maximum date for which the curve can return values (`Date::max_date()`).
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(FlatHazardRate);

impl HazardRateStructure for FlatHazardRate {}

impl DefaultProbabilityTermStructure for FlatHazardRate {
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
        Some(Vec::new())
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        let h = self.hazard_rate.value()?;
        Ok((-h * t).exp())
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        hazard_rate_default_density_impl(self, t)
    }

    fn hazard_rate_impl(&self, _t: Time) -> Result<Rate> {
        self.hazard_rate.value()
    }

    fn jump_dates(&self) -> &[Date] {
        self.jumps.jump_dates()
    }

    fn jump_times(&self) -> &[Time] {
        self.jumps.jump_times()
    }

    fn jump_effect(&self, t: Time) -> Result<Probability> {
        self.jumps.jump_effect(t)
    }
}
