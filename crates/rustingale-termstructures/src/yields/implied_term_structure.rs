//! Forward-starting implied yield term structure matching
//! `ql/termstructures/yield/impliedtermstructure.hpp`.

use crate::termstructure::TermStructure;
use crate::yields::yield_term_structure::YieldTermStructure;
use rustingale_core::{DiscountFactor, Integer, Natural, Result, Time};
use rustingale_math::interpolations::Extrapolator;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, TimeUnit};
use std::sync::Arc;

/// Implied yield term structure at a future reference date
/// (`QuantLib::ImpliedTermStructure`).
///
/// Discounts at future time `t` relative to `reference_date` are computed as
/// $P(t_{\text{ref}} + t) / P(t_{\text{ref}})$ from the underlying curve.
#[derive(Clone)]
pub struct ImpliedTermStructure {
    original: Arc<dyn YieldTermStructure>,
    reference_date: Date,
    settlement_days: Option<Natural>,
    calendar: Calendar,
    extrapolate: bool,
}

impl std::fmt::Debug for ImpliedTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImpliedTermStructure")
            .field("reference_date", &self.reference_date)
            .field("settlement_days", &self.settlement_days)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl ImpliedTermStructure {
    /// Creates an `ImpliedTermStructure` with an explicit future `reference_date`.
    pub fn new(original: Arc<dyn YieldTermStructure>, reference_date: Date) -> Self {
        let calendar = original.calendar().clone();
        Self {
            original,
            reference_date,
            settlement_days: None,
            calendar,
            extrapolate: false,
        }
    }

    /// Creates an `ImpliedTermStructure` whose `reference_date` is computed by advancing
    /// `eval_date` by `settlement_days` business days under `calendar`.
    pub fn from_settlement_days(
        original: Arc<dyn YieldTermStructure>,
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
    ) -> Result<Self> {
        let reference_date = calendar.advance(
            eval_date,
            settlement_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        Ok(Self {
            original,
            reference_date,
            settlement_days: Some(settlement_days),
            calendar,
            extrapolate: false,
        })
    }

    /// Returns a reference to the underlying yield curve.
    #[inline]
    pub fn original_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.original
    }
}

impl Extrapolator for ImpliedTermStructure {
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

impl TermStructure for ImpliedTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        self.original.max_date()
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.settlement_days
    }
}

impl YieldTermStructure for ImpliedTermStructure {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let orig_ref = self.original.reference_date();
        let ref_time = self
            .day_counter()
            .year_fraction(orig_ref, self.reference_date);
        let ref_df = self.original.discount(self.reference_date, true)?;
        let target_df = self.original.discount_time(t + ref_time, true)?;
        Ok(target_df / ref_df)
    }
}
