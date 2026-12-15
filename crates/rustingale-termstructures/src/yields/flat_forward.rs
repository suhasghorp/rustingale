//! Flat forward interest-rate curve matching `ql/termstructures/yield/flatforward.{hpp,cpp}`.

use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::{YieldTermStructure, default_forward_rate_time};
use rustingale_core::{
    Compounding, DiscountFactor, Natural, Quote, Rate, Result, SimpleQuote, Time, ql_require,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate};
use std::sync::Arc;

/// Flat interest-rate curve (`QuantLib::FlatForward`).
#[derive(Clone)]
pub struct FlatForward {
    header: TermStructureHeader,
    forward: Arc<dyn Quote>,
    compounding: Compounding,
    frequency: Frequency,
}

impl std::fmt::Debug for FlatForward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatForward")
            .field("reference_date", &self.header.reference_date())
            .field("day_counter", &self.header.day_counter())
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .finish_non_exhaustive()
    }
}

impl FlatForward {
    /// Creates a `FlatForward` with a fixed `reference_date` and constant `forward` rate.
    pub fn new(
        reference_date: Date,
        forward: Rate,
        day_counter: DayCounter,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        Self::with_quote(
            reference_date,
            Arc::new(SimpleQuote::new(forward)),
            day_counter,
            compounding,
            frequency,
        )
    }

    /// Creates a `FlatForward` with continuous compounding and fixed `reference_date`.
    pub fn continuous(
        reference_date: Date,
        forward: Rate,
        day_counter: DayCounter,
    ) -> Result<Self> {
        Self::new(
            reference_date,
            forward,
            day_counter,
            Compounding::Continuous,
            Frequency::Annual,
        )
    }

    /// Creates a `FlatForward` with a fixed `reference_date` and a [`Quote`].
    pub fn with_quote(
        reference_date: Date,
        forward: Arc<dyn Quote>,
        day_counter: DayCounter,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        // Eagerly validate compounding/frequency compatibility.
        let _ = InterestRate::new(0.0, day_counter.clone(), compounding, frequency)?;
        Ok(Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            forward,
            compounding,
            frequency,
        })
    }

    /// Creates a `FlatForward` computing `reference_date` from `(eval_date, settlement_days, calendar)`
    /// and a constant `forward` rate.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        forward: Rate,
        day_counter: DayCounter,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        Self::from_settlement_days_with_quote(
            eval_date,
            settlement_days,
            calendar,
            Arc::new(SimpleQuote::new(forward)),
            day_counter,
            compounding,
            frequency,
        )
    }

    /// Creates a `FlatForward` computing `reference_date` from `(eval_date, settlement_days, calendar)`
    /// and a [`Quote`].
    pub fn from_settlement_days_with_quote(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        forward: Arc<dyn Quote>,
        day_counter: DayCounter,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        let _ = InterestRate::new(0.0, day_counter.clone(), compounding, frequency)?;
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Ok(Self {
            header,
            forward,
            compounding,
            frequency,
        })
    }

    /// Returns the compounding convention.
    #[inline]
    pub const fn compounding(&self) -> Compounding {
        self.compounding
    }

    /// Returns the compounding frequency.
    #[inline]
    pub const fn compounding_frequency(&self) -> Frequency {
        self.frequency
    }

    /// Returns the maximum date for which the curve can return values (`Date::max_date()`).
    #[inline]
    pub const fn max_date(&self) -> Date {
        Date::max_date()
    }
}

impl_term_structure_boilerplate!(FlatForward);

impl YieldTermStructure for FlatForward {
    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        Some(Vec::new())
    }

    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let r = self.forward.value()?;
        match self.compounding {
            Compounding::Continuous => Ok(1.0 / (r * t).exp()),
            Compounding::Simple => {
                let cf = 1.0 + r * t;
                rustingale_core::ql_require!(cf > 0.0, "negative compound factor: {cf}");
                Ok(1.0 / cf)
            }
            _ => {
                let rate = InterestRate::new(
                    r,
                    self.header.day_counter().clone(),
                    self.compounding,
                    self.frequency,
                )?;
                rate.discount_factor(t)
            }
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact t1 == t2 guard matching QuantLib C++"
    )]
    fn forward_rate_time(
        &self,
        t1: Time,
        t2: Time,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        if self.compounding == Compounding::Continuous && comp == Compounding::Continuous {
            if t1 == t2 {
                self.check_range_time(t1, extrapolate)?;
            } else {
                ql_require!(t2 > t1, "t1 ({t1}) >= t2 ({t2})");
                self.check_range_time(t1, extrapolate)?;
                self.check_range_time(t2, extrapolate)?;
            }
            return InterestRate::new(
                self.forward.value()?,
                self.header.day_counter().clone(),
                comp,
                freq,
            );
        }
        default_forward_rate_time(self, t1, t2, comp, freq, extrapolate)
    }
}
