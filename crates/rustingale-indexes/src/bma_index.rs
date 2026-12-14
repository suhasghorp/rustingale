//! Bond Market Association (BMA) / SIFMA index matching
//! `ql/indexes/bmaindex.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::index::Index;
use crate::interest_rate_index::{
    InterestRateIndex, InterestRateIndexHeader, resolve_interest_rate_fixing,
};
use rustingale_core::{Compounding, Natural, QlError, Rate, Real, Result};
use rustingale_currencies::{Currency, USDCurrency};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::calendars::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Period, Schedule,
    TimeUnit, Weekday,
};
use std::sync::Arc;

/// Returns the Wednesday on or before `date`.
fn previous_wednesday(date: Date) -> Result<Date> {
    let w = date.weekday().number();
    // Weekday::Wednesday.number() == 4 (Sun=1..Sat=7)
    let wed = Weekday::Wednesday.number();
    if w >= wed {
        date.checked_add_days(-(w - wed))
    } else {
        date.checked_add_days(wed - w - 7)
    }
}

/// Returns the Wednesday strictly after `date`.
fn next_wednesday(date: Date) -> Result<Date> {
    previous_wednesday(date.checked_add_days(7)?)
}

/// Bond Market Association (BMA / SIFMA) weekly municipal swap index (`QuantLib::BMAIndex`).
///
/// The BMA index has a 1-week tenor, fixes weekly on Wednesdays (or the next
/// business day if Wednesday and intermediate days are holidays), and applies
/// with a 1-day fixing gap from Thursday for one week.
#[derive(Clone)]
pub struct BMAIndex {
    header: InterestRateIndexHeader,
    term_structure: Option<Arc<dyn YieldTermStructure>>,
    fixing_history: FixingHistory,
}

/// Idiomatic alias for [`BMAIndex`].
pub type BmaIndex = BMAIndex;

impl Default for BMAIndex {
    fn default() -> Self {
        Self::new(None)
    }
}

impl std::fmt::Debug for BMAIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BMAIndex")
            .field("name", &self.header.name)
            .field("has_forwarding_ts", &self.term_structure.is_some())
            .finish_non_exhaustive()
    }
}

impl BMAIndex {
    /// Creates a `BMAIndex` with an optional forwarding [`YieldTermStructure`].
    pub fn new(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self {
            header: InterestRateIndexHeader::new(
                "BMA",
                Period::new(1, TimeUnit::Weeks),
                1,
                USDCurrency::new(),
                UnitedStates::new(UnitedStatesMarket::GovernmentBond).into(),
                ActualActual::new(ActualActualConvention::ISDA).into(),
            ),
            term_structure: forwarding,
            fixing_history: FixingHistory::new(),
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.fixing_history = fixing_history;
        self
    }

    /// Returns the forwarding yield term structure, if set.
    #[inline]
    pub fn forwarding_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.term_structure.as_ref()
    }

    /// Returns a clone of this index linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self {
            header: self.header.clone(),
            term_structure: forwarding,
            fixing_history: self.fixing_history.clone(),
        }
    }

    /// Returns a weekly fixing schedule between `start` and `end`.
    pub fn fixing_schedule(&self, start: Date, end: Date) -> Result<Schedule> {
        MakeSchedule::new()
            .from(previous_wednesday(start)?)
            .to(next_wednesday(end)?)
            .with_frequency(Frequency::Weekly)?
            .with_calendar(self.fixing_calendar())
            .with_convention(BusinessDayConvention::Following)
            .forwards()
            .build()
    }
}

impl Index for BMAIndex {
    fn name(&self) -> String {
        self.header.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.header.fixing_calendar.clone()
    }

    fn is_valid_fixing_date(&self, date: Date) -> bool {
        let cal = &self.header.fixing_calendar;
        let Ok(mut d) = previous_wednesday(date) else {
            return false;
        };
        while d < date {
            if cal.is_business_day(d) {
                return false;
            }
            let Ok(next) = d.checked_add_days(1) else {
                return false;
            };
            d = next;
        }
        cal.is_business_day(date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        resolve_interest_rate_fixing(self, fixing_date, eval_date, forecast_todays_fixing, false)
    }
}

impl InterestRateIndex for BMAIndex {
    fn family_name(&self) -> &str {
        &self.header.family_name
    }

    fn tenor(&self) -> Period {
        self.header.tenor
    }

    fn fixing_days(&self) -> Natural {
        self.header.fixing_days
    }

    fn currency(&self) -> &Currency {
        &self.header.currency
    }

    fn day_counter(&self) -> &DayCounter {
        &self.header.day_counter
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        let cal = &self.header.fixing_calendar;
        let fixing_date = cal.advance(
            value_date,
            -1,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let next_wed = previous_wednesday(fixing_date.checked_add_days(7)?)?;
        cal.advance(
            next_wed,
            1,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        let ts = self.term_structure.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                self.header.name
            ))
        })?;
        let start = self.header.fixing_calendar.advance(
            fixing_date,
            1,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let end = self.maturity_date(start)?;
        let ir = ts.forward_rate(
            start,
            end,
            &self.header.day_counter,
            Compounding::Simple,
            Frequency::Annual,
            false,
        )?;
        Ok(ir.rate())
    }
}
