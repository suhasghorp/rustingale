//! Simple day-count convention matching `ql/time/daycounters/simpledaycounter.hpp`
//! and `ql/time/daycounters/simpledaycounter.cpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use crate::daycounters::thirty360::{Thirty360, Thirty360Convention};
use rustingale_core::Time;
use std::borrow::Cow;

/// Simple day counter for reproducing theoretical calculations (`QuantLib::SimpleDayCounter`).
///
/// Ensures that whole-month distances are returned as simple fractions (e.g., 1 year = `1.0`,
/// 6 months = `0.5`, 3 months = `0.25`) and falls back to `Thirty360(BondBasis)` otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleDayCounter;

impl SimpleDayCounter {
    /// Creates a `Simple` day counter.
    pub const fn new() -> Self {
        Self
    }
}

impl DayCounterImpl for SimpleDayCounter {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Simple")
    }

    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        Thirty360::new(Thirty360Convention::BondBasis).day_count(d1, d2)
    }

    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        let (y1, m1, dm1) = d1.ymd();
        let (y2, m2, dm2) = d2.ymd();

        if dm1 == dm2 || (dm1 > dm2 && d2.is_end_of_month()) || (dm1 < dm2 && d1.is_end_of_month())
        {
            f64::from(y2 - y1) + f64::from(m2.number() - m1.number()) / 12.0
        } else {
            Thirty360::new(Thirty360Convention::BondBasis).year_fraction(d1, d2, None, None)
        }
    }
}

impl From<SimpleDayCounter> for DayCounter {
    fn from(dc: SimpleDayCounter) -> Self {
        Self::from_repr(DayCounterRepr::Simple(dc))
    }
}
