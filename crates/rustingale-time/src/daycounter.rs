//! Day counter trait and handle matching `ql/time/daycounter.hpp`.

use crate::date::{Date, SerialNumber};
use crate::daycounters::{
    Actual360, Actual364, Actual365Fixed, Actual366, Actual36525, ActualActual, Business252,
    OneDayCounter, SimpleDayCounter, Thirty360, Thirty365,
};
use rustingale_core::{Result, Time};
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// Implementation trait for day-count conventions (`DayCounter::Impl`).
pub trait DayCounterImpl: Send + Sync {
    /// Human-readable day counter name (used for display and equality).
    fn name(&self) -> Cow<'static, str>;

    /// Returns the number of days between `d1` and `d2` according to this convention.
    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        d2 - d1
    }

    /// Returns the year fraction between `d1` and `d2`, optionally bounded by a reference period.
    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Time;

    /// Fallible year fraction returning `Err` instead of panicking on missing or invalid
    /// reference period / schedule bounds.
    ///
    /// # Errors
    ///
    /// Returns [`rustingale_core::QlError`] if the convention requires reference dates or schedule bounds that
    /// were omitted or out of range.
    fn try_year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Result<Time> {
        Ok(self.year_fraction(d1, d2, ref_period_start, ref_period_end))
    }
}

#[derive(Clone)]
pub(crate) enum DayCounterRepr {
    Actual360(Actual360),
    Actual364(Actual364),
    Actual36525(Actual36525),
    Actual365Fixed(Actual365Fixed),
    Actual366(Actual366),
    ActualActual(ActualActual),
    Business252(Business252),
    One(OneDayCounter),
    Simple(SimpleDayCounter),
    Thirty360(Thirty360),
    Thirty365(Thirty365),
    Custom(Arc<dyn DayCounterImpl>),
}

/// Thread-safe, cloneable day-counter handle (`QuantLib::DayCounter`).
///
/// Built-in conventions are stored inline and dispatched statically without heap allocation;
/// custom [`DayCounterImpl`] types are supported via [`DayCounter::from_custom`].
///
/// # Examples
///
/// ```
/// use rustingale_time::daycounters::Actual360;
/// use rustingale_time::{Date, DayCounter, Month};
///
/// let dc = DayCounter::new(Actual360::new());
/// let d1 = Date::new(1, Month::January, 2024)?;
/// let d2 = Date::new(1, Month::July, 2024)?;
/// assert_eq!(dc.day_count(d1, d2), 182);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Clone)]
pub struct DayCounter {
    repr: DayCounterRepr,
}

impl DayCounter {
    /// Creates a [`DayCounter`] from any built-in day counter (or anything implementing
    /// `Into<DayCounter>`).
    pub fn new(dc: impl Into<Self>) -> Self {
        dc.into()
    }

    /// Wraps a custom [`DayCounterImpl`] in a [`DayCounter`] handle.
    pub fn from_custom<D: DayCounterImpl + 'static>(dc: D) -> Self {
        Self {
            repr: DayCounterRepr::Custom(Arc::new(dc)),
        }
    }

    pub(crate) fn from_repr(repr: DayCounterRepr) -> Self {
        Self { repr }
    }

    /// Returns the name of this day counter.
    pub fn name(&self) -> Cow<'static, str> {
        match &self.repr {
            DayCounterRepr::Actual360(dc) => dc.name(),
            DayCounterRepr::Actual364(dc) => dc.name(),
            DayCounterRepr::Actual36525(dc) => dc.name(),
            DayCounterRepr::Actual365Fixed(dc) => dc.name(),
            DayCounterRepr::Actual366(dc) => dc.name(),
            DayCounterRepr::ActualActual(dc) => dc.name(),
            DayCounterRepr::Business252(dc) => dc.name(),
            DayCounterRepr::One(dc) => dc.name(),
            DayCounterRepr::Simple(dc) => dc.name(),
            DayCounterRepr::Thirty360(dc) => dc.name(),
            DayCounterRepr::Thirty365(dc) => dc.name(),
            DayCounterRepr::Custom(dc) => dc.name(),
        }
    }

    /// Returns the number of days between `d1` and `d2`.
    #[inline]
    pub fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        match &self.repr {
            DayCounterRepr::Actual360(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Actual364(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Actual36525(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Actual365Fixed(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Actual366(dc) => dc.day_count(d1, d2),
            DayCounterRepr::ActualActual(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Business252(dc) => dc.day_count(d1, d2),
            DayCounterRepr::One(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Simple(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Thirty360(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Thirty365(dc) => dc.day_count(d1, d2),
            DayCounterRepr::Custom(dc) => dc.day_count(d1, d2),
        }
    }

    /// Returns the year fraction between `d1` and `d2` without explicit reference period dates.
    #[inline]
    pub fn year_fraction(&self, d1: Date, d2: Date) -> Time {
        self.year_fraction_with_ref(d1, d2, None, None)
    }

    /// Returns the year fraction between `d1` and `d2` with explicit reference period dates.
    #[inline]
    pub fn year_fraction_with_ref(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Time {
        match &self.repr {
            DayCounterRepr::Actual360(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual364(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual36525(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual365Fixed(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual366(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::ActualActual(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Business252(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::One(dc) => dc.year_fraction(d1, d2, ref_period_start, ref_period_end),
            DayCounterRepr::Simple(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Thirty360(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Thirty365(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Custom(dc) => {
                dc.year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
        }
    }

    /// Fallible year fraction returning `Err` instead of panicking on missing or invalid
    /// reference period / schedule bounds.
    ///
    /// # Errors
    ///
    /// Returns [`rustingale_core::QlError`] if the convention requires reference dates or schedule bounds that
    /// were omitted or out of range.
    pub fn try_year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Result<Time> {
        match &self.repr {
            DayCounterRepr::Actual360(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual364(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual36525(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual365Fixed(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Actual366(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::ActualActual(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Business252(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::One(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Simple(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Thirty360(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Thirty365(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
            DayCounterRepr::Custom(dc) => {
                dc.try_year_fraction(d1, d2, ref_period_start, ref_period_end)
            }
        }
    }
}

impl PartialEq for DayCounter {
    fn eq(&self, other: &Self) -> bool {
        match (&self.repr, &other.repr) {
            (DayCounterRepr::Actual360(a), DayCounterRepr::Actual360(b)) => a == b,
            (DayCounterRepr::Actual364(a), DayCounterRepr::Actual364(b)) => a == b,
            (DayCounterRepr::Actual36525(a), DayCounterRepr::Actual36525(b)) => a == b,
            (DayCounterRepr::Actual365Fixed(a), DayCounterRepr::Actual365Fixed(b)) => a == b,
            (DayCounterRepr::Actual366(a), DayCounterRepr::Actual366(b)) => a == b,
            (DayCounterRepr::ActualActual(a), DayCounterRepr::ActualActual(b)) => a == b,
            (DayCounterRepr::Business252(a), DayCounterRepr::Business252(b)) => a == b,
            (DayCounterRepr::One(a), DayCounterRepr::One(b)) => a == b,
            (DayCounterRepr::Simple(a), DayCounterRepr::Simple(b)) => a == b,
            (DayCounterRepr::Thirty360(a), DayCounterRepr::Thirty360(b)) => a == b,
            (DayCounterRepr::Thirty365(a), DayCounterRepr::Thirty365(b)) => a == b,
            (DayCounterRepr::Custom(a), DayCounterRepr::Custom(b)) => {
                Arc::ptr_eq(a, b) || a.name() == b.name()
            }
            _ => false,
        }
    }
}

impl Eq for DayCounter {}

impl fmt::Debug for DayCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DayCounter")
            .field("name", &self.name())
            .finish()
    }
}

impl fmt::Display for DayCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}
