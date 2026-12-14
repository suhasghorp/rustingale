//! Business/252 day-count convention matching `ql/time/daycounters/business252.hpp`
//! and `ql/time/daycounters/business252.cpp`.

use crate::calendar::Calendar;
use crate::calendars::brazil::Brazil;
use crate::date::{Date, Month, SerialNumber, Year};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use crate::period::Period;
use crate::timeunit::TimeUnit;
use rustingale_core::Time;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU16, Ordering};

const NUM_YEARS: usize = 299; // 1901..=2199
const NUM_MONTHS: usize = NUM_YEARS * 12;

/// Lock-free fixed-size cache of monthly (0..31 -> stored as count + 1) and yearly
/// (0..366 -> stored as count + 1) business-day counts across [1901, 2199].
#[derive(Debug)]
struct Business252Cache {
    monthly: Box<[AtomicU8; NUM_MONTHS]>,
    yearly: Box<[AtomicU16; NUM_YEARS]>,
}

impl Default for Business252Cache {
    fn default() -> Self {
        let monthly_vec: Vec<AtomicU8> = (0..NUM_MONTHS).map(|_| AtomicU8::new(0)).collect();
        let yearly_vec: Vec<AtomicU16> = (0..NUM_YEARS).map(|_| AtomicU16::new(0)).collect();
        Self {
            monthly: monthly_vec
                .try_into()
                .expect("monthly cache length matches NUM_MONTHS"),
            yearly: yearly_vec
                .try_into()
                .expect("yearly cache length matches NUM_YEARS"),
        }
    }
}

/// Business/252 day-count convention (`QuantLib::Business252`).
///
/// Counts business days according to the supplied [`Calendar`] and divides by `252.0`.
/// Whole-month and whole-year business-day counts are cached per instance in a lock-free
/// atomic cache matching QuantLib's `business252.cpp` optimization.
#[derive(Clone)]
pub struct Business252 {
    calendar: Calendar,
    cache: Arc<Business252Cache>,
}

impl Business252 {
    /// Creates a `Business/252` day counter using `calendar`.
    pub fn new(calendar: Calendar) -> Self {
        Self {
            calendar,
            cache: Arc::new(Business252Cache::default()),
        }
    }

    /// Returns a reference to the underlying [`Calendar`].
    pub fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    fn monthly_business_days(&self, month: Month, year: Year) -> SerialNumber {
        let idx = (year - 1901) as usize * 12 + (month.number() - 1) as usize;
        let cached = self.cache.monthly[idx].load(Ordering::Relaxed);
        if cached != 0 {
            return SerialNumber::from(cached - 1);
        }
        let d1 = Date::new(1, month, year).expect("first of month is always valid");
        let count = if let Ok(d2) = d1.checked_add_period(Period::new(1, TimeUnit::Months)) {
            self.calendar.business_days_between(d1, d2, true, false)
        } else {
            // Only possible for December 2199 (Date::max_date()).
            self.calendar
                .business_days_between(d1, d1.end_of_month(), true, true)
        };
        if let Ok(encoded) = u8::try_from(count + 1) {
            self.cache.monthly[idx].store(encoded, Ordering::Relaxed);
        }
        count
    }

    fn yearly_business_days(&self, year: Year) -> SerialNumber {
        let idx = (year - 1901) as usize;
        let cached = self.cache.yearly[idx].load(Ordering::Relaxed);
        if cached != 0 {
            return SerialNumber::from(cached - 1);
        }
        let mut total = 0;
        for m in 1..=12 {
            let month = Month::from_number(m).expect("month in 1..=12 is valid");
            total += self.monthly_business_days(month, year);
        }
        if let Ok(encoded) = u16::try_from(total + 1) {
            self.cache.yearly[idx].store(encoded, Ordering::Relaxed);
        }
        total
    }
}

#[inline]
const fn same_year(d1: Date, d2: Date) -> bool {
    d1.year() == d2.year()
}

#[inline]
const fn same_month(d1: Date, d2: Date) -> bool {
    let (y1, m1, _) = d1.ymd();
    let (y2, m2, _) = d2.ymd();
    y1 == y2 && m1.number() == m2.number()
}

impl DayCounterImpl for Business252 {
    fn name(&self) -> Cow<'static, str> {
        Cow::Owned(format!("Business/252({})", self.calendar.name()))
    }

    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        if same_month(d1, d2) || d1 >= d2 {
            // Treat d1 > d2 directly since cached figures are for first-included, last-excluded.
            return self.calendar.business_days_between(d1, d2, true, false);
        }

        let one_month = Period::new(1, TimeUnit::Months);
        let (y1, m1, _) = d1.ymd();
        let (y2, m2, _) = d2.ymd();

        if same_year(d1, d2) {
            let mut total = 0;
            // First, get to the beginning of next month.
            let mut d = Date::new(1, m1, y1).expect("first of month is valid") + one_month;
            total += self.calendar.business_days_between(d1, d, true, false);
            // Add any whole months in the middle.
            while !same_month(d, d2) {
                let (dy, dm, _) = d.ymd();
                total += self.monthly_business_days(dm, dy);
                d += one_month;
            }
            // Finally, get to the end of the period.
            total += self.calendar.business_days_between(d, d2, true, false);
            total
        } else {
            let mut total = 0;
            // First, get to the beginning of next month.
            let d = Date::new(1, m1, y1).expect("first of month is valid") + one_month;
            total += self.calendar.business_days_between(d1, d, true, false);
            // Add any remaining whole months in d1's year.
            let dy = d.year();
            for m in (m1.number() + 1)..=12 {
                let month = Month::from_number(m).expect("month in 1..=12 is valid");
                total += self.monthly_business_days(month, dy);
            }
            // Add any whole years in the middle of the period.
            for y in (y1 + 1)..y2 {
                total += self.yearly_business_days(y);
            }
            // Add whole months in d2's year.
            for m in 1..m2.number() {
                let month = Month::from_number(m).expect("month in 1..=12 is valid");
                total += self.monthly_business_days(month, y2);
            }
            // Finally, add the last partial month.
            let start_of_d2_month = Date::new(1, m2, y2).expect("first of month is valid");
            total += self
                .calendar
                .business_days_between(start_of_d2_month, d2, true, false);
            total
        }
    }

    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        f64::from(self.day_count(d1, d2)) / 252.0
    }
}

impl Default for Business252 {
    /// Creates a `Business/252` day counter using the default [`Brazil`] settlement calendar,
    /// matching `QuantLib::Business252(const Calendar& c = Brazil())`.
    fn default() -> Self {
        Self::new(Brazil::default().into())
    }
}

impl PartialEq for Business252 {
    fn eq(&self, other: &Self) -> bool {
        self.calendar == other.calendar
    }
}

impl Eq for Business252 {}

impl fmt::Debug for Business252 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Business252")
            .field("calendar", &self.calendar)
            .finish_non_exhaustive()
    }
}

impl From<Business252> for DayCounter {
    fn from(dc: Business252) -> Self {
        Self::from_repr(DayCounterRepr::Business252(dc))
    }
}
