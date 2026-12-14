//! Base term-structure trait and shared header metadata matching `ql/termstructure.hpp`
//! and `ql/termstructure.cpp`.

use rustingale_core::{Integer, Natural, QlError, Real, Result, Time, close_enough, ql_require};
use rustingale_math::interpolations::Extrapolator;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, TimeUnit};

/// Basic term-structure functionality (`QuantLib::TermStructure`).
///
/// Unlike C++ QuantLib, term structures in Rustingale are immutable, `Send + Sync`
/// snapshots whose `reference_date` is fixed at construction time (either directly or
/// computed from an explicit `(eval_date, settlement_days, calendar)`).
pub trait TermStructure: Extrapolator + Send + Sync {
    /// Returns the day counter used for date/time conversion.
    fn day_counter(&self) -> &DayCounter;

    /// Returns the date at which discount = 1.0 and/or variance = 0.0.
    fn reference_date(&self) -> Date;

    /// Returns the latest date for which the curve can return values.
    fn max_date(&self) -> Date;

    /// Returns the calendar used for reference and/or option date calculation.
    fn calendar(&self) -> &Calendar;

    /// Returns the settlement days used to compute `reference_date`, if constructed from
    /// an evaluation date and settlement days.
    fn settlement_days(&self) -> Option<Natural> {
        None
    }

    /// Converts `date` to year fraction from [`Self::reference_date`].
    fn time_from_reference(&self, date: Date) -> Time {
        self.day_counter()
            .year_fraction(self.reference_date(), date)
    }

    /// Returns the latest time for which the curve can return values.
    fn max_time(&self) -> Time {
        self.time_from_reference(self.max_date())
    }

    /// Validates that date `d` lies within `[reference_date, max_date]` unless extrapolation
    /// is allowed.
    fn check_range(&self, d: Date, extrapolate: bool) -> Result<()> {
        let ref_date = self.reference_date();
        if d < ref_date {
            return Err(QlError::OutOfRange(format!(
                "date ({d}) before reference date ({ref_date})"
            )));
        }
        if extrapolate || self.allows_extrapolation() {
            return Ok(());
        }
        let max_date = self.max_date();
        if d > max_date {
            return Err(QlError::OutOfRange(format!(
                "date ({d}) is past max curve date ({max_date})"
            )));
        }
        Ok(())
    }

    /// Validates that time `t` lies within `[0.0, max_time]` (within `close_enough` tolerance)
    /// unless extrapolation is allowed.
    fn check_range_time(&self, t: Time, extrapolate: bool) -> Result<()> {
        ql_require!(t >= 0.0, "negative time ({t}) given");
        if extrapolate || self.allows_extrapolation() {
            return Ok(());
        }
        let max_time = self.max_time();
        if t > max_time && !close_enough(t, max_time) {
            return Err(QlError::OutOfRange(format!(
                "time ({t}) is past max curve time ({max_time})"
            )));
        }
        Ok(())
    }
}

/// The date `time` from the reference date of `curve`, on the length
/// its day counter gives to a day.
///
/// # Errors
/// Returns an error if the day counter gives no length to a day, or if the
/// date is out of range.
pub fn date_from_time(curve: &dyn TermStructure, time: Time) -> Result<Date> {
    let reference_date = curve.reference_date();
    let one_day = curve
        .day_counter()
        .year_fraction(reference_date, reference_date.checked_add_days(1)?);
    ql_require!(
        one_day > 0.0,
        "day counter {} gives no length to a day",
        curve.day_counter()
    );
    let days = (time / one_day).round();
    ql_require!(
        days.abs() <= Real::from(i32::MAX),
        "time ({time}) is too large"
    );
    reference_date.checked_add_days(days as i32)
}

/// Shared metadata header stored by concrete term structures.
#[derive(Debug, Clone)]
pub struct TermStructureHeader {
    reference_date: Date,
    calendar: Calendar,
    day_counter: DayCounter,
    settlement_days: Option<Natural>,
    extrapolate: bool,
}

impl TermStructureHeader {
    /// Creates a header with an explicit fixed `reference_date`.
    pub const fn from_reference_date(
        reference_date: Date,
        calendar: Calendar,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            reference_date,
            calendar,
            day_counter,
            settlement_days: None,
            extrapolate: false,
        }
    }

    /// Creates a header by advancing `eval_date` by `settlement_days` business days under `calendar`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let reference_date = calendar.advance(
            eval_date,
            settlement_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        Ok(Self {
            reference_date,
            calendar,
            day_counter,
            settlement_days: Some(settlement_days),
            extrapolate: false,
        })
    }

    /// Returns the reference date.
    #[inline]
    pub const fn reference_date(&self) -> Date {
        self.reference_date
    }

    /// Returns the calendar.
    #[inline]
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// Returns the day counter.
    #[inline]
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    /// Returns the settlement days, if constructed from an evaluation date.
    #[inline]
    pub const fn settlement_days(&self) -> Option<Natural> {
        self.settlement_days
    }

    /// Enables extrapolation.
    #[inline]
    pub fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    /// Disables extrapolation.
    #[inline]
    pub fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    /// Returns `true` if extrapolation is allowed.
    #[inline]
    pub const fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

/// Implements [`Extrapolator`] and [`TermStructure`] for a concrete struct storing
/// `header: TermStructureHeader` and implementing an inherent `max_date(&self) -> Date`.
macro_rules! impl_term_structure_boilerplate {
    ($name:ty) => {
        impl rustingale_math::interpolations::Extrapolator for $name {
            fn enable_extrapolation(&mut self) {
                self.header.enable_extrapolation();
            }

            fn disable_extrapolation(&mut self) {
                self.header.disable_extrapolation();
            }

            fn allows_extrapolation(&self) -> bool {
                self.header.allows_extrapolation()
            }
        }

        impl crate::termstructure::TermStructure for $name {
            fn day_counter(&self) -> &rustingale_time::DayCounter {
                self.header.day_counter()
            }

            fn reference_date(&self) -> rustingale_time::Date {
                self.header.reference_date()
            }

            fn max_date(&self) -> rustingale_time::Date {
                Self::max_date(self)
            }

            fn calendar(&self) -> &rustingale_time::Calendar {
                self.header.calendar()
            }

            fn settlement_days(&self) -> Option<rustingale_core::Natural> {
                self.header.settlement_days()
            }
        }
    };
}

pub(crate) use impl_term_structure_boilerplate;
