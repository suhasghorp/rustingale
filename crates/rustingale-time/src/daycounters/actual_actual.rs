//! Actual/Actual day-count conventions matching `ql/time/daycounters/actualactual.hpp`
//! and `ql/time/daycounters/actualactual.cpp`.

use crate::date::{Date, Month};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use crate::period::Period;
use crate::schedule::Schedule;
use crate::timeunit::TimeUnit;
use rustingale_core::{Integer, QlError, Result, Time};
use std::borrow::Cow;

/// Variant of the Actual/Actual day-count convention (`ActualActual::Convention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ActualActualConvention {
    /// ISMA and US Treasury convention (also known as `Actual/Actual (Bond)`).
    ISMA,
    /// Alias for [`ActualActualConvention::ISMA`].
    Bond,
    /// ISDA convention (also known as `Actual/Actual (Historical)` or `Actual/365`).
    ISDA,
    /// Alias for [`ActualActualConvention::ISDA`].
    Historical,
    /// Alias for [`ActualActualConvention::ISDA`].
    Actual365,
    /// AFB convention (also known as `Actual/Actual (Euro)`).
    AFB,
    /// Alias for [`ActualActualConvention::AFB`].
    Euro,
}

/// Actual/Actual day-count convention (`QuantLib::ActualActual`).
///
/// Supports the ISMA/Bond, ISDA/Historical/Actual365, and AFB/Euro conventions.
/// For ISMA with explicit coupon schedule dates (including any quasi-coupon dates),
/// construct with [`ActualActual::isma_with_dates`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ActualActual {
    convention: ActualActualConvention,
    schedule_dates: Vec<Date>,
}

impl ActualActual {
    /// Creates an `ActualActual` day counter with the specified convention and no schedule dates.
    pub const fn new(convention: ActualActualConvention) -> Self {
        Self {
            convention,
            schedule_dates: Vec::new(),
        }
    }

    /// Creates an `Actual/Actual (ISMA)` day counter using the provided coupon period dates
    /// (including any quasi-payment dates for irregular stubs).
    pub fn isma_with_dates(dates: Vec<Date>) -> Self {
        Self {
            convention: ActualActualConvention::ISMA,
            schedule_dates: dates,
        }
    }

    /// Creates an `ActualActual` day counter with an optional [`Schedule`] matching
    /// `ActualActual(convention, schedule)`.
    ///
    /// For `ISMA` / `Bond` conventions with a non-empty schedule, computes the coupon period
    /// dates including any quasi-coupon dates for irregular front/back stubs.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if an irregular `ISMA`/`Bond` schedule lacks a tenor, or
    /// [`QlError::OutOfRange`] if computing quasi-coupon dates exceeds valid [`Date`] bounds.
    pub fn with_schedule(convention: ActualActualConvention, schedule: &Schedule) -> Result<Self> {
        let schedule_dates = match convention {
            ActualActualConvention::ISMA | ActualActualConvention::Bond if !schedule.is_empty() => {
                period_dates_including_quasi_payments(schedule)?
            }
            _ => Vec::new(),
        };
        Ok(Self {
            convention,
            schedule_dates,
        })
    }

    /// Creates an `Actual/Actual (ISMA)` day counter backed by `schedule` (including any
    /// quasi-coupon dates for irregular stubs).
    ///
    /// # Errors
    ///
    /// Returns an error if the schedule lacks a tenor for irregular stubs or quasi-coupon
    /// dates exceed valid [`Date`] bounds.
    pub fn isma_with_schedule(schedule: &Schedule) -> Result<Self> {
        Self::with_schedule(ActualActualConvention::ISMA, schedule)
    }

    /// Creates an `Actual/Actual (ISMA)` day counter without an explicit schedule.
    pub const fn isma() -> Self {
        Self::new(ActualActualConvention::ISMA)
    }

    /// Creates an `Actual/Actual (ISDA)` day counter.
    pub const fn isda() -> Self {
        Self::new(ActualActualConvention::ISDA)
    }

    /// Creates an `Actual/Actual (AFB)` day counter.
    pub const fn afb() -> Self {
        Self::new(ActualActualConvention::AFB)
    }

    /// Returns the convention variant of this day counter.
    pub const fn convention(&self) -> ActualActualConvention {
        self.convention
    }

    /// Returns the stored schedule dates (empty unless constructed with [`Self::isma_with_dates`]).
    pub fn schedule_dates(&self) -> &[Date] {
        &self.schedule_dates
    }
}

fn period_dates_including_quasi_payments(schedule: &Schedule) -> Result<Vec<Date>> {
    let mut new_dates = schedule.dates().to_vec();
    if schedule.len() < 2 {
        return Ok(new_dates);
    }

    let issue_date = schedule.date(0)?;
    let tenor = schedule.tenor().ok_or_else(|| {
        QlError::MissingData("schedule tenor required for ActualActual ISMA with schedule".into())
    })?;
    let bdc = schedule.business_day_convention();
    let eom = schedule.end_of_month().unwrap_or(false);
    let calendar = schedule.calendar();

    let first_is_regular =
        schedule.has_is_regular() && schedule.is_regular_period(1).unwrap_or(false);
    if !first_is_regular {
        let first_coupon = schedule.date(1)?;
        let notional_first_coupon = calendar.advance_period(first_coupon, -tenor, bdc, eom)?;
        new_dates[0] = notional_first_coupon;

        // Long first coupon: insert prior notional coupon date before notional_first_coupon.
        if notional_first_coupon > issue_date {
            let prior_notional_coupon =
                calendar.advance_period(notional_first_coupon, -tenor, bdc, eom)?;
            new_dates.insert(0, prior_notional_coupon);
        }
    }

    let last_period_idx = schedule.len() - 1;
    let last_is_regular =
        schedule.has_is_regular() && schedule.is_regular_period(last_period_idx).unwrap_or(false);
    if !last_is_regular {
        let penultimate_coupon = schedule.date(schedule.len() - 2)?;
        let notional_last_coupon = calendar.advance_period(penultimate_coupon, tenor, bdc, eom)?;
        if let Some(last) = new_dates.last_mut() {
            *last = notional_last_coupon;
        }

        let end_date = schedule.end_date()?;
        if notional_last_coupon < end_date {
            let next_notional_coupon =
                calendar.advance_period(notional_last_coupon, tenor, bdc, eom)?;
            new_dates.push(next_notional_coupon);
        }
    }

    Ok(new_dates)
}

fn find_coupons_per_year(ref_start: Date, ref_end: Date) -> Integer {
    // This will only work for day counts longer than 15 days.
    let months = (12.0 * f64::from(ref_end - ref_start) / 365.0).round() as Integer;
    (12.0 / f64::from(months)).round() as Integer
}

fn year_fraction_with_reference_dates(d1: Date, d2: Date, d3: Date, d4: Date) -> Time {
    assert!(
        d1 <= d2,
        "This function is only correct if d1 <= d2\nd1: {d1} d2: {d2}"
    );

    let mut reference_day_count = f64::from(d4 - d3);
    // Guess how many coupon periods per year:
    let coupons_per_year = if reference_day_count < 16.0 {
        reference_day_count = f64::from((d1 + Period::new(1, TimeUnit::Years)) - d1);
        1
    } else {
        find_coupons_per_year(d3, d4)
    };
    f64::from(d2 - d1) / (reference_day_count * f64::from(coupons_per_year))
}

fn try_isma_with_schedule_year_fraction(coupon_dates: &[Date], d1: Date, d2: Date) -> Result<Time> {
    if d1 == d2 {
        return Ok(0.0);
    }
    if d2 < d1 {
        return Ok(-try_isma_with_schedule_year_fraction(coupon_dates, d2, d1)?);
    }

    let first_date = *coupon_dates
        .iter()
        .min()
        .ok_or_else(|| QlError::MissingData("coupon_dates must not be empty".into()))?;
    let last_date = *coupon_dates
        .iter()
        .max()
        .ok_or_else(|| QlError::MissingData("coupon_dates must not be empty".into()))?;

    if d1 < first_date || d2 > last_date {
        return Err(QlError::OutOfRange(format!(
            "Dates out of range of schedule: date 1: {d1}, date 2: {d2}, first date: {first_date}, last date: {last_date}"
        )));
    }

    let mut year_fraction_sum = 0.0;
    for pair in coupon_dates.windows(2) {
        let start_reference_period = pair[0];
        let end_reference_period = pair[1];
        if d1 < end_reference_period && d2 > start_reference_period {
            year_fraction_sum += year_fraction_with_reference_dates(
                d1.max(start_reference_period),
                d2.min(end_reference_period),
                start_reference_period,
                end_reference_period,
            );
        }
    }
    Ok(year_fraction_sum)
}

fn isma_with_schedule_year_fraction(coupon_dates: &[Date], d1: Date, d2: Date) -> Time {
    try_isma_with_schedule_year_fraction(coupon_dates, d1, d2).unwrap_or_else(|e| panic!("{e}"))
}

fn old_isma_year_fraction(d1: Date, d2: Date, d3: Option<Date>, d4: Option<Date>) -> Time {
    if d1 == d2 {
        return 0.0;
    }

    if d1 > d2 {
        return -old_isma_year_fraction(d2, d1, d3, d4);
    }

    // When the reference period is not specified, try taking it equal to (d1, d2).
    let mut ref_period_start = d3.unwrap_or(d1);
    let mut ref_period_end = d4.unwrap_or(d2);

    assert!(
        ref_period_end > ref_period_start && ref_period_end > d1,
        "invalid reference period: date 1: {d1}, date 2: {d2}, reference period start: {ref_period_start}, reference period end: {ref_period_end}"
    );

    // Estimate roughly the length in months of a period.
    let mut months =
        (12.0 * f64::from(ref_period_end - ref_period_start) / 365.0).round() as Integer;

    // For short periods...
    if months == 0 {
        // ...take the reference period as 1 year from d1.
        ref_period_start = d1;
        ref_period_end = d1 + Period::new(1, TimeUnit::Years);
        months = 12;
    }

    let period = f64::from(months) / 12.0;

    if d2 <= ref_period_end {
        // Here ref_period_end is a future (notional?) payment date.
        if d1 >= ref_period_start {
            // ref_period_start <= d1 <= d2 <= ref_period_end
            period * Date::days_between(d1, d2)
                / Date::days_between(ref_period_start, ref_period_end)
        } else {
            // d1 < ref_period_start < ref_period_end AND d2 <= ref_period_end
            // Long first coupon: compute the last notional payment date.
            let previous_ref = ref_period_start - Period::new(months, TimeUnit::Months);

            if d2 > ref_period_start {
                old_isma_year_fraction(
                    d1,
                    ref_period_start,
                    Some(previous_ref),
                    Some(ref_period_start),
                ) + old_isma_year_fraction(
                    ref_period_start,
                    d2,
                    Some(ref_period_start),
                    Some(ref_period_end),
                )
            } else {
                old_isma_year_fraction(d1, d2, Some(previous_ref), Some(ref_period_start))
            }
        }
    } else {
        // d1 < ref_period_end < d2 AND ref_period_start < ref_period_end
        assert!(
            ref_period_start <= d1,
            "invalid dates: d1 < refPeriodStart < refPeriodEnd < d2"
        );
        // Now: ref_period_start <= d1 < ref_period_end < d2

        // The part from d1 to ref_period_end:
        let mut sum = old_isma_year_fraction(
            d1,
            ref_period_end,
            Some(ref_period_start),
            Some(ref_period_end),
        );

        // The part from ref_period_end to d2:
        // Count how many regular periods are in [ref_period_end, d2], then add the remainder.
        let mut i: Integer = 0;
        let (new_ref_start, new_ref_end) = loop {
            let start = ref_period_end + Period::new(months * i, TimeUnit::Months);
            let end = ref_period_end + Period::new(months * (i + 1), TimeUnit::Months);
            if d2 < end {
                break (start, end);
            }
            sum += period;
            i += 1;
        };
        sum += old_isma_year_fraction(new_ref_start, d2, Some(new_ref_start), Some(new_ref_end));
        sum
    }
}

fn isda_year_fraction(d1: Date, d2: Date) -> Time {
    if d1 == d2 {
        return 0.0;
    }

    if d1 > d2 {
        return -isda_year_fraction(d2, d1);
    }

    let y1 = d1.year();
    let y2 = d2.year();
    let days_in_y1 = if Date::is_leap(y1).unwrap_or(false) {
        366
    } else {
        365
    };
    let dib1 = f64::from(days_in_y1);
    let dib2 = if Date::is_leap(y2).unwrap_or(false) {
        366.0
    } else {
        365.0
    };

    // Days from d1 (inclusive) to Jan 1 of y1 + 1, computed without constructing y1 + 1
    // (which would fail when y1 == 2199).
    let days_left_in_y1 = f64::from(days_in_y1 - d1.day_of_year() + 1);
    let days_into_y2 = f64::from(d2.day_of_year() - 1);
    f64::from(y2 - y1 - 1) + days_left_in_y1 / dib1 + days_into_y2 / dib2
}

fn afb_year_fraction(d1: Date, d2: Date) -> Time {
    if d1 == d2 {
        return 0.0;
    }

    if d1 > d2 {
        return -afb_year_fraction(d2, d1);
    }

    let mut new_d2 = d2;
    let mut temp = d2;
    let mut sum = 0.0;
    let one_year = Period::new(1, TimeUnit::Years);
    while temp > d1 {
        let Ok(mut next_temp) = new_d2.checked_sub_period(one_year) else {
            break;
        };
        if next_temp.day_of_month() == 28
            && next_temp.month() == Month::February
            && Date::is_leap(next_temp.year()).unwrap_or(false)
        {
            next_temp += 1;
        }
        temp = next_temp;
        if temp >= d1 {
            sum += 1.0;
            new_d2 = temp;
        }
    }

    let mut den = 365.0;

    if Date::is_leap(new_d2.year()).unwrap_or(false) {
        let feb29 =
            Date::new(29, Month::February, new_d2.year()).expect("Feb 29 in leap year is valid");
        if new_d2 > feb29 && d1 <= feb29 {
            den += 1.0;
        }
    } else if Date::is_leap(d1.year()).unwrap_or(false) {
        let feb29 =
            Date::new(29, Month::February, d1.year()).expect("Feb 29 in leap year is valid");
        if new_d2 > feb29 && d1 <= feb29 {
            den += 1.0;
        }
    }

    sum + Date::days_between(d1, new_d2) / den
}

impl DayCounterImpl for ActualActual {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.convention {
            ActualActualConvention::ISMA | ActualActualConvention::Bond => "Actual/Actual (ISMA)",
            ActualActualConvention::ISDA
            | ActualActualConvention::Historical
            | ActualActualConvention::Actual365 => "Actual/Actual (ISDA)",
            ActualActualConvention::AFB | ActualActualConvention::Euro => "Actual/Actual (AFB)",
        })
    }

    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Time {
        match self.convention {
            ActualActualConvention::ISMA | ActualActualConvention::Bond => {
                if self.schedule_dates.is_empty() {
                    old_isma_year_fraction(d1, d2, ref_period_start, ref_period_end)
                } else {
                    isma_with_schedule_year_fraction(&self.schedule_dates, d1, d2)
                }
            }
            ActualActualConvention::ISDA
            | ActualActualConvention::Historical
            | ActualActualConvention::Actual365 => isda_year_fraction(d1, d2),
            ActualActualConvention::AFB | ActualActualConvention::Euro => afb_year_fraction(d1, d2),
        }
    }

    fn try_year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
    ) -> Result<Time> {
        match self.convention {
            ActualActualConvention::ISMA | ActualActualConvention::Bond => {
                if self.schedule_dates.is_empty() {
                    if d1 != d2 {
                        let lo = d1.min(d2);
                        let rs = ref_period_start.unwrap_or(lo);
                        let re = ref_period_end.unwrap_or_else(|| d1.max(d2));
                        if !(re > rs && re > lo) {
                            return Err(QlError::InvalidArgument(format!(
                                "invalid reference period: d1={d1}, d2={d2}, ref_start={rs}, ref_end={re}"
                            )));
                        }
                        if d1.max(d2) > re && rs > lo {
                            return Err(QlError::InvalidArgument(
                                "invalid dates: d1 < refPeriodStart < refPeriodEnd < d2".into(),
                            ));
                        }
                    }
                    Ok(old_isma_year_fraction(
                        d1,
                        d2,
                        ref_period_start,
                        ref_period_end,
                    ))
                } else {
                    try_isma_with_schedule_year_fraction(&self.schedule_dates, d1, d2)
                }
            }
            ActualActualConvention::ISDA
            | ActualActualConvention::Historical
            | ActualActualConvention::Actual365 => Ok(isda_year_fraction(d1, d2)),
            ActualActualConvention::AFB | ActualActualConvention::Euro => {
                Ok(afb_year_fraction(d1, d2))
            }
        }
    }
}

impl From<ActualActual> for DayCounter {
    fn from(dc: ActualActual) -> Self {
        Self::from_repr(DayCounterRepr::ActualActual(dc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isda_year_2199_does_not_panic() {
        let dc = ActualActual::isda();
        let d1 = Date::new(1, Month::January, 2199).unwrap();
        let d2 = Date::new(1, Month::July, 2199).unwrap();
        let yf = dc.year_fraction(d1, d2, None, None);
        assert!(yf > 0.0 && yf < 1.0);

        let d3 = Date::new(31, Month::December, 2199).unwrap();
        assert!((dc.year_fraction(d1, d3, None, None) - 364.0 / 365.0).abs() < 1e-12);
    }
}
