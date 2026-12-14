//! Inverse day-counter helper matching `ql/time/daycounters/yearfractiontodate.hpp`
//! and `ql/time/daycounters/yearfractiontodate.cpp`.

use crate::date::{Date, MAX_SERIAL_NUMBER, MIN_SERIAL_NUMBER};
use crate::daycounter::DayCounter;
use crate::period::Period;
use crate::timeunit::TimeUnit;
use rustingale_core::{Integer, QL_EPSILON, Time, close_enough};

fn add_days_clamped(date: Date, days: i64) -> Date {
    let serial = (i64::from(date.serial_number()) + days)
        .clamp(i64::from(MIN_SERIAL_NUMBER), i64::from(MAX_SERIAL_NUMBER)) as i32;
    Date::from_serial(serial).expect("clamped serial number is always valid")
}

/// Finds the [`Date`] `d` whose year fraction from `reference_date` under `day_counter`
/// best matches `t` (`QuantLib::yearFractionToDate`).
pub fn year_fraction_to_date(day_counter: &DayCounter, reference_date: Date, t: Time) -> Date {
    let mut guess_date = add_days_clamped(reference_date, (t * 365.25).round() as i64);
    let mut guess_time = day_counter.year_fraction(reference_date, guess_date);

    guess_date = add_days_clamped(guess_date, ((t - guess_time) * 365.25).round() as i64);
    guess_time = day_counter.year_fraction(reference_date, guess_date);

    if close_enough(guess_time, t) {
        return guess_date;
    }

    let search_direction = 1.0_f64.copysign(t - guess_time) as Integer;
    let search_dir_f = f64::from(search_direction);
    let comp_t = t + search_dir_f * 500.0 * QL_EPSILON;

    for unit in [TimeUnit::Years, TimeUnit::Months, TimeUnit::Days] {
        while let Ok(next_date) = guess_date.checked_add_period(Period::new(search_direction, unit))
        {
            if search_dir_f * (day_counter.year_fraction(reference_date, next_date) - comp_t) < 0.0
            {
                guess_date = next_date;
            } else {
                break;
            }
        }
    }

    guess_time = day_counter.year_fraction(reference_date, guess_date);

    let Ok(next_day) = guess_date.checked_add_period(Period::new(search_direction, TimeUnit::Days))
    else {
        return guess_date;
    };
    if close_enough(guess_time, t)
        || (day_counter.year_fraction(reference_date, next_day) - comp_t).abs()
            > (guess_time - comp_t).abs()
    {
        guess_date
    } else {
        next_day
    }
}

/// Rounds a date to the start of its day (`QuantLib::roundToDayStart`).
///
/// Since [`Date`] has whole-day resolution, this returns `d` unchanged.
#[inline]
pub const fn round_to_day_start(d: Date) -> Date {
    d
}
