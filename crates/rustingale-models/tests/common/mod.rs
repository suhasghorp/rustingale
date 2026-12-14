//! Fixtures shared by the market-model integration tests.
#![allow(
    dead_code,
    reason = "each test binary compiles this module and uses a different subset"
)]

use rustingale_core::Time;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::SimpleDayCounter;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Month, Period, TimeUnit,
    schedule::Schedule,
};

/// Fixed evaluation date standing in for the C++ `Settings::evaluationDate()`.
pub fn today() -> Date {
    Date::new(15, Month::June, 2025).unwrap()
}

/// Semiannual `Schedule` dates from `today()` to `today() + years`, backward generation on a
/// `NullCalendar` with `Following` adjustment, as built by every market-model C++ fixture.
pub fn semiannual_dates(years: i32) -> Vec<Date> {
    semiannual_dates_to(Period::new(years, TimeUnit::Years))
}

/// Like [`semiannual_dates`], ending `months` months after `today()`.
pub fn semiannual_dates_months(months: i32) -> Vec<Date> {
    semiannual_dates_to(Period::new(months, TimeUnit::Months))
}

fn semiannual_dates_to(length: Period) -> Vec<Date> {
    let today = today();
    let end = today.checked_add_period(length).unwrap();
    Schedule::new(
        today,
        end,
        Period::new(6, TimeUnit::Months),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap()
    .dates()
    .to_vec()
}

/// `SimpleDayCounter` year fractions from `today()` to each of `dates`.
pub fn simple_times(dates: &[Date]) -> Vec<Time> {
    let dc = DayCounter::new(SimpleDayCounter::new());
    dates
        .iter()
        .map(|&d| dc.year_fraction(today(), d))
        .collect()
}
