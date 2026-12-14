//! 30/360 day-count conventions matching `ql/time/daycounters/thirty360.hpp`
//! and `ql/time/daycounters/thirty360.cpp`.

use crate::date::{Date, Day, Month, SerialNumber, Year};
use crate::daycounter::{DayCounter, DayCounterImpl, DayCounterRepr};
use rustingale_core::Time;
use std::borrow::Cow;

/// Variant of the 30/360 day-count convention (`Thirty360::Convention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Thirty360Convention {
    /// US 30/360 convention (`30/360 (US)`).
    USA,
    /// Bond Basis convention (`30/360 (Bond Basis)`), also known as `US (ISMA)`.
    BondBasis,
    /// European 30E/360 convention (`30E/360 (Eurobond Basis)`).
    European,
    /// Alias for [`Thirty360Convention::European`].
    EurobondBasis,
    /// Italian 30/360 convention (`30/360 (Italian)`).
    Italian,
    /// German 30E/360 ISDA convention (alias for [`Thirty360Convention::ISDA`]).
    German,
    /// Alias for [`Thirty360Convention::BondBasis`].
    ISMA,
    /// 30E/360 ISDA convention (`30E/360 (ISDA)`), optionally taking a termination date.
    ISDA,
    /// NASD 30/360 convention (`30/360 (NASD)`).
    NASD,
}

/// 30/360 day-count convention (`QuantLib::Thirty360`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Thirty360 {
    convention: Thirty360Convention,
    termination_date: Option<Date>,
}

impl Thirty360 {
    /// Creates a `Thirty360` day counter with the specified convention and no termination date.
    pub const fn new(convention: Thirty360Convention) -> Self {
        Self {
            convention,
            termination_date: None,
        }
    }

    /// Creates a `Thirty360` day counter with an optional termination date (used by `ISDA` / `German`).
    pub const fn with_termination_date(
        convention: Thirty360Convention,
        termination_date: Option<Date>,
    ) -> Self {
        Self {
            convention,
            termination_date,
        }
    }

    /// Creates a `30E/360 (ISDA)` day counter with an optional termination date.
    pub const fn isda(termination_date: Option<Date>) -> Self {
        Self::with_termination_date(Thirty360Convention::ISDA, termination_date)
    }

    /// Returns the convention variant of this day counter.
    pub const fn convention(self) -> Thirty360Convention {
        self.convention
    }

    /// Returns the optional termination date (relevant for `ISDA` / `German`).
    pub const fn termination_date(self) -> Option<Date> {
        self.termination_date
    }
}

fn is_last_of_february(d: Day, m: Month, y: Year) -> bool {
    m == Month::February && d == 28 + Day::from(Date::is_leap(y).unwrap_or(false))
}

fn us_day_count(d1: Date, d2: Date) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month();
    let mm2 = d2.month();
    let yy1 = d1.year();
    let yy2 = d2.year();

    // NOTE: the order of checks is important.
    if is_last_of_february(dd1, mm1, yy1) {
        if is_last_of_february(dd2, mm2, yy2) {
            dd2 = 30;
        }
        dd1 = 30;
    }
    if dd2 == 31 && dd1 >= 30 {
        dd2 = 30;
    }
    if dd1 == 31 {
        dd1 = 30;
    }

    360 * (yy2 - yy1) + 30 * (mm2.number() - mm1.number()) + (dd2 - dd1)
}

fn isma_day_count(d1: Date, d2: Date) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month().number();
    let mm2 = d2.month().number();
    let yy1 = d1.year();
    let yy2 = d2.year();

    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 && dd1 == 30 {
        dd2 = 30;
    }

    360 * (yy2 - yy1) + 30 * (mm2 - mm1) + (dd2 - dd1)
}

fn eu_day_count(d1: Date, d2: Date) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month().number();
    let mm2 = d2.month().number();
    let yy1 = d1.year();
    let yy2 = d2.year();

    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 {
        dd2 = 30;
    }

    360 * (yy2 - yy1) + 30 * (mm2 - mm1) + (dd2 - dd1)
}

fn it_day_count(d1: Date, d2: Date) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month();
    let mm2 = d2.month();
    let yy1 = d1.year();
    let yy2 = d2.year();

    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 {
        dd2 = 30;
    }

    if mm1 == Month::February && dd1 > 27 {
        dd1 = 30;
    }
    if mm2 == Month::February && dd2 > 27 {
        dd2 = 30;
    }

    360 * (yy2 - yy1) + 30 * (mm2.number() - mm1.number()) + (dd2 - dd1)
}

fn isda_day_count(d1: Date, d2: Date, termination_date: Option<Date>) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month();
    let mm2 = d2.month();
    let yy1 = d1.year();
    let yy2 = d2.year();

    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 {
        dd2 = 30;
    }

    if is_last_of_february(dd1, mm1, yy1) {
        dd1 = 30;
    }

    if termination_date != Some(d2) && is_last_of_february(dd2, mm2, yy2) {
        dd2 = 30;
    }

    360 * (yy2 - yy1) + 30 * (mm2.number() - mm1.number()) + (dd2 - dd1)
}

fn nasd_day_count(d1: Date, d2: Date) -> SerialNumber {
    let mut dd1 = d1.day_of_month();
    let mut dd2 = d2.day_of_month();
    let mm1 = d1.month().number();
    let mut mm2 = d2.month().number();
    let yy1 = d1.year();
    let yy2 = d2.year();

    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 && dd1 >= 30 {
        dd2 = 30;
    }
    if dd2 == 31 && dd1 < 30 {
        dd2 = 1;
        mm2 += 1;
    }

    360 * (yy2 - yy1) + 30 * (mm2 - mm1) + (dd2 - dd1)
}

impl DayCounterImpl for Thirty360 {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.convention {
            Thirty360Convention::USA => "30/360 (US)",
            Thirty360Convention::ISMA | Thirty360Convention::BondBasis => "30/360 (Bond Basis)",
            Thirty360Convention::European | Thirty360Convention::EurobondBasis => {
                "30E/360 (Eurobond Basis)"
            }
            Thirty360Convention::Italian => "30/360 (Italian)",
            Thirty360Convention::ISDA | Thirty360Convention::German => "30E/360 (ISDA)",
            Thirty360Convention::NASD => "30/360 (NASD)",
        })
    }

    fn day_count(&self, d1: Date, d2: Date) -> SerialNumber {
        match self.convention {
            Thirty360Convention::USA => us_day_count(d1, d2),
            Thirty360Convention::ISMA | Thirty360Convention::BondBasis => isma_day_count(d1, d2),
            Thirty360Convention::European | Thirty360Convention::EurobondBasis => {
                eu_day_count(d1, d2)
            }
            Thirty360Convention::Italian => it_day_count(d1, d2),
            Thirty360Convention::ISDA | Thirty360Convention::German => {
                isda_day_count(d1, d2, self.termination_date)
            }
            Thirty360Convention::NASD => nasd_day_count(d1, d2),
        }
    }

    fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        _ref_period_start: Option<Date>,
        _ref_period_end: Option<Date>,
    ) -> Time {
        f64::from(self.day_count(d1, d2)) / 360.0
    }
}

impl From<Thirty360> for DayCounter {
    fn from(dc: Thirty360) -> Self {
        Self::from_repr(DayCounterRepr::Thirty360(dc))
    }
}
