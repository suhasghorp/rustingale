//! Calendar trait, handle, business-day adjustment/advancement logic, and
//! Western/Orthodox Easter Monday tables matching `ql/time/calendar.hpp` and `ql/time/calendar.cpp`.

use crate::businessdayconvention::BusinessDayConvention;
use crate::calendars::{
    Australia, Brazil, Canada, China, France, Germany, Italy, Japan, NullCalendar, Switzerland,
    Target, UnitedKingdom, UnitedStates, WeekendsOnly,
};
use crate::date::{Date, Day, SerialNumber, Year};
use crate::period::Period;
use crate::timeunit::TimeUnit;
use crate::weekday::Weekday;
use rustingale_core::{Integer, QlError, Result};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, LazyLock};

static EMPTY_HOLIDAYS: LazyLock<BTreeSet<Date>> = LazyLock::new(BTreeSet::new);

/// Implementation trait for market/country calendars (`Calendar::Impl`).
pub trait CalendarImpl: Send + Sync {
    /// Human-readable calendar name (used for display and equality).
    fn name(&self) -> Cow<'static, str>;

    /// Returns `true` if `date` is a business day under the base calendar rules.
    fn is_business_day(&self, date: Date) -> bool;

    /// Returns `true` if `weekday` is part of the calendar's weekend.
    fn is_weekend(&self, weekday: Weekday) -> bool;
}

#[derive(Clone, Default)]
struct HolidayOverrides {
    added: BTreeSet<Date>,
    removed: BTreeSet<Date>,
}

#[derive(Clone)]
pub(crate) enum CalendarRepr {
    Target(Target),
    Null(NullCalendar),
    WeekendsOnly(WeekendsOnly),
    UnitedStates(UnitedStates),
    UnitedKingdom(UnitedKingdom),
    Japan(Japan),
    Germany(Germany),
    Switzerland(Switzerland),
    China(China),
    Brazil(Brazil),
    France(France),
    Italy(Italy),
    Canada(Canada),
    Australia(Australia),
    Custom(Arc<dyn CalendarImpl>),
}

/// Value-semantic, thread-safe calendar handle (`QuantLib::Calendar`).
///
/// Wraps a built-in calendar inline (or a custom [`CalendarImpl`] via [`Calendar::from_custom`])
/// along with boxed per-instance `added_holidays` and `removed_holidays` overrides so mutating
/// one calendar never leaks across clones or threads.
///
/// # Examples
///
/// ```
/// use rustingale_time::calendars::Target;
/// use rustingale_time::{BusinessDayConvention, Calendar, Date, Month};
///
/// let cal = Calendar::new(Target::new());
/// let saturday = Date::new(6, Month::January, 2024)?;
/// let adj = cal.adjust(saturday, BusinessDayConvention::Following);
/// assert_eq!(adj, Date::new(8, Month::January, 2024)?);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Clone)]
pub struct Calendar {
    repr: CalendarRepr,
    overrides: Option<Box<HolidayOverrides>>,
}

impl Calendar {
    /// Creates a `Calendar` from any built-in calendar or `Into<Calendar>` value.
    pub fn new(calendar: impl Into<Self>) -> Self {
        calendar.into()
    }

    /// Creates a `Calendar` from a custom [`CalendarImpl`].
    pub fn from_custom<C: CalendarImpl + 'static>(calendar: C) -> Self {
        Self {
            repr: CalendarRepr::Custom(Arc::new(calendar)),
            overrides: None,
        }
    }

    pub(crate) fn from_repr(repr: CalendarRepr) -> Self {
        Self {
            repr,
            overrides: None,
        }
    }

    /// Returns the name of this calendar.
    pub fn name(&self) -> Cow<'static, str> {
        match &self.repr {
            CalendarRepr::Target(c) => c.name(),
            CalendarRepr::Null(c) => c.name(),
            CalendarRepr::WeekendsOnly(c) => c.name(),
            CalendarRepr::UnitedStates(c) => c.name(),
            CalendarRepr::UnitedKingdom(c) => c.name(),
            CalendarRepr::Japan(c) => c.name(),
            CalendarRepr::Germany(c) => c.name(),
            CalendarRepr::Switzerland(c) => c.name(),
            CalendarRepr::China(c) => c.name(),
            CalendarRepr::Brazil(c) => c.name(),
            CalendarRepr::France(c) => c.name(),
            CalendarRepr::Italy(c) => c.name(),
            CalendarRepr::Canada(c) => c.name(),
            CalendarRepr::Australia(c) => c.name(),
            CalendarRepr::Custom(c) => c.name(),
        }
    }

    #[inline]
    fn base_is_business_day(&self, date: Date) -> bool {
        match &self.repr {
            CalendarRepr::Target(c) => c.is_business_day(date),
            CalendarRepr::Null(c) => c.is_business_day(date),
            CalendarRepr::WeekendsOnly(c) => c.is_business_day(date),
            CalendarRepr::UnitedStates(c) => c.is_business_day(date),
            CalendarRepr::UnitedKingdom(c) => c.is_business_day(date),
            CalendarRepr::Japan(c) => c.is_business_day(date),
            CalendarRepr::Germany(c) => c.is_business_day(date),
            CalendarRepr::Switzerland(c) => c.is_business_day(date),
            CalendarRepr::China(c) => c.is_business_day(date),
            CalendarRepr::Brazil(c) => c.is_business_day(date),
            CalendarRepr::France(c) => c.is_business_day(date),
            CalendarRepr::Italy(c) => c.is_business_day(date),
            CalendarRepr::Canada(c) => c.is_business_day(date),
            CalendarRepr::Australia(c) => c.is_business_day(date),
            CalendarRepr::Custom(c) => c.is_business_day(date),
        }
    }

    /// Returns the set of custom added holidays on this calendar instance.
    pub fn added_holidays(&self) -> &BTreeSet<Date> {
        self.overrides
            .as_ref()
            .map_or(&*EMPTY_HOLIDAYS, |o| &o.added)
    }

    /// Returns the set of custom removed holidays on this calendar instance.
    pub fn removed_holidays(&self) -> &BTreeSet<Date> {
        self.overrides
            .as_ref()
            .map_or(&*EMPTY_HOLIDAYS, |o| &o.removed)
    }

    /// Clears all custom added and removed holidays on this calendar instance.
    pub fn reset_added_and_removed_holidays(&mut self) {
        self.overrides = None;
    }

    /// Adds a custom holiday to this calendar instance.
    pub fn add_holiday(&mut self, date: Date) {
        if let Some(ov) = &mut self.overrides {
            ov.removed.remove(&date);
        }
        if self.base_is_business_day(date) {
            let ov = self
                .overrides
                .get_or_insert_with(|| Box::new(HolidayOverrides::default()));
            ov.added.insert(date);
        } else if self
            .overrides
            .as_ref()
            .is_some_and(|o| o.added.is_empty() && o.removed.is_empty())
        {
            self.overrides = None;
        }
    }

    /// Removes a holiday (making it a business day) on this calendar instance.
    pub fn remove_holiday(&mut self, date: Date) {
        if let Some(ov) = &mut self.overrides {
            ov.added.remove(&date);
        }
        if !self.base_is_business_day(date) {
            let ov = self
                .overrides
                .get_or_insert_with(|| Box::new(HolidayOverrides::default()));
            ov.removed.insert(date);
        } else if self
            .overrides
            .as_ref()
            .is_some_and(|o| o.added.is_empty() && o.removed.is_empty())
        {
            self.overrides = None;
        }
    }

    /// Returns `true` if `date` is a business day.
    #[inline]
    pub fn is_business_day(&self, date: Date) -> bool {
        if let Some(ov) = &self.overrides {
            if !ov.added.is_empty() && ov.added.contains(&date) {
                return false;
            }
            if !ov.removed.is_empty() && ov.removed.contains(&date) {
                return true;
            }
        }
        self.base_is_business_day(date)
    }

    /// Returns `true` if `date` is a holiday (not a business day).
    #[inline]
    pub fn is_holiday(&self, date: Date) -> bool {
        !self.is_business_day(date)
    }

    /// Returns `true` if `weekday` is a weekend day in this calendar.
    #[inline]
    pub fn is_weekend(&self, weekday: Weekday) -> bool {
        match &self.repr {
            CalendarRepr::Target(c) => c.is_weekend(weekday),
            CalendarRepr::Null(c) => c.is_weekend(weekday),
            CalendarRepr::WeekendsOnly(c) => c.is_weekend(weekday),
            CalendarRepr::UnitedStates(c) => c.is_weekend(weekday),
            CalendarRepr::UnitedKingdom(c) => c.is_weekend(weekday),
            CalendarRepr::Japan(c) => c.is_weekend(weekday),
            CalendarRepr::Germany(c) => c.is_weekend(weekday),
            CalendarRepr::Switzerland(c) => c.is_weekend(weekday),
            CalendarRepr::China(c) => c.is_weekend(weekday),
            CalendarRepr::Brazil(c) => c.is_weekend(weekday),
            CalendarRepr::France(c) => c.is_weekend(weekday),
            CalendarRepr::Italy(c) => c.is_weekend(weekday),
            CalendarRepr::Canada(c) => c.is_weekend(weekday),
            CalendarRepr::Australia(c) => c.is_weekend(weekday),
            CalendarRepr::Custom(c) => c.is_weekend(weekday),
        }
    }

    /// Returns the first business day of the month containing `date`.
    pub fn start_of_month(&self, date: Date) -> Date {
        self.adjust(date.start_of_month(), BusinessDayConvention::Following)
    }

    /// Returns `true` if `date` is on or before the first business day of its month.
    pub fn is_start_of_month(&self, date: Date) -> bool {
        date <= self.start_of_month(date)
    }

    /// Returns the last business day of the month containing `date`.
    pub fn end_of_month(&self, date: Date) -> Date {
        self.adjust(date.end_of_month(), BusinessDayConvention::Preceding)
    }

    /// Returns `true` if `date` is on or after the last business day of its month.
    pub fn is_end_of_month(&self, date: Date) -> bool {
        date >= self.end_of_month(date)
    }

    /// Returns all holidays between `from` and `to` (inclusive).
    pub fn holiday_list(&self, from: Date, to: Date, include_weekends: bool) -> Vec<Date> {
        let mut result = Vec::new();
        let mut d = from;
        while d <= to {
            if self.is_holiday(d) && (include_weekends || !self.is_weekend(d.weekday())) {
                result.push(d);
            }
            if d == Date::max_date() {
                break;
            }
            d += 1;
        }
        result
    }

    /// Returns all business days between `from` and `to` (inclusive).
    pub fn business_day_list(&self, from: Date, to: Date) -> Vec<Date> {
        let mut result = Vec::new();
        let mut d = from;
        while d <= to {
            if self.is_business_day(d) {
                result.push(d);
            }
            if d == Date::max_date() {
                break;
            }
            d += 1;
        }
        result
    }

    /// Adjusts `date` according to `convention` (matching `Calendar::adjust`).
    pub fn adjust(&self, date: Date, convention: BusinessDayConvention) -> Date {
        match convention {
            BusinessDayConvention::Unadjusted => date,
            BusinessDayConvention::Following
            | BusinessDayConvention::ModifiedFollowing
            | BusinessDayConvention::HalfMonthModifiedFollowing => {
                let mut d1 = date;
                while self.is_holiday(d1) {
                    let Ok(next) = d1.checked_add_days(1) else {
                        return d1;
                    };
                    d1 = next;
                }
                if matches!(
                    convention,
                    BusinessDayConvention::ModifiedFollowing
                        | BusinessDayConvention::HalfMonthModifiedFollowing
                ) {
                    if d1.month() != date.month() {
                        return self.adjust(date, BusinessDayConvention::Preceding);
                    }
                    if convention == BusinessDayConvention::HalfMonthModifiedFollowing
                        && date.day_of_month() <= 15
                        && d1.day_of_month() > 15
                    {
                        return self.adjust(date, BusinessDayConvention::Preceding);
                    }
                }
                d1
            }
            BusinessDayConvention::Preceding | BusinessDayConvention::ModifiedPreceding => {
                let mut d1 = date;
                while self.is_holiday(d1) {
                    let Ok(prev) = d1.checked_add_days(-1) else {
                        return d1;
                    };
                    d1 = prev;
                }
                if convention == BusinessDayConvention::ModifiedPreceding
                    && d1.month() != date.month()
                {
                    return self.adjust(date, BusinessDayConvention::Following);
                }
                d1
            }
            BusinessDayConvention::Nearest => {
                let mut d1 = date;
                let mut d2 = date;
                while self.is_holiday(d1) && self.is_holiday(d2) {
                    match (d1.checked_add_days(1), d2.checked_add_days(-1)) {
                        (Ok(n), Ok(p)) => {
                            d1 = n;
                            d2 = p;
                        }
                        (Ok(n), Err(_)) => d1 = n,
                        (Err(_), Ok(p)) => d2 = p,
                        (Err(_), Err(_)) => return date,
                    }
                }
                if self.is_holiday(d1) { d2 } else { d1 }
            }
        }
    }

    /// Advances `date` by `n` units of `unit` under `convention` and `end_of_month`.
    pub fn advance(
        &self,
        date: Date,
        n: Integer,
        unit: TimeUnit,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Result<Date> {
        if n == 0 {
            return Ok(self.adjust(date, convention));
        }
        match unit {
            TimeUnit::Days => {
                let mut d1 = date;
                let mut remaining = n;
                if remaining > 0 {
                    while remaining > 0 {
                        d1 = d1.checked_add_days(1)?;
                        while self.is_holiday(d1) {
                            d1 = d1.checked_add_days(1)?;
                        }
                        remaining -= 1;
                    }
                } else {
                    while remaining < 0 {
                        d1 = d1.checked_add_days(-1)?;
                        while self.is_holiday(d1) {
                            d1 = d1.checked_add_days(-1)?;
                        }
                        remaining += 1;
                    }
                }
                Ok(d1)
            }
            TimeUnit::Weeks => {
                let d1 = date.checked_add_period(Period::new(n, TimeUnit::Weeks))?;
                Ok(self.adjust(d1, convention))
            }
            TimeUnit::Months | TimeUnit::Years => {
                let d1 = date.checked_add_period(Period::new(n, unit))?;
                if end_of_month {
                    if convention == BusinessDayConvention::Unadjusted {
                        if date.is_end_of_month() {
                            return Ok(d1.end_of_month());
                        }
                    } else if self.is_end_of_month(date) {
                        return Ok(self.end_of_month(d1));
                    }
                }
                Ok(self.adjust(d1, convention))
            }
            other => Err(QlError::InvalidArgument(format!(
                "unsupported TimeUnit for Calendar::advance: {other}"
            ))),
        }
    }

    /// Advances `date` by `period` under `convention` and `end_of_month`.
    pub fn advance_period(
        &self,
        date: Date,
        period: Period,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Result<Date> {
        self.advance(
            date,
            period.length(),
            period.units(),
            convention,
            end_of_month,
        )
    }

    /// Calculates the signed number of business days between `from` and `to`.
    pub fn business_days_between(
        &self,
        from: Date,
        to: Date,
        include_first: bool,
        include_last: bool,
    ) -> SerialNumber {
        match from.cmp(&to) {
            std::cmp::Ordering::Less => {
                self.days_between_ordered(from, to, include_first, include_last)
            }
            std::cmp::Ordering::Greater => {
                -self.days_between_ordered(to, from, include_last, include_first)
            }
            std::cmp::Ordering::Equal => {
                SerialNumber::from(include_first && include_last && self.is_business_day(from))
            }
        }
    }

    fn days_between_ordered(
        &self,
        from: Date,
        to: Date,
        include_first: bool,
        include_last: bool,
    ) -> SerialNumber {
        let mut res = SerialNumber::from(include_last && self.is_business_day(to));
        let mut d = if include_first {
            from
        } else {
            let Ok(next) = from.checked_add_days(1) else {
                return res;
            };
            next
        };
        while d < to {
            if self.is_business_day(d) {
                res += 1;
            }
            let Ok(next) = d.checked_add_days(1) else {
                break;
            };
            d = next;
        }
        res
    }
}

impl PartialEq for Calendar {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
            && self.added_holidays() == other.added_holidays()
            && self.removed_holidays() == other.removed_holidays()
    }
}

impl Eq for Calendar {}

impl fmt::Debug for Calendar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Calendar")
            .field("name", &self.name())
            .finish()
    }
}

impl fmt::Display for Calendar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Standard Western weekend predicate (`Saturday` or `Sunday`).
#[inline]
pub const fn is_western_weekend(w: Weekday) -> bool {
    matches!(w, Weekday::Saturday | Weekday::Sunday)
}

/// Day-of-year (`1`-based) of Western (Gregorian) Easter Monday for `year` in `1901..=2199`,
/// or `None` outside that range.
///
/// Exact port of `Calendar::WesternImpl::easterMonday`.
pub const fn western_easter_monday(year: Year) -> Option<Day> {
    #[rustfmt::skip]
    const EASTER_MONDAY: [u8; 299] = [
              98,  90, 103,  95, 114, 106,  91, 111, 102,   // 1901-1909
         87, 107,  99,  83, 103,  95, 115,  99,  91, 111,   // 1910-1919
         96,  87, 107,  92, 112, 103,  95, 108, 100,  91,   // 1920-1929
        111,  96,  88, 107,  92, 112, 104,  88, 108, 100,   // 1930-1939
         85, 104,  96, 116, 101,  92, 112,  97,  89, 108,   // 1940-1949
        100,  85, 105,  96, 109, 101,  93, 112,  97,  89,   // 1950-1959
        109,  93, 113, 105,  90, 109, 101,  86, 106,  97,   // 1960-1969
         89, 102,  94, 113, 105,  90, 110, 101,  86, 106,   // 1970-1979
         98, 110, 102,  94, 114,  98,  90, 110,  95,  86,   // 1980-1989
        106,  91, 111, 102,  94, 107,  99,  90, 103,  95,   // 1990-1999
        115, 106,  91, 111, 103,  87, 107,  99,  84, 103,   // 2000-2009
         95, 115, 100,  91, 111,  96,  88, 107,  92, 112,   // 2010-2019
        104,  95, 108, 100,  92, 111,  96,  88, 108,  92,   // 2020-2029
        112, 104,  89, 108, 100,  85, 105,  96, 116, 101,   // 2030-2039
         93, 112,  97,  89, 109, 100,  85, 105,  97, 109,   // 2040-2049
        101,  93, 113,  97,  89, 109,  94, 113, 105,  90,   // 2050-2059
        110, 101,  86, 106,  98,  89, 102,  94, 114, 105,   // 2060-2069
         90, 110, 102,  86, 106,  98, 111, 102,  94, 114,   // 2070-2079
         99,  90, 110,  95,  87, 106,  91, 111, 103,  94,   // 2080-2089
        107,  99,  91, 103,  95, 115, 107,  91, 111, 103,   // 2090-2099
         88, 108, 100,  85, 105,  96, 109, 101,  93, 112,   // 2100-2109
         97,  89, 109,  93, 113, 105,  90, 109, 101,  86,   // 2110-2119
        106,  97,  89, 102,  94, 113, 105,  90, 110, 101,   // 2120-2129
         86, 106,  98, 110, 102,  94, 114,  98,  90, 110,   // 2130-2139
         95,  86, 106,  91, 111, 102,  94, 107,  99,  90,   // 2140-2149
        103,  95, 115, 106,  91, 111, 103,  87, 107,  99,   // 2150-2159
         84, 103,  95, 115, 100,  91, 111,  96,  88, 107,   // 2160-2169
         92, 112, 104,  95, 108, 100,  92, 111,  96,  88,   // 2170-2179
        108,  92, 112, 104,  89, 108, 100,  85, 105,  96,   // 2180-2189
        116, 101,  93, 112,  97,  89, 109, 100,  85, 105,   // 2190-2199
    ];
    if year < 1901 || year > 2199 {
        return None;
    }
    Some(EASTER_MONDAY[(year - 1901) as usize] as Day)
}

/// Day-of-year (`1`-based) of Orthodox (Julian) Easter Monday for `year` in `1901..=2199`,
/// or `None` outside that range.
///
/// Exact port of `Calendar::OrthodoxImpl::easterMonday`.
pub const fn orthodox_easter_monday(year: Year) -> Option<Day> {
    #[rustfmt::skip]
    const EASTER_MONDAY: [u8; 299] = [
             105, 118, 110, 102, 121, 106, 126, 118, 102,   // 1901-1909
        122, 114,  99, 118, 110,  95, 115, 106, 126, 111,   // 1910-1919
        103, 122, 107,  99, 119, 110, 123, 115, 107, 126,   // 1920-1929
        111, 103, 123, 107,  99, 119, 104, 123, 115, 100,   // 1930-1939
        120, 111,  96, 116, 108, 127, 112, 104, 124, 115,   // 1940-1949
        100, 120, 112,  96, 116, 108, 128, 112, 104, 124,   // 1950-1959
        109, 100, 120, 105, 125, 116, 101, 121, 113, 104,   // 1960-1969
        117, 109, 101, 120, 105, 125, 117, 101, 121, 113,   // 1970-1979
         98, 117, 109, 129, 114, 105, 125, 110, 102, 121,   // 1980-1989
        106,  98, 118, 109, 122, 114, 106, 118, 110, 102,   // 1990-1999
        122, 106, 126, 118, 103, 122, 114,  99, 119, 110,   // 2000-2009
         95, 115, 107, 126, 111, 103, 123, 107,  99, 119,   // 2010-2019
        111, 123, 115, 107, 127, 111, 103, 123, 108,  99,   // 2020-2029
        119, 104, 124, 115, 100, 120, 112,  96, 116, 108,   // 2030-2039
        128, 112, 104, 124, 116, 100, 120, 112,  97, 116,   // 2040-2049
        108, 128, 113, 104, 124, 109, 101, 120, 105, 125,   // 2050-2059
        117, 101, 121, 113, 105, 117, 109, 101, 121, 105,   // 2060-2069
        125, 110, 102, 121, 113,  98, 118, 109, 129, 114,   // 2070-2079
        106, 125, 110, 102, 122, 106,  98, 118, 110, 122,   // 2080-2089
        114,  99, 119, 110, 102, 115, 107, 126, 118, 103,   // 2090-2099
        123, 115, 100, 120, 112,  96, 116, 108, 128, 112,   // 2100-2109
        104, 124, 109, 100, 120, 105, 125, 116, 108, 121,   // 2110-2119
        113, 104, 124, 109, 101, 120, 105, 125, 117, 101,   // 2120-2129
        121, 113,  98, 117, 109, 129, 114, 105, 125, 110,   // 2130-2139
        102, 121, 113,  98, 118, 109, 129, 114, 106, 125,   // 2140-2149
        110, 102, 122, 106, 126, 118, 103, 122, 114,  99,   // 2150-2159
        119, 110, 102, 115, 107, 126, 111, 103, 123, 114,   // 2160-2169
         99, 119, 111, 130, 115, 107, 127, 111, 103, 123,   // 2170-2179
        108,  99, 119, 104, 124, 115, 100, 120, 112, 103,   // 2180-2189
        116, 108, 128, 119, 104, 124, 116, 100, 120, 112,   // 2190-2199
    ];
    if year < 1901 || year > 2199 {
        return None;
    }
    Some(EASTER_MONDAY[(year - 1901) as usize] as Day)
}
