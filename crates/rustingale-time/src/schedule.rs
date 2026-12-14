//! Payment schedule generation matching `ql/time/schedule.hpp` and `ql/time/schedule.cpp`.

use crate::businessdayconvention::BusinessDayConvention;
use crate::calendar::Calendar;
use crate::calendars::null_calendar::NullCalendar;
use crate::date::Date;
use crate::dategenerationrule::DateGenerationRule;
use crate::frequency::Frequency;
use crate::imm::Imm;
use crate::period::Period;
use crate::timeunit::TimeUnit;
use crate::weekday::Weekday;
use rustingale_core::{Integer, QlError, Result, Size};

/// Payment or coupon date schedule (`QuantLib::Schedule`).
///
/// # Examples
///
/// ```
/// use rustingale_time::calendars::Target;
/// use rustingale_time::{
///     BusinessDayConvention, Date, DateGenerationRule, MakeSchedule, Month, Period, TimeUnit,
/// };
///
/// let sch = MakeSchedule::new()
///     .from(Date::new(1, Month::January, 2024)?)
///     .to(Date::new(1, Month::January, 2025)?)
///     .with_tenor(Period::new(6, TimeUnit::Months))
///     .with_calendar(Target::new())
///     .with_convention(BusinessDayConvention::ModifiedFollowing)
///     .with_rule(DateGenerationRule::Forward)
///     .build()?;
/// assert_eq!(sch.len(), 3);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Schedule {
    tenor: Option<Period>,
    calendar: Calendar,
    convention: BusinessDayConvention,
    termination_date_convention: Option<BusinessDayConvention>,
    rule: Option<DateGenerationRule>,
    end_of_month: Option<bool>,
    first_date: Option<Date>,
    next_to_last_date: Option<Date>,
    dates: Vec<Date>,
    is_regular: Vec<bool>,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            tenor: None,
            calendar: NullCalendar::new().into(),
            convention: BusinessDayConvention::Unadjusted,
            termination_date_convention: None,
            rule: None,
            end_of_month: None,
            first_date: None,
            next_to_last_date: None,
            dates: Vec::new(),
            is_regular: Vec::new(),
        }
    }
}

impl Schedule {
    /// Constructs a `Schedule` directly from a pre-built list of dates and optional metadata.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_dates(
        dates: Vec<Date>,
        calendar: Calendar,
        convention: BusinessDayConvention,
        termination_date_convention: Option<BusinessDayConvention>,
        tenor: Option<Period>,
        rule: Option<DateGenerationRule>,
        end_of_month: Option<bool>,
        is_regular: Vec<bool>,
    ) -> Result<Self> {
        let eom = match tenor {
            Some(t) if !allows_end_of_month(t) => Some(false),
            _ => end_of_month,
        };
        if !is_regular.is_empty() && (dates.is_empty() || is_regular.len() != dates.len() - 1) {
            return Err(QlError::InvalidArgument(format!(
                "isRegular size ({}) must be zero or equal to dates.len() - 1 ({})",
                is_regular.len(),
                dates.len().saturating_sub(1)
            )));
        }
        Ok(Self {
            tenor,
            calendar,
            convention,
            termination_date_convention,
            rule,
            end_of_month: eom,
            first_date: None,
            next_to_last_date: None,
            dates,
            is_regular,
        })
    }

    /// Rule-based `Schedule` constructor matching QuantLib's primary `Schedule` constructor.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    pub fn new(
        effective_date: Date,
        termination_date: Date,
        tenor: Period,
        calendar: Calendar,
        convention: BusinessDayConvention,
        termination_date_convention: BusinessDayConvention,
        rule: DateGenerationRule,
        end_of_month: bool,
        first_date: Option<Date>,
        next_to_last_date: Option<Date>,
    ) -> Result<Self> {
        if effective_date >= termination_date {
            return Err(QlError::InvalidArgument(format!(
                "effective date ({effective_date}) later than or equal to termination date ({termination_date})"
            )));
        }

        let mut actual_tenor = tenor;
        let actual_rule = if tenor.length() == 0 {
            DateGenerationRule::Zero
        } else {
            if tenor.length() < 0 {
                return Err(QlError::InvalidArgument(format!(
                    "non positive tenor ({tenor}) not allowed"
                )));
            }
            rule
        };

        let eom = allows_end_of_month(actual_tenor) && end_of_month;
        let first = first_date.filter(|&d| d != effective_date);
        let next_to_last = next_to_last_date.filter(|&d| d != termination_date);

        if let Some(fd) = first {
            match actual_rule {
                DateGenerationRule::Backward | DateGenerationRule::Forward => {
                    if fd <= effective_date || fd > termination_date {
                        return Err(QlError::InvalidArgument(format!(
                            "first date ({fd}) out of effective-termination date range ({effective_date}, {termination_date}]"
                        )));
                    }
                }
                DateGenerationRule::ThirdWednesday => {
                    if !Imm::is_imm_date(fd, false) {
                        return Err(QlError::InvalidArgument(format!(
                            "first date ({fd}) is not an IMM date"
                        )));
                    }
                }
                _ => {
                    return Err(QlError::InvalidArgument(format!(
                        "first date incompatible with {actual_rule} date generation rule"
                    )));
                }
            }
        }

        if let Some(ntld) = next_to_last {
            match actual_rule {
                DateGenerationRule::Backward | DateGenerationRule::Forward => {
                    if ntld < effective_date || ntld >= termination_date {
                        return Err(QlError::InvalidArgument(format!(
                            "next to last date ({ntld}) out of effective-termination date range [{effective_date}, {termination_date})"
                        )));
                    }
                }
                DateGenerationRule::ThirdWednesday => {
                    if !Imm::is_imm_date(ntld, false) {
                        return Err(QlError::InvalidArgument(format!(
                            "next-to-last date ({ntld}) is not an IMM date"
                        )));
                    }
                }
                _ => {
                    return Err(QlError::InvalidArgument(format!(
                        "next to last date incompatible with {actual_rule} date generation rule"
                    )));
                }
            }
        }

        let null_calendar: Calendar = NullCalendar::new().into();
        let mut periods: Integer = 1;
        let mut dates: Vec<Date> = Vec::new();
        let mut is_regular: Vec<bool> = Vec::new();
        let mut seed = effective_date;

        match actual_rule {
            DateGenerationRule::Zero => {
                actual_tenor = Period::new(0, TimeUnit::Years);
                dates.push(effective_date);
                dates.push(termination_date);
                is_regular.push(true);
            }
            DateGenerationRule::Backward => {
                dates.push(termination_date);
                seed = termination_date;
                if let Some(ntld) = next_to_last {
                    dates.push(ntld);
                    let temp = null_calendar.advance_period(
                        seed,
                        -periods * actual_tenor,
                        convention,
                        eom,
                    )?;
                    is_regular.push(temp == ntld);
                    seed = ntld;
                }

                let exit_date = first.unwrap_or(effective_date);
                loop {
                    let temp = null_calendar.advance_period(
                        seed,
                        -periods * actual_tenor,
                        convention,
                        eom,
                    )?;
                    if temp < exit_date {
                        if let Some(fd) = first
                            && let Some(&last_date) = dates.last()
                            && calendar.adjust(last_date, convention)
                                != calendar.adjust(fd, convention)
                        {
                            dates.push(fd);
                            let prev = dates[dates.len() - 2];
                            let expected = null_calendar.advance_period(
                                prev,
                                -actual_tenor,
                                convention,
                                eom,
                            )?;
                            is_regular.push(expected == fd);
                        }
                        break;
                    }
                    if dates.last().is_some_and(|&d| {
                        calendar.adjust(d, convention) != calendar.adjust(temp, convention)
                    }) {
                        dates.push(temp);
                        is_regular.push(true);
                    }
                    periods += 1;
                }

                if dates.last().is_some_and(|&d| {
                    calendar.adjust(d, convention) != calendar.adjust(effective_date, convention)
                }) {
                    dates.push(effective_date);
                    let prev = dates[dates.len() - 2];
                    let expected =
                        null_calendar.advance_period(prev, -actual_tenor, convention, eom)?;
                    is_regular.push(expected == effective_date);
                }
                dates.reverse();
                is_regular.reverse();
            }
            DateGenerationRule::Forward
            | DateGenerationRule::Twentieth
            | DateGenerationRule::TwentiethIMM
            | DateGenerationRule::ThirdWednesday
            | DateGenerationRule::ThirdWednesdayInclusive
            | DateGenerationRule::OldCDS
            | DateGenerationRule::CDS
            | DateGenerationRule::CDS2015 => {
                if actual_rule != DateGenerationRule::Forward && eom {
                    return Err(QlError::InvalidArgument(format!(
                        "endOfMonth convention incompatible with {actual_rule} date generation rule"
                    )));
                }

                if matches!(
                    actual_rule,
                    DateGenerationRule::CDS | DateGenerationRule::CDS2015
                ) {
                    let prev20 = previous_twentieth(effective_date, actual_rule)?;
                    if calendar.adjust(prev20, convention) > effective_date {
                        dates.push(prev20.checked_sub_period(Period::new(3, TimeUnit::Months))?);
                        is_regular.push(true);
                    }
                    dates.push(prev20);
                } else {
                    dates.push(effective_date);
                }

                seed = *dates
                    .last()
                    .expect("dates has at least one entry after start initialization");

                if let Some(fd) = first {
                    dates.push(fd);
                    let temp = null_calendar.advance_period(
                        seed,
                        periods * actual_tenor,
                        convention,
                        eom,
                    )?;
                    is_regular.push(temp == fd);
                    seed = fd;
                } else if matches!(
                    actual_rule,
                    DateGenerationRule::Twentieth
                        | DateGenerationRule::TwentiethIMM
                        | DateGenerationRule::OldCDS
                        | DateGenerationRule::CDS
                        | DateGenerationRule::CDS2015
                ) {
                    let mut next20 = next_twentieth(effective_date, actual_rule)?;
                    if actual_rule == DateGenerationRule::OldCDS && next20 - effective_date < 30 {
                        next20 = next_twentieth(next20.checked_add_days(1)?, actual_rule)?;
                    }
                    if next20 != effective_date {
                        dates.push(next20);
                        is_regular.push(matches!(
                            actual_rule,
                            DateGenerationRule::CDS | DateGenerationRule::CDS2015
                        ));
                        seed = next20;
                    }
                }

                let exit_date = next_to_last.unwrap_or(termination_date);
                loop {
                    let temp = null_calendar.advance_period(
                        seed,
                        periods * actual_tenor,
                        convention,
                        eom,
                    )?;
                    if temp > exit_date {
                        if let Some(ntld) = next_to_last
                            && let Some(&last_date) = dates.last()
                            && calendar.adjust(last_date, convention)
                                != calendar.adjust(ntld, convention)
                        {
                            dates.push(ntld);
                            let prev = dates[dates.len() - 2];
                            let expected = null_calendar.advance_period(
                                prev,
                                actual_tenor,
                                convention,
                                eom,
                            )?;
                            is_regular.push(expected == ntld);
                        }
                        break;
                    }
                    if dates.last().is_some_and(|&d| {
                        calendar.adjust(d, convention) != calendar.adjust(temp, convention)
                    }) {
                        dates.push(temp);
                        is_regular.push(true);
                    }
                    periods += 1;
                }

                if dates.last().is_some_and(|&d| {
                    calendar.adjust(d, termination_date_convention)
                        != calendar.adjust(termination_date, termination_date_convention)
                }) {
                    if matches!(
                        actual_rule,
                        DateGenerationRule::Twentieth
                            | DateGenerationRule::TwentiethIMM
                            | DateGenerationRule::OldCDS
                            | DateGenerationRule::CDS
                            | DateGenerationRule::CDS2015
                    ) {
                        dates.push(next_twentieth(termination_date, actual_rule)?);
                        is_regular.push(true);
                    } else {
                        dates.push(termination_date);
                        is_regular.push(false);
                    }
                }
            }
        }

        // Adjustments
        if actual_rule == DateGenerationRule::ThirdWednesday {
            for i in 1..dates.len().saturating_sub(1) {
                dates[i] =
                    Date::nth_weekday(3, Weekday::Wednesday, dates[i].month(), dates[i].year())?;
            }
        } else if actual_rule == DateGenerationRule::ThirdWednesdayInclusive {
            for d in &mut dates {
                *d = Date::nth_weekday(3, Weekday::Wednesday, d.month(), d.year())?;
            }
        }

        if convention != BusinessDayConvention::Unadjusted
            && actual_rule != DateGenerationRule::OldCDS
        {
            dates[0] = calendar.adjust(dates[0], convention);
        }

        if termination_date_convention != BusinessDayConvention::Unadjusted
            && !matches!(
                actual_rule,
                DateGenerationRule::CDS | DateGenerationRule::CDS2015
            )
        {
            let last_idx = dates.len() - 1;
            dates[last_idx] = calendar.adjust(dates[last_idx], termination_date_convention);
        }

        if eom && calendar.is_end_of_month(seed) {
            for i in 1..dates.len().saturating_sub(1) {
                dates[i] = calendar.adjust(dates[i].end_of_month(), convention);
            }
        } else {
            for i in 1..dates.len().saturating_sub(1) {
                dates[i] = calendar.adjust(dates[i], convention);
            }
        }

        // Final safety checks to remove collapsed adjacent dates
        if dates.len() >= 2 && dates[dates.len() - 2] >= dates[dates.len() - 1] {
            let last_date = dates[dates.len() - 1];
            let second_last = dates[dates.len() - 2];
            if is_regular.len() >= 2 {
                let idx = is_regular.len() - 2;
                is_regular[idx] = second_last == last_date;
            }
            let target = dates.len() - 2;
            dates[target] = last_date;
            dates.pop();
            is_regular.pop();
        }
        if dates.len() >= 2 && dates[1] <= dates[0] {
            if is_regular.len() >= 2 {
                is_regular[1] = dates[1] == dates[0];
            }
            dates[1] = dates[0];
            dates.remove(0);
            is_regular.remove(0);
        }

        if dates.len() <= 1 {
            return Err(QlError::InvalidOperation(format!(
                "degenerate single date ({}) schedule",
                dates[0]
            )));
        }

        Ok(Self {
            tenor: Some(actual_tenor),
            calendar,
            convention,
            termination_date_convention: Some(termination_date_convention),
            rule: Some(actual_rule),
            end_of_month: Some(eom),
            first_date: first,
            next_to_last_date: next_to_last,
            dates,
            is_regular,
        })
    }

    /// Number of dates in this schedule.
    #[inline]
    pub fn len(&self) -> Size {
        self.dates.len()
    }

    /// Returns `true` if the schedule has no dates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    /// Returns a slice of all dates in the schedule.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the `i`-th date in the schedule.
    pub fn date(&self, i: Size) -> Result<Date> {
        self.dates.get(i).copied().ok_or_else(|| {
            QlError::OutOfRange(format!(
                "schedule index {i} out of bounds (len {})",
                self.dates.len()
            ))
        })
    }

    /// Returns the first date of the schedule.
    pub fn start_date(&self) -> Result<Date> {
        self.dates
            .first()
            .copied()
            .ok_or_else(|| QlError::InvalidOperation("empty Schedule: no start date".into()))
    }

    /// Returns the last date of the schedule.
    pub fn end_date(&self) -> Result<Date> {
        self.dates
            .last()
            .copied()
            .ok_or_else(|| QlError::InvalidOperation("empty Schedule: no end date".into()))
    }

    /// Returns the first schedule date on or after `ref_date`, if any.
    pub fn next_date(&self, ref_date: Date) -> Option<Date> {
        let idx = self.dates.partition_point(|&d| d < ref_date);
        self.dates.get(idx).copied()
    }

    /// Returns the last schedule date strictly before `ref_date`, if any.
    pub fn previous_date(&self, ref_date: Date) -> Option<Date> {
        let idx = self.dates.partition_point(|&d| d < ref_date);
        if idx > 0 {
            Some(self.dates[idx - 1])
        } else {
            None
        }
    }

    /// Returns `true` if period regularity metadata is available.
    pub fn has_is_regular(&self) -> bool {
        !self.is_regular.is_empty()
    }

    /// Returns whether the `i`-th period (`1`-based, matching QuantLib) is regular.
    pub fn is_regular_period(&self, i: Size) -> Result<bool> {
        if self.is_regular.is_empty() {
            return Err(QlError::MissingData(
                "full interface (isRegular) not available".into(),
            ));
        }
        if i == 0 || i > self.is_regular.len() {
            return Err(QlError::OutOfRange(format!(
                "index ({i}) must be in [1, {}]",
                self.is_regular.len()
            )));
        }
        Ok(self.is_regular[i - 1])
    }

    /// Returns the slice of regularity flags (one per period).
    pub fn is_regular(&self) -> Result<&[bool]> {
        if self.is_regular.is_empty() {
            return Err(QlError::MissingData(
                "full interface (isRegular) not available".into(),
            ));
        }
        Ok(&self.is_regular)
    }

    /// Returns the calendar used by this schedule.
    pub fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// Returns the tenor if available.
    pub fn tenor(&self) -> Option<Period> {
        self.tenor
    }

    /// Returns the business day convention.
    pub fn business_day_convention(&self) -> BusinessDayConvention {
        self.convention
    }

    /// Returns the termination date business day convention if available.
    pub fn termination_date_business_day_convention(&self) -> Option<BusinessDayConvention> {
        self.termination_date_convention
    }

    /// Returns the date generation rule if available.
    pub fn rule(&self) -> Option<DateGenerationRule> {
        self.rule
    }

    /// Returns the end-of-month flag if available.
    pub fn end_of_month(&self) -> Option<bool> {
        self.end_of_month
    }

    /// Returns a copy of this schedule truncated to start at `truncation_date`.
    pub fn after(&self, truncation_date: Date) -> Result<Self> {
        let mut result = self.clone();
        let last = result.end_date()?;
        if truncation_date >= last {
            return Err(QlError::InvalidArgument(format!(
                "truncation date {truncation_date} must be before the last schedule date {last}"
            )));
        }
        if truncation_date > result.dates[0] {
            let drop_count = result.dates.partition_point(|&d| d < truncation_date);
            result.dates.drain(..drop_count);
            if !result.is_regular.is_empty() {
                let reg_drop = drop_count.min(result.is_regular.len());
                result.is_regular.drain(..reg_drop);
            }
            if truncation_date == result.dates[0] {
                result.termination_date_convention = Some(result.convention);
            } else {
                result.dates.insert(0, truncation_date);
                if !result.is_regular.is_empty() {
                    result.is_regular.insert(0, false);
                }
                result.termination_date_convention = Some(BusinessDayConvention::Unadjusted);
            }
            if result
                .next_to_last_date
                .is_some_and(|d| d <= truncation_date)
            {
                result.next_to_last_date = None;
            }
            if result.first_date.is_some_and(|d| d <= truncation_date) {
                result.first_date = None;
            }
        }
        Ok(result)
    }

    /// Returns a copy of this schedule truncated to end at `truncation_date`.
    pub fn until(&self, truncation_date: Date) -> Result<Self> {
        let mut result = self.clone();
        let first = result.start_date()?;
        if truncation_date <= first {
            return Err(QlError::InvalidArgument(format!(
                "truncation date {truncation_date} must be later than schedule first date {first}"
            )));
        }
        if truncation_date < result.end_date()? {
            while result.dates.last().is_some_and(|&d| d > truncation_date) {
                result.dates.pop();
                if !result.is_regular.is_empty() {
                    result.is_regular.pop();
                }
            }
            if result.dates.last().copied() == Some(truncation_date) {
                result.termination_date_convention = Some(result.convention);
            } else {
                result.dates.push(truncation_date);
                if !result.is_regular.is_empty() {
                    result.is_regular.push(false);
                }
                result.termination_date_convention = Some(BusinessDayConvention::Unadjusted);
            }
            if result
                .next_to_last_date
                .is_some_and(|d| d >= truncation_date)
            {
                result.next_to_last_date = None;
            }
            if result.first_date.is_some_and(|d| d >= truncation_date) {
                result.first_date = None;
            }
        }
        Ok(result)
    }
}

impl std::ops::Index<Size> for Schedule {
    type Output = Date;

    fn index(&self, index: Size) -> &Self::Output {
        &self.dates[index]
    }
}

/// Fluent builder for [`Schedule`] matching `QuantLib::MakeSchedule`.
#[must_use = "call .build() to construct the Schedule"]
#[derive(Debug, Clone)]
pub struct MakeSchedule {
    calendar: Option<Calendar>,
    effective_date: Option<Date>,
    termination_date: Option<Date>,
    tenor: Option<Period>,
    convention: Option<BusinessDayConvention>,
    termination_date_convention: Option<BusinessDayConvention>,
    rule: DateGenerationRule,
    end_of_month: bool,
    first_date: Option<Date>,
    next_to_last_date: Option<Date>,
}

impl Default for MakeSchedule {
    fn default() -> Self {
        Self::new()
    }
}

impl MakeSchedule {
    /// Creates a new `MakeSchedule` builder with QuantLib defaults (`Backward`, `end_of_month = false`).
    pub fn new() -> Self {
        Self {
            calendar: None,
            effective_date: None,
            termination_date: None,
            tenor: None,
            convention: None,
            termination_date_convention: None,
            rule: DateGenerationRule::Backward,
            end_of_month: false,
            first_date: None,
            next_to_last_date: None,
        }
    }

    /// Sets the effective (start) date.
    pub fn from(mut self, effective_date: Date) -> Self {
        self.effective_date = Some(effective_date);
        self
    }

    /// Sets the termination (end) date.
    pub fn to(mut self, termination_date: Date) -> Self {
        self.termination_date = Some(termination_date);
        self
    }

    /// Sets the schedule tenor.
    pub fn with_tenor(mut self, tenor: Period) -> Self {
        self.tenor = Some(tenor);
        self
    }

    /// Sets the schedule tenor from a [`Frequency`].
    pub fn with_frequency(mut self, frequency: Frequency) -> Result<Self> {
        self.tenor = Some(Period::from_frequency(frequency)?);
        Ok(self)
    }

    /// Sets the calendar.
    pub fn with_calendar(mut self, calendar: impl Into<Calendar>) -> Self {
        self.calendar = Some(calendar.into());
        self
    }

    /// Sets the business day convention.
    pub fn with_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.convention = Some(convention);
        self
    }

    /// Sets the termination date business day convention.
    pub fn with_termination_date_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.termination_date_convention = Some(convention);
        self
    }

    /// Sets the date generation rule.
    pub fn with_rule(mut self, rule: DateGenerationRule) -> Self {
        self.rule = rule;
        self
    }

    /// Sets the rule to [`DateGenerationRule::Forward`].
    pub fn forwards(mut self) -> Self {
        self.rule = DateGenerationRule::Forward;
        self
    }

    /// Sets the rule to [`DateGenerationRule::Backward`].
    pub fn backwards(mut self) -> Self {
        self.rule = DateGenerationRule::Backward;
        self
    }

    /// Enables or disables the end-of-month convention.
    pub fn end_of_month(mut self, flag: bool) -> Self {
        self.end_of_month = flag;
        self
    }

    /// Sets an explicit first intermediate date.
    pub fn with_first_date(mut self, d: Date) -> Self {
        self.first_date = Some(d);
        self
    }

    /// Sets an explicit next-to-last intermediate date.
    pub fn with_next_to_last_date(mut self, d: Date) -> Self {
        self.next_to_last_date = Some(d);
        self
    }

    /// Builds the [`Schedule`].
    pub fn build(self) -> Result<Schedule> {
        let effective_date = self
            .effective_date
            .ok_or_else(|| QlError::MissingData("effective date not provided".into()))?;
        let termination_date = self
            .termination_date
            .ok_or_else(|| QlError::MissingData("termination date not provided".into()))?;
        let tenor = self
            .tenor
            .ok_or_else(|| QlError::MissingData("tenor/frequency not provided".into()))?;

        let convention = self.convention.unwrap_or(if self.calendar.is_some() {
            BusinessDayConvention::Following
        } else {
            BusinessDayConvention::Unadjusted
        });
        let termination_date_convention = self.termination_date_convention.unwrap_or(convention);
        let calendar = self.calendar.unwrap_or_else(|| NullCalendar::new().into());

        Schedule::new(
            effective_date,
            termination_date,
            tenor,
            calendar,
            convention,
            termination_date_convention,
            self.rule,
            self.end_of_month,
            self.first_date,
            self.next_to_last_date,
        )
    }
}

/// Returns `true` if `tenor` is a positive `Months` or `Years` period (`>= 1M`).
pub fn allows_end_of_month(tenor: Period) -> bool {
    matches!(tenor.units(), TimeUnit::Months | TimeUnit::Years)
        && tenor >= Period::new(1, TimeUnit::Months)
}

/// Returns the date on or before `d` that is the 20th of the month (aligned to IMM months for CDS rules).
pub fn previous_twentieth(d: Date, rule: DateGenerationRule) -> Result<Date> {
    let mut result = Date::new(20, d.month(), d.year())?;
    if result > d {
        result = result.checked_sub_period(Period::new(1, TimeUnit::Months))?;
    }
    if matches!(
        rule,
        DateGenerationRule::TwentiethIMM
            | DateGenerationRule::OldCDS
            | DateGenerationRule::CDS
            | DateGenerationRule::CDS2015
    ) {
        let m = result.month().number();
        if m % 3 != 0 {
            let skip = m % 3;
            result = result.checked_sub_period(Period::new(skip, TimeUnit::Months))?;
        }
    }
    Ok(result)
}

fn next_twentieth(d: Date, rule: DateGenerationRule) -> Result<Date> {
    let mut result = Date::new(20, d.month(), d.year())?;
    if result < d {
        result = result.checked_add_period(Period::new(1, TimeUnit::Months))?;
    }
    if matches!(
        rule,
        DateGenerationRule::TwentiethIMM
            | DateGenerationRule::OldCDS
            | DateGenerationRule::CDS
            | DateGenerationRule::CDS2015
    ) {
        let m = result.month().number();
        if m % 3 != 0 {
            let skip = 3 - (m % 3);
            result = result.checked_add_period(Period::new(skip, TimeUnit::Months))?;
        }
    }
    Ok(result)
}

/// Computes the standard CDS maturity date for `trade_date`, `tenor`, and CDS `rule`
/// (`QuantLib::cdsMaturity`).
///
/// Returns `Ok(None)` when a `0M` `CDS2015` contract has already matured.
pub fn cds_maturity(
    trade_date: Date,
    tenor: Period,
    rule: DateGenerationRule,
) -> Result<Option<Date>> {
    if !matches!(
        rule,
        DateGenerationRule::CDS2015 | DateGenerationRule::CDS | DateGenerationRule::OldCDS
    ) {
        return Err(QlError::InvalidArgument(
            "cds_maturity should only be used with CDS2015, CDS, or OldCDS".into(),
        ));
    }
    if !(tenor.units() == TimeUnit::Years
        || (tenor.units() == TimeUnit::Months && tenor.length() % 3 == 0))
    {
        return Err(QlError::InvalidArgument(
            "cds_maturity expects a tenor that is a multiple of 3 months".into(),
        ));
    }
    if rule == DateGenerationRule::OldCDS && tenor == Period::new(0, TimeUnit::Months) {
        return Err(QlError::InvalidArgument(
            "a tenor of 0M is not supported for OldCDS".into(),
        ));
    }

    let mut anchor = previous_twentieth(trade_date, rule)?;
    if rule == DateGenerationRule::CDS2015
        && anchor.day_of_month() == 20
        && matches!(
            anchor.month(),
            crate::date::Month::December | crate::date::Month::June
        )
    {
        if tenor.length() == 0 {
            return Ok(None);
        }
        anchor = anchor.checked_sub_period(Period::new(3, TimeUnit::Months))?;
    }

    let maturity = anchor
        .checked_add_period(tenor)?
        .checked_add_period(Period::new(3, TimeUnit::Months))?;
    if maturity <= trade_date {
        return Err(QlError::InvalidOperation(format!(
            "CDS maturity {maturity} <= trade date {trade_date} for tenor {tenor}"
        )));
    }
    Ok(Some(maturity))
}
