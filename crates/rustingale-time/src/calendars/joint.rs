//! Joint calendar combining multiple calendars matching `ql/time/calendars/jointcalendar.hpp`.

use crate::calendar::{Calendar, CalendarImpl};
use crate::date::Date;
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Rule for combining multiple calendars (`QuantLib::JointCalendarRule`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum JointCalendarRule {
    /// A date is a holiday if it is a holiday in **any** component calendar.
    #[default]
    JoinHolidays,
    /// A date is a business day if it is a business day in **any** component calendar.
    JoinBusinessDays,
}

/// Calendar combining two or more calendars (`QuantLib::JointCalendar`).
#[derive(Debug, Clone)]
pub struct JointCalendar {
    calendars: Vec<Calendar>,
    rule: JointCalendarRule,
}

impl JointCalendar {
    /// Creates a `JointCalendar` from a vector of calendars and a combination rule.
    pub fn new(calendars: Vec<Calendar>, rule: JointCalendarRule) -> Self {
        Self { calendars, rule }
    }

    /// Creates a `JointCalendar` from two calendars.
    pub fn pair(c1: impl Into<Calendar>, c2: impl Into<Calendar>, rule: JointCalendarRule) -> Self {
        Self::new(vec![c1.into(), c2.into()], rule)
    }

    /// Creates a `JointCalendar` from three calendars.
    pub fn triple(
        c1: impl Into<Calendar>,
        c2: impl Into<Calendar>,
        c3: impl Into<Calendar>,
        rule: JointCalendarRule,
    ) -> Self {
        Self::new(vec![c1.into(), c2.into(), c3.into()], rule)
    }

    /// Creates a `JointCalendar` from four calendars.
    pub fn quad(
        c1: impl Into<Calendar>,
        c2: impl Into<Calendar>,
        c3: impl Into<Calendar>,
        c4: impl Into<Calendar>,
        rule: JointCalendarRule,
    ) -> Self {
        Self::new(vec![c1.into(), c2.into(), c3.into(), c4.into()], rule)
    }
}

impl CalendarImpl for JointCalendar {
    fn name(&self) -> Cow<'static, str> {
        let prefix = match self.rule {
            JointCalendarRule::JoinHolidays => "JoinHolidays(",
            JointCalendarRule::JoinBusinessDays => "JoinBusinessDays(",
        };
        let names: Vec<String> = self
            .calendars
            .iter()
            .map(|c| c.name().into_owned())
            .collect();
        Cow::Owned(format!("{prefix}{})", names.join(", ")))
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.rule {
            JointCalendarRule::JoinHolidays => {
                self.calendars.iter().all(|c| c.is_business_day(date))
            }
            JointCalendarRule::JoinBusinessDays => {
                self.calendars.iter().any(|c| c.is_business_day(date))
            }
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        match self.rule {
            JointCalendarRule::JoinHolidays => self.calendars.iter().any(|c| c.is_weekend(weekday)),
            JointCalendarRule::JoinBusinessDays => {
                self.calendars.iter().all(|c| c.is_weekend(weekday))
            }
        }
    }
}

impl From<JointCalendar> for Calendar {
    fn from(c: JointCalendar) -> Self {
        Self::from_custom(c)
    }
}
