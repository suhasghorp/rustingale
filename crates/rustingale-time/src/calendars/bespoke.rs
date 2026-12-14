//! Bespoke user-defined calendar matching `ql/time/calendars/bespokecalendar.hpp`.

use crate::calendar::{Calendar, CalendarImpl};
use crate::date::Date;
use crate::weekday::Weekday;
use std::borrow::Cow;

/// User-defined calendar with customizable weekend days (`QuantLib::BespokeCalendar`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BespokeCalendar {
    name: String,
    weekend_mask: u32,
}

impl BespokeCalendar {
    /// Creates an empty `BespokeCalendar` with the given name and no weekend days.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            weekend_mask: 0,
        }
    }

    /// Marks `weekday` as part of the weekend.
    pub fn add_weekend(&mut self, weekday: Weekday) {
        self.weekend_mask |= 1_u32 << (weekday.number() as u32);
    }
}

impl CalendarImpl for BespokeCalendar {
    fn name(&self) -> Cow<'static, str> {
        Cow::Owned(self.name.clone())
    }

    fn is_business_day(&self, date: Date) -> bool {
        !self.is_weekend(date.weekday())
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        (self.weekend_mask & (1_u32 << (weekday.number() as u32))) != 0
    }
}

impl From<BespokeCalendar> for Calendar {
    fn from(c: BespokeCalendar) -> Self {
        Self::from_custom(c)
    }
}
