//! Base `Event` trait matching `ql/event.hpp` and `ql/event.cpp`.

use crate::date::Date;

/// Base trait for financial events associated with a [`Date`] (`QuantLib::Event`).
pub trait Event: Send + Sync {
    /// Returns the date at which the event occurs.
    fn date(&self) -> Date;

    /// Returns `true` if this event has already occurred relative to `ref_date`.
    ///
    /// If `include_ref_date` is `true`, an event occurring on `ref_date` is considered
    /// **not** to have occurred yet (`self.date() < ref_date`); otherwise
    /// `self.date() <= ref_date`.
    fn has_occurred(&self, ref_date: Date, include_ref_date: bool) -> bool {
        if include_ref_date {
            self.date() < ref_date
        } else {
            self.date() <= ref_date
        }
    }
}

/// Simple date-only [`Event`] implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleEvent {
    date: Date,
}

impl SimpleEvent {
    /// Creates a `SimpleEvent` at `date`.
    pub const fn new(date: Date) -> Self {
        Self { date }
    }
}

impl Event for SimpleEvent {
    fn date(&self) -> Date {
        self.date
    }
}
