//! Perpetual futures (`ql/instruments/perpetualfutures.{hpp,cpp}`).

use rustingale_core::{Real, Result};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Period, TimeUnit};

use crate::instrument::Instrument;

/// The currency a perpetual future on a FOR/DOM pair margins and settles
/// in (`PerpetualFutures::PayoffType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PerpetualFuturesPayoffType {
    /// In the domestic currency.
    Linear,
    /// In the foreign currency.
    Inverse,
    /// In a third, quanto currency.
    Quanto,
}

impl std::fmt::Display for PerpetualFuturesPayoffType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Linear => "Linear",
            Self::Inverse => "Inverse",
            Self::Quanto => "Quanto",
        })
    }
}

/// How funding is paid (`PerpetualFutures::FundingType`), with `x` the
/// spot, `f` the future, `fr` the funding rate and `i` the interest-rate
/// differential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PerpetualFuturesFundingType {
    /// The flow at `t+1` is `f(t+1) - f(t) - fr(t) (f(t) - x(t)) - i(t) x(t)`.
    FundingWithPreviousSpot,
    /// The flow at `t+1` is
    /// `f(t+1) - f(t) - fr(t) x(t+1) (f(t) - x(t)) / x(t) - i(t) x(t+1)`.
    FundingWithCurrentSpot,
}

impl std::fmt::Display for PerpetualFuturesFundingType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::FundingWithPreviousSpot => "FundingWithPreviousSpot",
            Self::FundingWithCurrentSpot => "FundingWithCurrentSpot",
        })
    }
}

/// A perpetual future on a FOR/DOM pair (`QuantLib::PerpetualFutures`):
/// it never expires, and funding payments keep it near the spot.
///
/// A funding frequency of zero length means continuous funding. See
/// Ackerer, Hugonnier and Jermann, *Perpetual Futures Pricing* (2024).
#[derive(Debug, Clone)]
pub struct PerpetualFutures {
    payoff_type: PerpetualFuturesPayoffType,
    funding_type: PerpetualFuturesFundingType,
    funding_frequency: Period,
    calendar: Calendar,
    day_counter: DayCounter,
}

impl PerpetualFutures {
    /// A perpetual future with C++'s defaults: funding with the current
    /// spot every 8 hours, on a null calendar and Actual/Actual (ISDA).
    pub fn new(payoff_type: PerpetualFuturesPayoffType) -> Self {
        Self {
            payoff_type,
            funding_type: PerpetualFuturesFundingType::FundingWithCurrentSpot,
            funding_frequency: Period::new(8, TimeUnit::Hours),
            calendar: Calendar::new(NullCalendar::new()),
            day_counter: DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        }
    }

    /// With `funding_type`.
    #[must_use]
    pub const fn with_funding_type(mut self, funding_type: PerpetualFuturesFundingType) -> Self {
        self.funding_type = funding_type;
        self
    }

    /// With funding every `funding_frequency` (zero length: continuous).
    #[must_use]
    pub const fn with_funding_frequency(mut self, funding_frequency: Period) -> Self {
        self.funding_frequency = funding_frequency;
        self
    }

    /// With funding dates counted on `calendar`.
    #[must_use]
    pub fn with_calendar(mut self, calendar: Calendar) -> Self {
        self.calendar = calendar;
        self
    }

    /// With times measured by `day_counter`.
    #[must_use]
    pub fn with_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.day_counter = day_counter;
        self
    }

    /// The payoff type.
    pub const fn payoff_type(&self) -> PerpetualFuturesPayoffType {
        self.payoff_type
    }

    /// The funding type.
    pub const fn funding_type(&self) -> PerpetualFuturesFundingType {
        self.funding_type
    }

    /// The funding frequency.
    pub const fn funding_frequency(&self) -> Period {
        self.funding_frequency
    }

    /// The calendar.
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// The day counter.
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }
}

impl Instrument for PerpetualFutures {
    /// Never expired.
    fn is_expired(&self, _evaluation_date: Date) -> Result<bool> {
        Ok(false)
    }
}

/// The value of a [`PerpetualFutures`]: the futures price.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerpetualFuturesResults {
    /// The value.
    pub value: Real,
}
