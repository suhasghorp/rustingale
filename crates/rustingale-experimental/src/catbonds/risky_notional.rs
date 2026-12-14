//! How events reduce the notional of a cat bond
//! (`ql/experimental/catbonds/riskynotional.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_time::Date;

use super::CatEvent;

/// When the notional is reduced after an event
/// (`QuantLib::EventPaymentOffset`).
pub trait EventPaymentOffset: Send + Sync {
    /// The date from which an event on `event_date` reduces the notional.
    ///
    /// # Errors
    /// Returns an error if the date cannot be computed.
    fn payment_date(&self, event_date: Date) -> Result<Date>;
}

/// Reduces the notional on the day of the event (`QuantLib::NoOffset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NoOffset;

impl EventPaymentOffset for NoOffset {
    fn payment_date(&self, event_date: Date) -> Result<Date> {
        Ok(event_date)
    }
}

/// The fraction of the original notional left over time, in one scenario
/// (`QuantLib::NotionalPath`).
///
/// The notional never grows back: a reduction to more than what is already
/// left has no effect.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NotionalPath {
    reductions: Vec<(Date, Real)>,
}

impl NotionalPath {
    /// The path along which the notional stays whole.
    pub const fn new() -> Self {
        Self {
            reductions: Vec::new(),
        }
    }

    /// Leaves the fraction `rate` of the notional from `date` on.
    pub fn add_reduction(&mut self, date: Date, rate: Real) {
        self.reductions.push((date, rate));
    }

    /// The fraction left on `date`, after any reduction on that day.
    pub fn notional_rate(&self, date: Date) -> Real {
        self.reductions
            .iter()
            .filter(|(d, _)| *d <= date)
            .fold(1.0, |left, &(_, rate)| left.min(rate))
    }

    /// The fraction lost by the end.
    pub fn loss(&self) -> Real {
        1.0 - self
            .reductions
            .iter()
            .fold(1.0, |left: Real, &(_, rate)| left.min(rate))
    }
}

/// How events reduce the notional (`QuantLib::NotionalRisk`).
pub trait NotionalRisk: Send + Sync {
    /// The notional left after `events`, given in date order.
    ///
    /// # Errors
    /// Returns an error if a payment date cannot be computed.
    fn notional_path(&self, events: &[CatEvent]) -> Result<NotionalPath>;
}

/// Loses the whole notional at the first event causing at least some loss
/// (`QuantLib::DigitalNotionalRisk`).
#[derive(Clone)]
pub struct DigitalNotionalRisk {
    payment_offset: Arc<dyn EventPaymentOffset>,
    threshold: Real,
}

impl std::fmt::Debug for DigitalNotionalRisk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DigitalNotionalRisk")
            .field("threshold", &self.threshold)
            .finish_non_exhaustive()
    }
}

impl DigitalNotionalRisk {
    /// The risk of an event losing `threshold` or more.
    pub fn new(payment_offset: Arc<dyn EventPaymentOffset>, threshold: Real) -> Self {
        Self {
            payment_offset,
            threshold,
        }
    }
}

impl NotionalRisk for DigitalNotionalRisk {
    fn notional_path(&self, events: &[CatEvent]) -> Result<NotionalPath> {
        let mut path = NotionalPath::new();
        for event in events.iter().filter(|e| e.loss >= self.threshold) {
            path.add_reduction(self.payment_offset.payment_date(event.date)?, 0.0);
        }
        Ok(path)
    }
}

/// Loses the notional in proportion to the accumulated losses between an
/// attachment and an exhaustion level
/// (`QuantLib::ProportionalNotionalRisk`).
#[derive(Clone)]
pub struct ProportionalNotionalRisk {
    payment_offset: Arc<dyn EventPaymentOffset>,
    attachment: Real,
    exhaustion: Real,
}

impl std::fmt::Debug for ProportionalNotionalRisk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProportionalNotionalRisk")
            .field("attachment", &self.attachment)
            .field("exhaustion", &self.exhaustion)
            .finish_non_exhaustive()
    }
}

impl ProportionalNotionalRisk {
    /// The risk of losses above `attachment`, which take the whole notional
    /// once they reach `exhaustion`.
    ///
    /// # Errors
    /// Returns an error unless the exhaustion level is above the attachment.
    pub fn new(
        payment_offset: Arc<dyn EventPaymentOffset>,
        attachment: Real,
        exhaustion: Real,
    ) -> Result<Self> {
        ql_require!(
            attachment < exhaustion,
            "exhaustion level ({exhaustion}) needs to be greater than attachment ({attachment})"
        );
        Ok(Self {
            payment_offset,
            attachment,
            exhaustion,
        })
    }
}

impl NotionalRisk for ProportionalNotionalRisk {
    fn notional_path(&self, events: &[CatEvent]) -> Result<NotionalPath> {
        let mut path = NotionalPath::new();
        let mut losses = 0.0;
        for event in events {
            losses += event.loss;
            if losses > self.attachment {
                let left = (self.exhaustion - losses) / (self.exhaustion - self.attachment);
                path.add_reduction(self.payment_offset.payment_date(event.date)?, left.max(0.0));
                if left <= 0.0 {
                    break;
                }
            }
        }
        Ok(path)
    }
}
