//! Price types, mid-price helpers, and interval (OHLC) prices matching `ql/prices.hpp`
//! and `ql/prices.cpp`.

use crate::errors::{QlError, Result};
use crate::types::Real;
use std::fmt;

/// Market price quotation type (`QuantLib::PriceType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PriceType {
    /// Bid price.
    Bid,
    /// Ask price.
    Ask,
    /// Last traded price.
    Last,
    /// Closing price.
    Close,
    /// Arithmetic average of bid and ask prices.
    Mid,
    /// Mid if both bid and ask are available, else bid, ask, last, or close.
    MidEquivalent,
    /// Arithmetic average of bid and ask only when both are valid.
    MidSafe,
}

impl fmt::Display for PriceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Bid => "Bid",
            Self::Ask => "Ask",
            Self::Last => "Last",
            Self::Close => "Close",
            Self::Mid => "Mid",
            Self::MidEquivalent => "MidEquivalent",
            Self::MidSafe => "MidSafe",
        };
        f.write_str(name)
    }
}

#[inline]
fn valid_positive(price: Option<Real>) -> Option<Real> {
    price.filter(|&p| p.is_finite() && p > 0.0)
}

/// Returns the mid-equivalent price:
/// 1. `(bid + ask) / 2.0` if both `bid` and `ask` are positive;
/// 2. `bid` if `bid` is positive;
/// 3. `ask` if `ask` is positive;
/// 4. `last` if `last` is positive;
/// 5. `close` if `close` is positive;
/// 6. Error otherwise.
///
/// # Errors
///
/// Returns [`QlError::InvalidPrice`] if none of `bid`, `ask`, `last`, or `close`
/// is finite and strictly positive.
pub fn mid_equivalent(
    bid: Option<Real>,
    ask: Option<Real>,
    last: Option<Real>,
    close: Option<Real>,
) -> Result<Real> {
    match (valid_positive(bid), valid_positive(ask)) {
        (Some(b), Some(a)) => Ok(f64::midpoint(b, a)),
        (Some(b), None) => Ok(b),
        (None, Some(a)) => Ok(a),
        (None, None) => {
            if let Some(l) = valid_positive(last) {
                Ok(l)
            } else if let Some(c) = valid_positive(close) {
                Ok(c)
            } else {
                Err(QlError::InvalidPrice(format!(
                    "all input prices are invalid (bid={bid:?}, ask={ask:?}, last={last:?}, close={close:?})"
                )))
            }
        }
    }
}

/// Returns the mid price `(bid + ask) / 2.0` only if both `bid` and `ask` are positive.
///
/// # Errors
///
/// Returns [`QlError::InvalidPrice`] if either `bid` or `ask` is missing, non-finite, or `<= 0.0`.
pub fn mid_safe(bid: Option<Real>, ask: Option<Real>) -> Result<Real> {
    let b = valid_positive(bid)
        .ok_or_else(|| QlError::InvalidPrice(format!("invalid bid price: {bid:?}")))?;
    let a = valid_positive(ask)
        .ok_or_else(|| QlError::InvalidPrice(format!("invalid ask price: {ask:?}")))?;
    Ok(f64::midpoint(b, a))
}

/// Component selector for [`IntervalPrice`] (`IntervalPrice::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IntervalPriceType {
    /// Opening price.
    Open,
    /// Closing price.
    Close,
    /// High price.
    High,
    /// Low price.
    Low,
}

impl fmt::Display for IntervalPriceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Open => "Open",
            Self::Close => "Close",
            Self::High => "High",
            Self::Low => "Low",
        };
        f.write_str(name)
    }
}

/// Interval (OHLC) price bar (`QuantLib::IntervalPrice`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntervalPrice {
    open: Option<Real>,
    close: Option<Real>,
    high: Option<Real>,
    low: Option<Real>,
}

impl IntervalPrice {
    /// Creates an `IntervalPrice` with all four OHLC fields populated.
    pub const fn new(open: Real, close: Real, high: Real, low: Real) -> Self {
        Self {
            open: Some(open),
            close: Some(close),
            high: Some(high),
            low: Some(low),
        }
    }

    /// Creates an `IntervalPrice` from optional OHLC fields.
    pub const fn from_options(
        open: Option<Real>,
        close: Option<Real>,
        high: Option<Real>,
        low: Option<Real>,
    ) -> Self {
        Self {
            open,
            close,
            high,
            low,
        }
    }

    /// Returns the opening price.
    pub const fn open(&self) -> Option<Real> {
        self.open
    }

    /// Returns the closing price.
    pub const fn close(&self) -> Option<Real> {
        self.close
    }

    /// Returns the high price.
    pub const fn high(&self) -> Option<Real> {
        self.high
    }

    /// Returns the low price.
    pub const fn low(&self) -> Option<Real> {
        self.low
    }

    /// Returns the requested OHLC component.
    pub const fn value(&self, price_type: IntervalPriceType) -> Option<Real> {
        match price_type {
            IntervalPriceType::Open => self.open,
            IntervalPriceType::Close => self.close,
            IntervalPriceType::High => self.high,
            IntervalPriceType::Low => self.low,
        }
    }

    /// Sets a single OHLC component.
    pub const fn set_value(&mut self, value: Real, price_type: IntervalPriceType) {
        match price_type {
            IntervalPriceType::Open => self.open = Some(value),
            IntervalPriceType::Close => self.close = Some(value),
            IntervalPriceType::High => self.high = Some(value),
            IntervalPriceType::Low => self.low = Some(value),
        }
    }

    /// Sets all four OHLC components at once.
    pub const fn set_values(&mut self, open: Real, close: Real, high: Real, low: Real) {
        self.open = Some(open);
        self.close = Some(close);
        self.high = Some(high);
        self.low = Some(low);
    }
}
