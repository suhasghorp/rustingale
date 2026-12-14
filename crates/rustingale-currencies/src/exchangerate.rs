//! Exchange rate between two currencies matching `ql/exchangerate.hpp` and `ql/exchangerate.cpp`.

use crate::currency::Currency;
use crate::money::Money;
use rustingale_core::{Decimal, QlError, Result, ql_require};
use std::fmt;

/// How an [`ExchangeRate`] is specified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ExchangeRateType {
    /// Given directly by the user.
    #[default]
    Direct,
    /// Derived from exchange rates between other currencies.
    Derived,
}

#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum RateKind {
    #[default]
    Empty,
    Direct(Decimal),
    Derived {
        rate: Decimal,
        chain: Box<(ExchangeRate, ExchangeRate)>,
    },
}

/// Exchange rate between two currencies (`QuantLib::ExchangeRate`).
///
/// The rate `r` is given with the convention that one unit of `source`
/// is worth `r` units of `target`.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExchangeRate {
    source: Currency,
    target: Currency,
    kind: RateKind,
}

impl ExchangeRate {
    /// Creates a direct exchange rate where 1 unit of `source` equals `rate` units of `target`.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if either currency is empty, or
    /// [`QlError::InvalidArgument`] if `rate` is non-finite or not strictly positive.
    pub fn new(
        source: impl Into<Currency>,
        target: impl Into<Currency>,
        rate: Decimal,
    ) -> Result<Self> {
        let source = source.into();
        let target = target.into();
        if source.empty() || target.empty() {
            return Err(QlError::MissingData(
                "exchange rate currencies must not be empty".into(),
            ));
        }
        ql_require!(
            rate.is_finite() && rate > 0.0,
            "exchange rate ({source} -> {target}) must be finite and strictly positive, got {rate}"
        );
        Ok(Self {
            source,
            target,
            kind: RateKind::Direct(rate),
        })
    }

    /// Returns the source currency.
    #[inline]
    pub const fn source(&self) -> &Currency {
        &self.source
    }

    /// Returns the target currency.
    #[inline]
    pub const fn target(&self) -> &Currency {
        &self.target
    }

    /// Returns the exchange-rate type (`Direct` or `Derived`).
    #[inline]
    pub const fn rate_type(&self) -> ExchangeRateType {
        match &self.kind {
            RateKind::Empty | RateKind::Direct(_) => ExchangeRateType::Direct,
            RateKind::Derived { .. } => ExchangeRateType::Derived,
        }
    }

    /// Returns the numeric exchange rate, or an error if the exchange rate is empty.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn rate(&self) -> Result<Decimal> {
        match &self.kind {
            RateKind::Empty => Err(QlError::MissingData("no exchange rate available".into())),
            RateKind::Direct(r) | RateKind::Derived { rate: r, .. } => Ok(*r),
        }
    }

    /// Applies this exchange rate to a cash `amount`.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty or
    /// [`QlError::InvalidArgument`] if `amount` is in neither `source` nor `target`.
    pub fn exchange(&self, amount: &Money) -> Result<Money> {
        match &self.kind {
            RateKind::Empty => Err(QlError::MissingData("no exchange rate available".into())),
            RateKind::Direct(rate) => {
                if *amount.currency() == self.source {
                    Ok(Money::new(self.target.clone(), amount.value() * *rate))
                } else if *amount.currency() == self.target {
                    Ok(Money::new(self.source.clone(), amount.value() / *rate))
                } else {
                    Err(QlError::InvalidArgument(format!(
                        "exchange rate ({} -> {}) not applicable to {}",
                        self.source,
                        self.target,
                        amount.currency()
                    )))
                }
            }
            RateKind::Derived { chain, .. } => {
                let (r1, r2) = chain.as_ref();
                if *amount.currency() == r1.source || *amount.currency() == r1.target {
                    let intermediate = r1.exchange(amount)?;
                    r2.exchange(&intermediate)
                } else if *amount.currency() == r2.source || *amount.currency() == r2.target {
                    let intermediate = r2.exchange(amount)?;
                    r1.exchange(&intermediate)
                } else {
                    Err(QlError::InvalidArgument(format!(
                        "exchange rate ({} -> {}) not applicable to {}",
                        self.source,
                        self.target,
                        amount.currency()
                    )))
                }
            }
        }
    }

    /// Chains two exchange rates sharing a common currency into a [`ExchangeRateType::Derived`] rate.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if either rate is empty, or
    /// [`QlError::InvalidArgument`] if the two rates share no common currency or produce
    /// a non-positive/non-finite derived rate.
    pub fn chain(r1: &Self, r2: &Self) -> Result<Self> {
        let rate1 = r1.rate()?;
        let rate2 = r2.rate()?;

        let (source, target, rate) = if r1.source == r2.source {
            (r1.target.clone(), r2.target.clone(), rate2 / rate1)
        } else if r1.source == r2.target {
            (r1.target.clone(), r2.source.clone(), 1.0 / (rate1 * rate2))
        } else if r1.target == r2.source {
            (r1.source.clone(), r2.target.clone(), rate1 * rate2)
        } else if r1.target == r2.target {
            (r1.source.clone(), r2.source.clone(), rate1 / rate2)
        } else {
            return Err(QlError::InvalidArgument(format!(
                "exchange rates ({} -> {} and {} -> {}) not chainable",
                r1.source, r1.target, r2.source, r2.target
            )));
        };

        ql_require!(
            rate.is_finite() && rate > 0.0,
            "chained exchange rate ({source} -> {target}) is not finite and positive: {rate}"
        );

        Ok(Self {
            source,
            target,
            kind: RateKind::Derived {
                rate,
                chain: Box::new((r1.clone(), r2.clone())),
            },
        })
    }
}

impl fmt::Display for ExchangeRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            RateKind::Empty => f.write_str("null exchange rate"),
            RateKind::Direct(rate) | RateKind::Derived { rate, .. } => {
                write!(f, "1 {} = {} {}", self.source, rate, self.target)
            }
        }
    }
}
