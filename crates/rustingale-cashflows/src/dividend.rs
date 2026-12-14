//! Stock dividend cash flows matching `ql/cashflows/dividend.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_time::Date;
use std::any::Any;
use std::sync::Arc;

/// Base trait for stock dividend cash flows (`QuantLib::Dividend`).
pub trait Dividend: CashFlow {
    /// Returns the dividend amount given the `underlying` stock price.
    fn amount_for_underlying(&self, underlying: Real) -> Result<Real>;
}

/// Fixed-amount stock dividend (`QuantLib::FixedDividend`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FixedDividend {
    amount: Real,
    date: Date,
}

impl FixedDividend {
    /// Creates a `FixedDividend` paying `amount` on `date`.
    pub const fn new(amount: Real, date: Date) -> Self {
        Self { amount, date }
    }
}

impl CashFlow for FixedDividend {
    fn date(&self) -> Date {
        self.date
    }

    fn amount(&self, _eval_date: Date) -> Result<Real> {
        Ok(self.amount)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Dividend for FixedDividend {
    fn amount_for_underlying(&self, _underlying: Real) -> Result<Real> {
        Ok(self.amount)
    }
}

/// Fractional stock dividend (`QuantLib::FractionalDividend`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FractionalDividend {
    rate: Real,
    nominal: Option<Real>,
    date: Date,
}

impl FractionalDividend {
    /// Creates a `FractionalDividend` without a fixed nominal.
    pub const fn new(rate: Real, date: Date) -> Self {
        Self {
            rate,
            nominal: None,
            date,
        }
    }

    /// Creates a `FractionalDividend` with a fixed `nominal`.
    pub const fn with_nominal(rate: Real, nominal: Real, date: Date) -> Self {
        Self {
            rate,
            nominal: Some(nominal),
            date,
        }
    }

    /// Returns the dividend yield / fractional rate.
    #[inline]
    pub const fn rate(&self) -> Real {
        self.rate
    }

    /// Returns the nominal, if set.
    #[inline]
    pub const fn nominal(&self) -> Option<Real> {
        self.nominal
    }
}

impl CashFlow for FractionalDividend {
    fn date(&self) -> Date {
        self.date
    }

    fn amount(&self, _eval_date: Date) -> Result<Real> {
        let nom = self
            .nominal
            .ok_or_else(|| QlError::MissingData("no nominal given".into()))?;
        Ok(self.rate * nom)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Dividend for FractionalDividend {
    fn amount_for_underlying(&self, underlying: Real) -> Result<Real> {
        Ok(self.rate * underlying)
    }
}

/// Builds a sequence of [`FixedDividend`] cash flows (`QuantLib::DividendVector`).
pub fn dividend_vector(
    dividend_dates: &[Date],
    dividends: &[Real],
) -> Result<Vec<Arc<dyn Dividend>>> {
    ql_require!(
        dividend_dates.len() == dividends.len(),
        "size mismatch between dividend dates and amounts"
    );
    Ok(dividend_dates
        .iter()
        .zip(dividends.iter())
        .map(|(&d, &amt)| Arc::new(FixedDividend::new(amt, d)) as Arc<dyn Dividend>)
        .collect())
}
