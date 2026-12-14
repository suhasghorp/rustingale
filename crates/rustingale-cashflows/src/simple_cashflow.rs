//! Predetermined cash flows (`SimpleCashFlow`, `Redemption`, `AmortizingPayment`)
//! matching `ql/cashflows/simplecashflow.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use rustingale_core::{Real, Result, ql_require};
use rustingale_time::Date;
use std::any::Any;

/// Cash flow paying a predetermined `amount` on a given `date` (`QuantLib::SimpleCashFlow`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleCashFlow {
    amount: Real,
    date: Date,
}

impl SimpleCashFlow {
    /// Creates a `SimpleCashFlow` paying `amount` on `date`.
    ///
    /// # Errors
    /// Returns an error if `amount` is not finite.
    pub fn new(amount: Real, date: Date) -> Result<Self> {
        ql_require!(amount.is_finite(), "non-finite amount in SimpleCashFlow");
        Ok(Self { amount, date })
    }

    /// Returns the predetermined cash flow amount.
    #[inline]
    pub const fn fixed_amount(&self) -> Real {
        self.amount
    }
}

impl CashFlow for SimpleCashFlow {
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

/// Bond redemption cash flow (`QuantLib::Redemption`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Redemption(SimpleCashFlow);

impl Redemption {
    /// Creates a `Redemption` paying `amount` on `date`.
    pub fn new(amount: Real, date: Date) -> Result<Self> {
        Ok(Self(SimpleCashFlow::new(amount, date)?))
    }

    /// Returns the redemption amount.
    #[inline]
    pub const fn fixed_amount(&self) -> Real {
        self.0.fixed_amount()
    }
}

impl CashFlow for Redemption {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Amortizing principal payment cash flow (`QuantLib::AmortizingPayment`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmortizingPayment(SimpleCashFlow);

impl AmortizingPayment {
    /// Creates an `AmortizingPayment` paying `amount` on `date`.
    pub fn new(amount: Real, date: Date) -> Result<Self> {
        Ok(Self(SimpleCashFlow::new(amount, date)?))
    }

    /// Returns the amortizing payment amount.
    #[inline]
    pub const fn fixed_amount(&self) -> Real {
        self.0.fixed_amount()
    }
}

impl CashFlow for AmortizingPayment {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
