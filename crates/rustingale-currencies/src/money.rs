//! Cash amounts and currency conversion settings matching `ql/money.hpp` and `ql/money.cpp`.

use crate::currency::Currency;
use crate::exchangerate::ExchangeRateType;
use crate::exchangeratemanager::ExchangeRateManager;
use rustingale_core::{
    Decimal, QlError, Result, Size, close as close_real, close_enough as close_enough_real,
    close_enough_n as close_enough_n_real, close_n as close_n_real,
};
use std::fmt;
use std::ops::{Add, Div, DivAssign, Mul, MulAssign, Neg, Sub};

/// Conversion behavior when combining or comparing [`Money`] amounts in different currencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ConversionType {
    /// Do not perform conversions; mismatched currencies return an error.
    #[default]
    NoConversion,
    /// Convert both operands to [`MoneySettings::base_currency`] before operating.
    BaseCurrencyConversion,
    /// Convert the second operand into the currency of the first operand.
    AutomatedConversion,
}

/// Configuration controlling cross-currency [`Money`] arithmetic and comparisons.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MoneySettings {
    /// Conversion strategy applied when operands have different currencies.
    pub conversion_type: ConversionType,
    /// Target currency used when `conversion_type` is [`ConversionType::BaseCurrencyConversion`].
    pub base_currency: Currency,
}

impl MoneySettings {
    /// Creates settings with an explicit conversion type and base currency.
    pub fn new(conversion_type: ConversionType, base_currency: impl Into<Currency>) -> Self {
        Self {
            conversion_type,
            base_currency: base_currency.into(),
        }
    }

    /// Creates settings with [`ConversionType::NoConversion`].
    pub fn no_conversion() -> Self {
        Self {
            conversion_type: ConversionType::NoConversion,
            base_currency: Currency::default(),
        }
    }

    /// Creates settings with [`ConversionType::BaseCurrencyConversion`] using `base_currency`.
    pub fn with_base_currency(base_currency: impl Into<Currency>) -> Self {
        Self {
            conversion_type: ConversionType::BaseCurrencyConversion,
            base_currency: base_currency.into(),
        }
    }

    /// Creates settings with [`ConversionType::BaseCurrencyConversion`] using `base_currency`,
    /// validating that `base_currency` is non-empty.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `base_currency` is empty.
    pub fn try_with_base_currency(base_currency: impl Into<Currency>) -> Result<Self> {
        let base_currency = base_currency.into();
        if base_currency.empty() {
            return Err(QlError::MissingData(
                "base currency cannot be empty for BaseCurrencyConversion".into(),
            ));
        }
        Ok(Self {
            conversion_type: ConversionType::BaseCurrencyConversion,
            base_currency,
        })
    }

    /// Creates settings with [`ConversionType::AutomatedConversion`].
    pub fn automated() -> Self {
        Self {
            conversion_type: ConversionType::AutomatedConversion,
            base_currency: Currency::default(),
        }
    }
}

/// Cash amount in a given [`Currency`] (`QuantLib::Money`).
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Money {
    value: Decimal,
    currency: Currency,
}

impl Money {
    /// Creates a cash amount in `currency` with numeric `value`.
    pub fn new(currency: impl Into<Currency>, value: Decimal) -> Self {
        Self {
            value,
            currency: currency.into(),
        }
    }

    /// Creates a cash amount from `(value, currency)` matching QuantLib's `Money(Decimal, Currency)`.
    pub fn from_value(value: Decimal, currency: impl Into<Currency>) -> Self {
        Self {
            value,
            currency: currency.into(),
        }
    }

    /// Returns the currency of this cash amount.
    #[inline]
    pub const fn currency(&self) -> &Currency {
        &self.currency
    }

    /// Returns the numeric amount.
    #[inline]
    pub const fn value(&self) -> Decimal {
        self.value
    }

    /// Returns this cash amount rounded according to its currency's rounding rule.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if the currency is empty.
    pub fn rounded(&self) -> Result<Self> {
        let rounding = self.currency.rounding()?;
        Ok(Self {
            value: rounding.round(self.value),
            currency: self.currency.clone(),
        })
    }

    /// Adds `other` to `self` without currency conversion (requires matching currencies).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn checked_add(&self, other: &Self) -> Result<Self> {
        if self.currency == other.currency {
            Ok(Self::new(self.currency.clone(), self.value + other.value))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Subtracts `other` from `self` without currency conversion (requires matching currencies).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn checked_sub(&self, other: &Self) -> Result<Self> {
        if self.currency == other.currency {
            Ok(Self::new(self.currency.clone(), self.value - other.value))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Divides `self` by `other` without currency conversion (requires matching currencies).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn checked_div(&self, other: &Self) -> Result<Decimal> {
        if self.currency == other.currency {
            Ok(self.value / other.value)
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Adds `other` to `self` using `settings` and `rates`.
    ///
    /// # Errors
    ///
    /// Returns an error if conversion fails or currencies mismatch under [`ConversionType::NoConversion`].
    pub fn add_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<Self> {
        if self.currency == other.currency {
            return Ok(Self::new(self.currency.clone(), self.value + other.value));
        }
        match settings.conversion_type {
            ConversionType::BaseCurrencyConversion => {
                let lhs = convert_to_base(self, settings, rates)?;
                let rhs = convert_to_base(other, settings, rates)?;
                Ok(Self::new(lhs.currency, lhs.value + rhs.value))
            }
            ConversionType::AutomatedConversion => {
                let rhs = convert_to(other, &self.currency, rates)?;
                Ok(Self::new(self.currency.clone(), self.value + rhs.value))
            }
            ConversionType::NoConversion => Err(mismatch_error(&self.currency, &other.currency)),
        }
    }

    /// Subtracts `other` from `self` using `settings` and `rates`.
    pub fn sub_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<Self> {
        self.add_with(&(-other), settings, rates)
    }

    /// Divides `self` by `other` using `settings` and `rates`.
    pub fn div_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<Decimal> {
        apply_with(self, other, settings, rates, |x, y| x / y)
    }

    /// Compares `self == other` using `settings` and `rates`.
    pub fn eq_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, |x, y| x == y)
    }

    /// Compares `self != other` using `settings` and `rates`.
    pub fn ne_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        Ok(!self.eq_with(other, settings, rates)?)
    }

    /// Compares `self < other` using `settings` and `rates`.
    pub fn lt_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, |x, y| x < y)
    }

    /// Compares `self <= other` using `settings` and `rates`.
    pub fn le_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, |x, y| x <= y)
    }

    /// Compares `self > other` using `settings` and `rates`.
    pub fn gt_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        other.lt_with(self, settings, rates)
    }

    /// Compares `self >= other` using `settings` and `rates`.
    pub fn ge_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        other.le_with(self, settings, rates)
    }

    /// Strong closeness check (`rustingale_core::close`) for same-currency amounts.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn close(&self, other: &Self) -> Result<bool> {
        if self.currency == other.currency {
            Ok(close_real(self.value, other.value))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Strong closeness check with custom ULP multiplier `n` for same-currency amounts.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn close_n(&self, other: &Self, n: Size) -> Result<bool> {
        if self.currency == other.currency {
            Ok(close_n_real(self.value, other.value, n))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Weak closeness check (`rustingale_core::close_enough`) for same-currency amounts.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn close_enough(&self, other: &Self) -> Result<bool> {
        if self.currency == other.currency {
            Ok(close_enough_real(self.value, other.value))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Weak closeness check with custom ULP multiplier `n` for same-currency amounts.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidOperation`] if `self` and `other` have different currencies.
    pub fn close_enough_n(&self, other: &Self, n: Size) -> Result<bool> {
        if self.currency == other.currency {
            Ok(close_enough_n_real(self.value, other.value, n))
        } else {
            Err(mismatch_error(&self.currency, &other.currency))
        }
    }

    /// Strong closeness check (`rustingale_core::close`) using `settings` and `rates`.
    pub fn close_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, close_real)
    }

    /// Strong closeness check with custom ULP multiplier `n` using `settings` and `rates`.
    pub fn close_n_with(
        &self,
        other: &Self,
        n: Size,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, |x, y| close_n_real(x, y, n))
    }

    /// Weak closeness check (`rustingale_core::close_enough`) using `settings` and `rates`.
    pub fn close_enough_with(
        &self,
        other: &Self,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, close_enough_real)
    }

    /// Weak closeness check with custom ULP multiplier `n` using `settings` and `rates`.
    pub fn close_enough_n_with(
        &self,
        other: &Self,
        n: Size,
        settings: &MoneySettings,
        rates: &ExchangeRateManager,
    ) -> Result<bool> {
        apply_with(self, other, settings, rates, |x, y| {
            close_enough_n_real(x, y, n)
        })
    }
}

fn mismatch_error(c1: &Currency, c2: &Currency) -> QlError {
    QlError::InvalidOperation(format!(
        "currency mismatch ({c1} vs {c2}) and no conversion specified"
    ))
}

fn convert_to(m: &Money, target: &Currency, rates: &ExchangeRateManager) -> Result<Money> {
    if m.currency == *target {
        return Ok(m.clone());
    }
    let rate = rates.lookup(
        m.currency.clone(),
        target.clone(),
        None,
        ExchangeRateType::Derived,
    )?;
    rate.exchange(m)?.rounded()
}

fn convert_to_base(
    m: &Money,
    settings: &MoneySettings,
    rates: &ExchangeRateManager,
) -> Result<Money> {
    if settings.base_currency.empty() {
        return Err(QlError::InvalidOperation("no base currency set".into()));
    }
    convert_to(m, &settings.base_currency, rates)
}

fn apply_with<R, F>(
    m1: &Money,
    m2: &Money,
    settings: &MoneySettings,
    rates: &ExchangeRateManager,
    f: F,
) -> Result<R>
where
    F: FnOnce(Decimal, Decimal) -> R,
{
    if m1.currency == m2.currency {
        return Ok(f(m1.value, m2.value));
    }
    match settings.conversion_type {
        ConversionType::BaseCurrencyConversion => {
            let tmp1 = convert_to_base(m1, settings, rates)?;
            let tmp2 = convert_to_base(m2, settings, rates)?;
            Ok(f(tmp1.value, tmp2.value))
        }
        ConversionType::AutomatedConversion => {
            let tmp = convert_to(m2, &m1.currency, rates)?;
            Ok(f(m1.value, tmp.value))
        }
        ConversionType::NoConversion => Err(mismatch_error(&m1.currency, &m2.currency)),
    }
}

/// Strong closeness comparison for same-currency [`Money`] amounts (`n = 42` ULPs).
pub fn close(m1: &Money, m2: &Money) -> Result<bool> {
    m1.close(m2)
}

/// Strong closeness comparison for same-currency [`Money`] amounts with custom ULP multiplier `n`.
pub fn close_n(m1: &Money, m2: &Money, n: Size) -> Result<bool> {
    m1.close_n(m2, n)
}

/// Weak closeness comparison for same-currency [`Money`] amounts (`n = 42` ULPs).
pub fn close_enough(m1: &Money, m2: &Money) -> Result<bool> {
    m1.close_enough(m2)
}

/// Weak closeness comparison for same-currency [`Money`] amounts with custom ULP multiplier `n`.
pub fn close_enough_n(m1: &Money, m2: &Money, n: Size) -> Result<bool> {
    m1.close_enough_n(m2, n)
}

impl From<(Currency, Decimal)> for Money {
    fn from((currency, value): (Currency, Decimal)) -> Self {
        Self::new(currency, value)
    }
}

impl From<(Decimal, Currency)> for Money {
    fn from((value, currency): (Decimal, Currency)) -> Self {
        Self::new(currency, value)
    }
}

impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.currency.empty() {
            write!(f, "{} null currency", self.value)
        } else {
            let rounded_val = self
                .currency
                .rounding()
                .map_or(self.value, |r| r.round(self.value));
            write!(f, "{rounded_val} {}", self.currency)
        }
    }
}

impl Neg for Money {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            value: -self.value,
            currency: self.currency,
        }
    }
}

impl Neg for &Money {
    type Output = Money;

    fn neg(self) -> Self::Output {
        Money {
            value: -self.value,
            currency: self.currency.clone(),
        }
    }
}

impl Mul<Decimal> for Money {
    type Output = Self;

    fn mul(self, rhs: Decimal) -> Self::Output {
        Self {
            value: self.value * rhs,
            currency: self.currency,
        }
    }
}

impl Mul<Decimal> for &Money {
    type Output = Money;

    fn mul(self, rhs: Decimal) -> Self::Output {
        Money {
            value: self.value * rhs,
            currency: self.currency.clone(),
        }
    }
}

impl Mul<Money> for Decimal {
    type Output = Money;

    fn mul(self, rhs: Money) -> Self::Output {
        rhs * self
    }
}

impl Mul<&Money> for Decimal {
    type Output = Money;

    fn mul(self, rhs: &Money) -> Self::Output {
        rhs * self
    }
}

impl MulAssign<Decimal> for Money {
    fn mul_assign(&mut self, rhs: Decimal) {
        self.value *= rhs;
    }
}

impl Div<Decimal> for Money {
    type Output = Self;

    fn div(self, rhs: Decimal) -> Self::Output {
        Self {
            value: self.value / rhs,
            currency: self.currency,
        }
    }
}

impl Div<Decimal> for &Money {
    type Output = Money;

    fn div(self, rhs: Decimal) -> Self::Output {
        Money {
            value: self.value / rhs,
            currency: self.currency.clone(),
        }
    }
}

impl DivAssign<Decimal> for Money {
    fn div_assign(&mut self, rhs: Decimal) {
        self.value /= rhs;
    }
}

impl Mul<Decimal> for Currency {
    type Output = Money;

    fn mul(self, rhs: Decimal) -> Self::Output {
        Money::new(self, rhs)
    }
}

impl Mul<Decimal> for &Currency {
    type Output = Money;

    fn mul(self, rhs: Decimal) -> Self::Output {
        Money::new(self.clone(), rhs)
    }
}

impl Mul<Currency> for Decimal {
    type Output = Money;

    fn mul(self, rhs: Currency) -> Self::Output {
        Money::new(rhs, self)
    }
}

impl Mul<&Currency> for Decimal {
    type Output = Money;

    fn mul(self, rhs: &Currency) -> Self::Output {
        Money::new(rhs.clone(), self)
    }
}

impl Add for Money {
    type Output = Result<Self>;

    fn add(self, rhs: Self) -> Self::Output {
        self.checked_add(&rhs)
    }
}

impl Add<&Self> for Money {
    type Output = Result<Self>;

    fn add(self, rhs: &Self) -> Self::Output {
        self.checked_add(rhs)
    }
}

impl Add<Money> for &Money {
    type Output = Result<Money>;

    fn add(self, rhs: Money) -> Self::Output {
        self.checked_add(&rhs)
    }
}

impl Add for &Money {
    type Output = Result<Money>;

    fn add(self, rhs: Self) -> Self::Output {
        self.checked_add(rhs)
    }
}

impl Sub for Money {
    type Output = Result<Self>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.checked_sub(&rhs)
    }
}

impl Sub<&Self> for Money {
    type Output = Result<Self>;

    fn sub(self, rhs: &Self) -> Self::Output {
        self.checked_sub(rhs)
    }
}

impl Sub<Money> for &Money {
    type Output = Result<Money>;

    fn sub(self, rhs: Money) -> Self::Output {
        self.checked_sub(&rhs)
    }
}

impl Sub for &Money {
    type Output = Result<Money>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.checked_sub(rhs)
    }
}

impl Div for Money {
    type Output = Result<Decimal>;

    fn div(self, rhs: Self) -> Self::Output {
        self.checked_div(&rhs)
    }
}

impl Div<&Self> for Money {
    type Output = Result<Decimal>;

    fn div(self, rhs: &Self) -> Self::Output {
        self.checked_div(rhs)
    }
}

impl Div<Money> for &Money {
    type Output = Result<Decimal>;

    fn div(self, rhs: Money) -> Self::Output {
        self.checked_div(&rhs)
    }
}

impl Div for &Money {
    type Output = Result<Decimal>;

    fn div(self, rhs: Self) -> Self::Output {
        self.checked_div(rhs)
    }
}
