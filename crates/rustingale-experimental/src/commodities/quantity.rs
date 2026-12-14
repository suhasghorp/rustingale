//! Amount of a commodity (`ql/experimental/commodities/quantity.{hpp,cpp}`).

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Div, Mul, Neg};

use rustingale_core::{QlError, Real, Result, Size, close_enough_n, close_n};

use super::{CommodityType, ConversionFactorType, UnitOfMeasure, UnitOfMeasureConversionManager};

/// How to combine quantities in different units
/// (`QuantLib::Quantity::ConversionType` and `baseUnitOfMeasure`).
///
/// Deviation: C++ keeps this in global variables; here each operation takes
/// it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnitConversion {
    /// Different units are an error.
    #[default]
    None,
    /// Both operands are converted to the given unit.
    Base(UnitOfMeasure),
    /// The second operand is converted to the unit of the first.
    Automated,
}

/// An amount of a commodity in some unit (`QuantLib::Quantity`).
///
/// Arithmetic between quantities takes the [`UnitConversion`] to use and the
/// manager holding the factors. As in C++, the commodities themselves are not
/// compared: the result has the first operand's.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quantity {
    commodity_type: CommodityType,
    unit_of_measure: UnitOfMeasure,
    amount: Real,
}

impl Quantity {
    /// `amount` units of a commodity.
    pub const fn new(
        commodity_type: CommodityType,
        unit_of_measure: UnitOfMeasure,
        amount: Real,
    ) -> Self {
        Self {
            commodity_type,
            unit_of_measure,
            amount,
        }
    }

    /// The commodity.
    pub const fn commodity_type(&self) -> &CommodityType {
        &self.commodity_type
    }

    /// The unit.
    pub const fn unit_of_measure(&self) -> &UnitOfMeasure {
        &self.unit_of_measure
    }

    /// The amount.
    pub const fn amount(&self) -> Real {
        self.amount
    }

    /// The quantity rounded as its unit prescribes.
    #[must_use]
    pub fn rounded(&self) -> Self {
        self.with_amount(self.unit_of_measure.rounding().round(self.amount))
    }

    fn with_amount(&self, amount: Real) -> Self {
        Self {
            amount,
            ..self.clone()
        }
    }

    /// The quantity in `target`, rounded as that unit prescribes.
    ///
    /// # Errors
    /// Returns an error if `manager` has no conversion for the commodity.
    pub fn converted_to(
        &self,
        target: &UnitOfMeasure,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<Self> {
        if self.unit_of_measure == *target {
            return Ok(self.clone());
        }
        let conversion = manager.lookup(
            &self.commodity_type,
            &self.unit_of_measure,
            target,
            ConversionFactorType::Derived,
        )?;
        Ok(conversion.convert(self)?.rounded())
    }

    /// `f` applied to the two quantities in a common unit.
    fn in_common_unit<R>(
        &self,
        other: &Self,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
        f: impl FnOnce(&Self, &Self) -> R,
    ) -> Result<R> {
        if self.unit_of_measure == other.unit_of_measure {
            return Ok(f(self, other));
        }
        match conversion {
            UnitConversion::None => Err(QlError::InvalidArgument(format!(
                "unit of measure mismatch ({} and {}) and no conversion specified",
                self.unit_of_measure, other.unit_of_measure
            ))),
            UnitConversion::Base(base) => Ok(f(
                &self.converted_to(base, manager)?,
                &other.converted_to(base, manager)?,
            )),
            UnitConversion::Automated => Ok(f(
                self,
                &other.converted_to(&self.unit_of_measure, manager)?,
            )),
        }
    }

    /// The sum of the two quantities.
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn add_with(
        &self,
        other: &Self,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<Self> {
        self.in_common_unit(other, conversion, manager, |a, b| {
            a.with_amount(a.amount + b.amount)
        })
    }

    /// The difference of the two quantities.
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn sub_with(
        &self,
        other: &Self,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<Self> {
        self.in_common_unit(other, conversion, manager, |a, b| {
            a.with_amount(a.amount - b.amount)
        })
    }

    /// The ratio of the two quantities.
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn div_with(
        &self,
        other: &Self,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<Real> {
        self.in_common_unit(other, conversion, manager, |a, b| a.amount / b.amount)
    }

    /// The order of the two quantities, `None` if an amount is NaN (C++'s
    /// comparison operators).
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn partial_cmp_with(
        &self,
        other: &Self,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<Option<Ordering>> {
        self.in_common_unit(other, conversion, manager, |a, b| {
            a.amount.partial_cmp(&b.amount)
        })
    }

    /// Whether the two quantities are equal within `n` epsilons relative to
    /// both (`QuantLib::close`, whose default `n` is 42).
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn close_with(
        &self,
        other: &Self,
        n: Size,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<bool> {
        self.in_common_unit(other, conversion, manager, |a, b| {
            close_n(a.amount, b.amount, n)
        })
    }

    /// Whether the two quantities are equal within `n` epsilons relative to
    /// either (`QuantLib::close_enough`, whose default `n` is 42).
    ///
    /// # Errors
    /// Returns an error if the units differ and cannot be converted.
    pub fn close_enough_with(
        &self,
        other: &Self,
        n: Size,
        conversion: &UnitConversion,
        manager: &UnitOfMeasureConversionManager,
    ) -> Result<bool> {
        self.in_common_unit(other, conversion, manager, |a, b| {
            close_enough_n(a.amount, b.amount, n)
        })
    }
}

impl Neg for Quantity {
    type Output = Self;

    fn neg(mut self) -> Self {
        self.amount = -self.amount;
        self
    }
}

impl Mul<Real> for Quantity {
    type Output = Self;

    fn mul(mut self, x: Real) -> Self {
        self.amount *= x;
        self
    }
}

impl Mul<Quantity> for Real {
    type Output = Quantity;

    fn mul(self, quantity: Quantity) -> Quantity {
        quantity * self
    }
}

impl Div<Real> for Quantity {
    type Output = Self;

    fn div(mut self, x: Real) -> Self {
        self.amount /= x;
        self
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} {}",
            self.commodity_type, self.amount, self.unit_of_measure
        )
    }
}
