//! Conversion between two units of measure
//! (`ql/experimental/commodities/unitofmeasureconversion.{hpp,cpp}`).

use rustingale_core::{QlError, Real, Result, ql_require};

use super::{CommodityType, Quantity, UnitOfMeasure};

/// How a conversion is looked up or was obtained
/// (`QuantLib::UnitOfMeasureConversion::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConversionFactorType {
    /// Given directly by the user.
    Direct,
    /// Derived from conversions between other units.
    #[default]
    Derived,
}

/// A conversion factor between two units for one commodity
/// (`QuantLib::UnitOfMeasureConversion`).
///
/// One `source` unit is `conversion_factor` `target` units.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitOfMeasureConversion {
    commodity_type: CommodityType,
    source: UnitOfMeasure,
    target: UnitOfMeasure,
    conversion_factor: Real,
    /// The two links of a derived conversion.
    links: Option<Box<(Self, Self)>>,
}

impl UnitOfMeasureConversion {
    /// The direct conversion making one `source` unit `conversion_factor`
    /// `target` units.
    ///
    /// # Errors
    /// Returns an error unless the factor is positive and finite.
    pub fn new(
        commodity_type: CommodityType,
        source: UnitOfMeasure,
        target: UnitOfMeasure,
        conversion_factor: Real,
    ) -> Result<Self> {
        ql_require!(
            conversion_factor > 0.0 && conversion_factor.is_finite(),
            "conversion factor ({conversion_factor}) must be positive and finite"
        );
        Ok(Self {
            commodity_type,
            source,
            target,
            conversion_factor,
            links: None,
        })
    }

    /// The commodity the factor holds for.
    pub const fn commodity_type(&self) -> &CommodityType {
        &self.commodity_type
    }

    /// The source unit.
    pub const fn source(&self) -> &UnitOfMeasure {
        &self.source
    }

    /// The target unit.
    pub const fn target(&self) -> &UnitOfMeasure {
        &self.target
    }

    /// The number of target units in a source unit.
    pub const fn conversion_factor(&self) -> Real {
        self.conversion_factor
    }

    /// Whether the conversion was given directly or derived.
    pub const fn factor_type(&self) -> ConversionFactorType {
        match self.links {
            None => ConversionFactorType::Direct,
            Some(_) => ConversionFactorType::Derived,
        }
    }

    /// `quantity` in the other unit, whichever of the two it is given in.
    ///
    /// The commodity of `quantity` is kept and, as in C++, not checked
    /// against the conversion's.
    ///
    /// # Errors
    /// Returns an error if `quantity` is in neither unit.
    pub fn convert(&self, quantity: &Quantity) -> Result<Quantity> {
        let unit = quantity.unit_of_measure();
        if let Some((first, second)) = self.links.as_deref() {
            return if *unit == first.source || *unit == first.target {
                second.convert(&first.convert(quantity)?)
            } else if *unit == second.source || *unit == second.target {
                first.convert(&second.convert(quantity)?)
            } else {
                Err(QlError::InvalidArgument(
                    "derived conversion factor not applicable".into(),
                ))
            };
        }
        let (other, amount) = if *unit == self.source {
            (&self.target, quantity.amount() * self.conversion_factor)
        } else if *unit == self.target {
            (&self.source, quantity.amount() / self.conversion_factor)
        } else {
            return Err(QlError::InvalidArgument(
                "direct conversion not applicable".into(),
            ));
        };
        Ok(Quantity::new(
            quantity.commodity_type().clone(),
            other.clone(),
            amount,
        ))
    }

    /// The conversion obtained by applying two conversions that share a
    /// unit.
    ///
    /// Deviation: C++ leaves the commodity of the result unset; here it is
    /// the links'.
    ///
    /// # Errors
    /// Returns an error if the conversions share no unit or are for
    /// different commodities.
    pub fn chain(first: &Self, second: &Self) -> Result<Self> {
        ql_require!(
            first.commodity_type == second.commodity_type,
            "conversion factors for different commodities ({} and {})",
            first.commodity_type,
            second.commodity_type
        );
        let (f1, f2) = (first.conversion_factor, second.conversion_factor);
        let (source, target, conversion_factor) = if first.source == second.source {
            (&first.target, &second.target, f2 / f1)
        } else if first.source == second.target {
            (&first.target, &second.source, 1.0 / (f1 * f2))
        } else if first.target == second.source {
            (&first.source, &second.target, f1 * f2)
        } else if first.target == second.target {
            (&first.source, &second.source, f1 / f2)
        } else {
            return Err(QlError::InvalidArgument(
                "conversion factors not chainable".into(),
            ));
        };
        Ok(Self {
            commodity_type: first.commodity_type.clone(),
            source: source.clone(),
            target: target.clone(),
            conversion_factor,
            links: Some(Box::new((first.clone(), second.clone()))),
        })
    }
}
