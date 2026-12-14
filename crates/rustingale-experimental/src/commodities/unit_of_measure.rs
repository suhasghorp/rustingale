//! Units of measure (`ql/experimental/commodities/unitofmeasure.{hpp,cpp}`)
//! and the petroleum units (`petroleumunitsofmeasure.hpp`).

use std::fmt;
use std::hash::{Hash, Hasher};

use rustingale_core::Rounding;

/// What a [`UnitOfMeasure`] measures (`QuantLib::UnitOfMeasure::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnitType {
    /// Mass, e.g. metric tonnes.
    Mass,
    /// Volume, e.g. barrels.
    Volume,
    /// Energy.
    Energy,
    /// A count, e.g. lots.
    Quantity,
}

/// A unit of measure, identified by its code (`QuantLib::UnitOfMeasure`).
///
/// Two units are equal when their codes are. As for currencies, a unit may
/// name a triangulation unit, through which its derived conversions go.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitOfMeasure {
    name: String,
    code: String,
    unit_type: UnitType,
    triangulation_unit: Option<Box<Self>>,
    rounding: Rounding,
}

impl UnitOfMeasure {
    /// A unit without triangulation unit or rounding.
    pub fn new(name: impl Into<String>, code: impl Into<String>, unit_type: UnitType) -> Self {
        Self {
            name: name.into(),
            code: code.into(),
            unit_type,
            triangulation_unit: None,
            rounding: Rounding::none(),
        }
    }

    /// The unit through which derived conversions of this one go.
    #[must_use]
    pub fn with_triangulation_unit(mut self, unit: Self) -> Self {
        self.triangulation_unit = Some(Box::new(unit));
        self
    }

    /// The rounding applied to quantities converted to this unit.
    #[must_use]
    pub const fn with_rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }

    /// Barrels, `BBL` (`QuantLib::BarrelUnitOfMeasure`).
    pub fn barrel() -> Self {
        Self::new("Barrels", "BBL", UnitType::Volume)
    }

    /// Metric tonnes, `MT` (`QuantLib::MTUnitOfMeasure`).
    pub fn metric_tonne() -> Self {
        Self::new("Metric Tonnes", "MT", UnitType::Mass)
    }

    /// Thousands of barrels, `MB` (`QuantLib::MBUnitOfMeasure`).
    pub fn thousand_barrels() -> Self {
        Self::through_barrel("1000 Barrels", "MB")
    }

    /// US gallons, `GAL` (`QuantLib::GallonUnitOfMeasure`).
    pub fn gallon() -> Self {
        Self::through_barrel("US Gallons", "GAL")
    }

    /// Litres, `l` (`QuantLib::LitreUnitOfMeasure`).
    pub fn litre() -> Self {
        Self::through_barrel("Litres", "l")
    }

    /// Kilolitres, `kl` (`QuantLib::KilolitreUnitOfMeasure`).
    pub fn kilolitre() -> Self {
        Self::through_barrel("Kilolitres", "kl")
    }

    /// Tokyo kilolitres, `KL_tk` (`QuantLib::TokyoKilolitreUnitOfMeasure`).
    pub fn tokyo_kilolitre() -> Self {
        Self::through_barrel("Tokyo Kilolitres", "KL_tk")
    }

    fn through_barrel(name: &str, code: &str) -> Self {
        Self::new(name, code, UnitType::Volume).with_triangulation_unit(Self::barrel())
    }

    /// The name, e.g. `"Barrels"`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The code, e.g. `"BBL"`.
    pub fn code(&self) -> &str {
        &self.code
    }

    /// What the unit measures.
    pub const fn unit_type(&self) -> UnitType {
        self.unit_type
    }

    /// The unit through which derived conversions go, if any.
    pub fn triangulation_unit(&self) -> Option<&Self> {
        self.triangulation_unit.as_deref()
    }

    /// The rounding applied to converted quantities.
    pub const fn rounding(&self) -> &Rounding {
        &self.rounding
    }
}

impl PartialEq for UnitOfMeasure {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}

impl Eq for UnitOfMeasure {}

impl Hash for UnitOfMeasure {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.code.hash(state);
    }
}

impl fmt::Display for UnitOfMeasure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.code)
    }
}
