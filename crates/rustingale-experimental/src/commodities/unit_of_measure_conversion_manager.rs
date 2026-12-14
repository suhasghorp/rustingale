//! Repository of conversion factors
//! (`ql/experimental/commodities/unitofmeasureconversionmanager.{hpp,cpp}`).

use rustingale_core::{QlError, Real, Result};

use super::{CommodityType, ConversionFactorType, UnitOfMeasure, UnitOfMeasureConversion};

/// Repository of the conversion factors between units of measure
/// (`QuantLib::UnitOfMeasureConversionManager`).
///
/// A factor holds for one commodity; lookups do not fall back on the
/// factors filed under [`CommodityType::null`], as in C++.
///
/// Deviations:
/// - C++'s manager is a global singleton; here it is a value, passed to
///   whatever converts.
/// - Two of C++'s known factors are stored the wrong way round: a gallon is
///   42000 thousands of barrels, and a litre is 3.78541 gallons. Here a
///   thousand barrels are 42000 gallons, and a gallon is 3.78541 litres.
/// - A unit converts to itself with factor 1, where C++ finds no conversion.
/// - C++'s search through intermediate units forgets the units already
///   visited, and recurses forever if there is a cycle and no conversion.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitOfMeasureConversionManager {
    conversions: Vec<UnitOfMeasureConversion>,
}

impl Default for UnitOfMeasureConversionManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether `c` is for `commodity_type` and between the two units.
fn links(
    c: &UnitOfMeasureConversion,
    commodity_type: &CommodityType,
    a: &UnitOfMeasure,
    b: &UnitOfMeasure,
) -> bool {
    c.commodity_type() == commodity_type
        && ((c.source() == a && c.target() == b) || (c.source() == b && c.target() == a))
}

impl UnitOfMeasureConversionManager {
    /// A manager holding the petroleum conversion factors.
    pub fn new() -> Self {
        let mut manager = Self::empty();
        manager.add_known_conversion_factors();
        manager
    }

    /// A manager holding no conversion.
    pub const fn empty() -> Self {
        Self {
            conversions: Vec::new(),
        }
    }

    /// Adds a conversion, replacing any between the same units for the same
    /// commodity.
    pub fn add(&mut self, conversion: UnitOfMeasureConversion) {
        self.conversions.retain(|c| {
            !links(
                c,
                conversion.commodity_type(),
                conversion.source(),
                conversion.target(),
            )
        });
        self.conversions.push(conversion);
    }

    /// Goes back to the petroleum conversion factors.
    pub fn clear(&mut self) {
        self.conversions.clear();
        self.add_known_conversion_factors();
    }

    /// The conversion between `source` and `target` for `commodity_type`.
    ///
    /// A direct conversion may come back with the two units exchanged;
    /// [`UnitOfMeasureConversion::convert`] works in both directions. A
    /// [`ConversionFactorType::Derived`] lookup goes through the
    /// triangulation unit of either unit, or failing that through any chain
    /// of known conversions.
    ///
    /// # Errors
    /// Returns an error if there is no such conversion.
    pub fn lookup(
        &self,
        commodity_type: &CommodityType,
        source: &UnitOfMeasure,
        target: &UnitOfMeasure,
        factor_type: ConversionFactorType,
    ) -> Result<UnitOfMeasureConversion> {
        if source == target {
            return UnitOfMeasureConversion::new(
                commodity_type.clone(),
                source.clone(),
                target.clone(),
                1.0,
            );
        }
        if factor_type == ConversionFactorType::Direct {
            return self.direct_lookup(commodity_type, source, target);
        }
        if let Some(link) = source.triangulation_unit() {
            let head = self.direct_lookup(commodity_type, source, link)?;
            if link == target {
                return Ok(head);
            }
            let tail = self.lookup(commodity_type, link, target, factor_type)?;
            UnitOfMeasureConversion::chain(&head, &tail)
        } else if let Some(link) = target.triangulation_unit() {
            let tail = self.direct_lookup(commodity_type, link, target)?;
            if link == source {
                return Ok(tail);
            }
            let head = self.lookup(commodity_type, source, link, factor_type)?;
            UnitOfMeasureConversion::chain(&head, &tail)
        } else {
            self.smart_lookup(commodity_type, source, target, &mut Vec::new())
                .ok_or_else(|| {
                    QlError::MissingData(format!(
                        "no conversion available for {commodity_type} from {source} to {target}"
                    ))
                })
        }
    }

    fn fetch(
        &self,
        commodity_type: &CommodityType,
        source: &UnitOfMeasure,
        target: &UnitOfMeasure,
    ) -> Option<&UnitOfMeasureConversion> {
        self.conversions
            .iter()
            .find(|c| links(c, commodity_type, source, target))
    }

    fn direct_lookup(
        &self,
        commodity_type: &CommodityType,
        source: &UnitOfMeasure,
        target: &UnitOfMeasure,
    ) -> Result<UnitOfMeasureConversion> {
        self.fetch(commodity_type, source, target)
            .cloned()
            .ok_or_else(|| {
                QlError::MissingData(format!(
                    "no direct conversion available for {commodity_type} from {source} to {target}"
                ))
            })
    }

    /// Depth-first search through the known conversions, never coming back
    /// to a unit in `visited`.
    fn smart_lookup<'a>(
        &'a self,
        commodity_type: &CommodityType,
        source: &'a UnitOfMeasure,
        target: &UnitOfMeasure,
        visited: &mut Vec<&'a UnitOfMeasure>,
    ) -> Option<UnitOfMeasureConversion> {
        if let Some(direct) = self.fetch(commodity_type, source, target) {
            return Some(direct.clone());
        }
        visited.push(source);
        for c in &self.conversions {
            if c.commodity_type() != commodity_type {
                continue;
            }
            let other = if c.source() == source {
                c.target()
            } else if c.target() == source {
                c.source()
            } else {
                continue;
            };
            if visited.contains(&other) {
                continue;
            }
            if let Some(tail) = self.smart_lookup(commodity_type, other, target, visited)
                && let Ok(chained) = UnitOfMeasureConversion::chain(c, &tail)
            {
                return Some(chained);
            }
        }
        None
    }

    fn add_known_conversion_factors(&mut self) {
        let known: [(UnitOfMeasure, UnitOfMeasure, Real); 7] = [
            (
                UnitOfMeasure::thousand_barrels(),
                UnitOfMeasure::barrel(),
                1000.0,
            ),
            (UnitOfMeasure::barrel(), UnitOfMeasure::gallon(), 42.0),
            (
                UnitOfMeasure::thousand_barrels(),
                UnitOfMeasure::gallon(),
                42_000.0,
            ),
            (UnitOfMeasure::gallon(), UnitOfMeasure::litre(), 3.78541),
            (UnitOfMeasure::barrel(), UnitOfMeasure::litre(), 158.987),
            (UnitOfMeasure::kilolitre(), UnitOfMeasure::barrel(), 6.28981),
            (
                UnitOfMeasure::tokyo_kilolitre(),
                UnitOfMeasure::barrel(),
                6.28981,
            ),
        ];
        for (source, target, factor) in known {
            let conversion =
                UnitOfMeasureConversion::new(CommodityType::null(), source, target, factor)
                    .expect("the known factors are positive");
            self.add(conversion);
        }
    }
}
