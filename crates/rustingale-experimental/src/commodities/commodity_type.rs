//! Commodity type (`ql/experimental/commodities/commoditytype.{hpp,cpp}`).

use std::fmt;
use std::hash::{Hash, Hasher};

/// A commodity, identified by its code (`QuantLib::CommodityType`).
///
/// Two types are equal when their codes are.
///
/// Deviation: C++ keeps every type ever made in a global registry, so that a
/// second type with a known code silently takes the first one's name. Here
/// each value keeps the name it was given.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CommodityType {
    name: String,
    code: String,
}

impl CommodityType {
    /// A commodity type, e.g. `"Heating Oil"` with code `"HO"`.
    pub fn new(name: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            code: code.into(),
        }
    }

    /// The type standing for no commodity in particular, under which the
    /// general conversion factors are filed (`QuantLib::NullCommodityType`).
    pub fn null() -> Self {
        Self::new("<NULL>", "<NULL>")
    }

    /// The name, e.g. `"Heating Oil"`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The code, e.g. `"HO"`.
    pub fn code(&self) -> &str {
        &self.code
    }
}

impl PartialEq for CommodityType {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}

impl Eq for CommodityType {}

impl Hash for CommodityType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.code.hash(state);
    }
}

impl fmt::Display for CommodityType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.code)
    }
}
