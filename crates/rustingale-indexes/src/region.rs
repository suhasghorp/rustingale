//! Geographical / economic region specifications matching
//! `ql/indexes/region.{hpp,cpp}`.

use std::borrow::Cow;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Geographical or economic region used for inflation index applicability
/// (`QuantLib::Region`).
///
/// Two regions compare equal when their `name()` strings match.
#[derive(Debug, Clone, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Region {
    name: Cow<'static, str>,
    code: Cow<'static, str>,
}

impl Region {
    /// Creates a region from static or owned `name` and `code`.
    pub fn new(name: impl Into<Cow<'static, str>>, code: impl Into<Cow<'static, str>>) -> Self {
        Self {
            name: name.into(),
            code: code.into(),
        }
    }

    /// Creates a region from static string slices.
    pub const fn from_static(name: &'static str, code: &'static str) -> Self {
        Self {
            name: Cow::Borrowed(name),
            code: Cow::Borrowed(code),
        }
    }

    /// Returns the human-readable region name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the short region code (e.g., `"EU"`, `"US"`).
    #[inline]
    pub fn code(&self) -> &str {
        &self.code
    }
}

impl PartialEq for Region {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Hash for Region {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl fmt::Display for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// Custom geographical/economic region (`QuantLib::CustomRegion`).
#[derive(Debug, Clone, Copy)]
pub struct CustomRegion;

impl CustomRegion {
    /// Creates a custom [`Region`] with the specified `name` and `code`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "factory constructor returning Region mirrors QuantLib C++ CustomRegion"
    )]
    pub fn new(name: impl Into<String>, code: impl Into<String>) -> Region {
        Region::new(name.into(), code.into())
    }
}

macro_rules! define_regions {
    ($(
        $(#[$meta:meta])*
        $struct_name:ident => ($name:expr, $code:expr)
    ),* $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
            pub struct $struct_name;

            impl $struct_name {
                /// Returns the [`Region`] specification.
                pub const fn region() -> Region {
                    Region::from_static($name, $code)
                }

                /// Creates the [`Region`] specification.
                #[expect(
                    clippy::new_ret_no_self,
                    reason = "factory constructor returning Region mirrors QuantLib C++ region classes"
                )]
                pub const fn new() -> Region {
                    Self::region()
                }
            }

            impl From<$struct_name> for Region {
                fn from(_: $struct_name) -> Self {
                    $struct_name::region()
                }
            }
        )*
    };
}

define_regions!(
    /// Australia as a geographical/economic region (`QuantLib::AustraliaRegion`).
    AustraliaRegion => ("Australia", "AU"),
    /// European Union as a geographical/economic region (`QuantLib::EURegion`).
    EURegion => ("EU", "EU"),
    /// France as a geographical/economic region (`QuantLib::FranceRegion`).
    FranceRegion => ("France", "FR"),
    /// Generic region, for indexes that belong to none (`QuantLib::GenericRegion`).
    GenericRegion => ("Generic", "GENERIC"),
    /// United Kingdom as a geographical/economic region (`QuantLib::UKRegion`).
    UKRegion => ("UK", "UK"),
    /// United States as a geographical/economic region (`QuantLib::USRegion`).
    USRegion => ("USA", "US"),
    /// South Africa as a geographical/economic region (`QuantLib::ZARegion`).
    ZARegion => ("South Africa", "ZA"),
);
