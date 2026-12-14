//! Currency specification matching `ql/currency.hpp` and `ql/currency.cpp`.

use rustingale_core::{Integer, QlError, Result, Rounding};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct CurrencyData {
    name: Cow<'static, str>,
    code: Cow<'static, str>,
    numeric_code: Integer,
    symbol: Cow<'static, str>,
    fraction_symbol: Cow<'static, str>,
    fractions_per_unit: Integer,
    rounding: Rounding,
    triangulation_currency: Currency,
    minor_unit_codes: BTreeSet<String>,
}

/// Currency specification (`QuantLib::Currency`).
///
/// Default-constructed instances are empty placeholders (`empty() == true`)
/// whose inspectors return `Err(QlError::MissingData(...))`.
/// Two non-empty currencies are equal when their ISO `code()` strings match.
#[derive(Debug, Clone, Default)]
pub struct Currency {
    data: Option<Arc<CurrencyData>>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Currency {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.data.as_deref().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Currency {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let data = Option::<CurrencyData>::deserialize(deserializer)?;
        Ok(Self {
            data: data.map(Arc::new),
        })
    }
}

impl Currency {
    /// Creates an empty placeholder currency (`empty() == true`).
    pub const fn empty_currency() -> Self {
        Self { data: None }
    }

    /// Creates a currency specification with the given attributes.
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        code: impl Into<Cow<'static, str>>,
        numeric_code: Integer,
        symbol: impl Into<Cow<'static, str>>,
        fraction_symbol: impl Into<Cow<'static, str>>,
        fractions_per_unit: Integer,
        rounding: Rounding,
    ) -> Self {
        Self {
            data: Some(Arc::new(CurrencyData {
                name: name.into(),
                code: code.into(),
                numeric_code,
                symbol: symbol.into(),
                fraction_symbol: fraction_symbol.into(),
                fractions_per_unit,
                rounding,
                triangulation_currency: Self::empty_currency(),
                minor_unit_codes: BTreeSet::new(),
            })),
        }
    }

    /// Attaches a triangulation currency (used for legacy currencies linked to e.g. `EUR`).
    ///
    /// Has no effect on an empty placeholder currency; use
    /// [`Self::try_with_triangulation_currency`] to reject empty currencies.
    pub fn with_triangulation_currency(mut self, triangulation_currency: impl Into<Self>) -> Self {
        if let Some(ref mut arc) = self.data {
            Arc::make_mut(arc).triangulation_currency = triangulation_currency.into();
        }
        self
    }

    /// Attaches a triangulation currency, returning an error if `self` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is an empty placeholder currency.
    pub fn try_with_triangulation_currency(
        mut self,
        triangulation_currency: impl Into<Self>,
    ) -> Result<Self> {
        let Some(ref mut arc) = self.data else {
            return Err(QlError::MissingData(
                "cannot set triangulation currency on empty currency".into(),
            ));
        };
        Arc::make_mut(arc).triangulation_currency = triangulation_currency.into();
        Ok(self)
    }

    /// Attaches minor unit codes (e.g. `"GBp"`, `"GBX"` for `GBP`).
    ///
    /// Has no effect on an empty placeholder currency; use
    /// [`Self::try_with_minor_unit_codes`] to reject empty currencies.
    pub fn with_minor_unit_codes(
        mut self,
        minor_unit_codes: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        if let Some(ref mut arc) = self.data {
            Arc::make_mut(arc).minor_unit_codes =
                minor_unit_codes.into_iter().map(Into::into).collect();
        }
        self
    }

    /// Attaches minor unit codes, returning an error if `self` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is an empty placeholder currency.
    pub fn try_with_minor_unit_codes(
        mut self,
        minor_unit_codes: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self> {
        let Some(ref mut arc) = self.data else {
            return Err(QlError::MissingData(
                "cannot set minor unit codes on empty currency".into(),
            ));
        };
        Arc::make_mut(arc).minor_unit_codes =
            minor_unit_codes.into_iter().map(Into::into).collect();
        Ok(self)
    }

    /// Returns `true` if this is an empty placeholder currency.
    #[inline]
    pub const fn empty(&self) -> bool {
        self.data.is_none()
    }

    /// Returns `true` if this is an empty placeholder currency.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.data.is_none()
    }

    fn data(&self) -> Result<&CurrencyData> {
        self.data
            .as_deref()
            .ok_or_else(|| QlError::MissingData("no currency data provided".into()))
    }

    /// Returns the currency name (e.g., `"U.S. dollar"`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn name(&self) -> Result<&str> {
        Ok(&self.data()?.name)
    }

    /// Returns the ISO 4217 three-letter code (e.g., `"USD"`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn code(&self) -> Result<&str> {
        Ok(&self.data()?.code)
    }

    /// Returns the ISO 4217 numeric code (e.g., `840`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn numeric_code(&self) -> Result<Integer> {
        Ok(self.data()?.numeric_code)
    }

    /// Returns the currency symbol (e.g., `"$"`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn symbol(&self) -> Result<&str> {
        Ok(&self.data()?.symbol)
    }

    /// Returns the fraction symbol (e.g., `"¢"`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn fraction_symbol(&self) -> Result<&str> {
        Ok(&self.data()?.fraction_symbol)
    }

    /// Returns the number of fractionary parts in one unit (e.g., `100`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn fractions_per_unit(&self) -> Result<Integer> {
        Ok(self.data()?.fractions_per_unit)
    }

    /// Returns the rounding convention for this currency.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn rounding(&self) -> Result<Rounding> {
        Ok(self.data()?.rounding)
    }

    /// Returns the currency used for triangulated exchange when required.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn triangulation_currency(&self) -> Result<&Self> {
        Ok(&self.data()?.triangulation_currency)
    }

    /// Returns minor unit codes (e.g., `"GBp"`, `"GBX"` for `GBP`).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if `self` is empty.
    pub fn minor_unit_codes(&self) -> Result<&BTreeSet<String>> {
        Ok(&self.data()?.minor_unit_codes)
    }
}

impl PartialEq for Currency {
    fn eq(&self, other: &Self) -> bool {
        match (&self.data, &other.data) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.code == b.code,
            _ => false,
        }
    }
}

impl Eq for Currency {}

impl Hash for Currency {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.data {
            None => None::<&str>.hash(state),
            Some(d) => Some(d.code.as_ref()).hash(state),
        }
    }
}

impl fmt::Display for Currency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.data {
            Some(d) => f.write_str(&d.code),
            None => f.write_str("null currency"),
        }
    }
}

macro_rules! define_currencies {
    ($(
        $(#[$meta:meta])*
        $struct_name:ident => (
            $name:expr,
            $code:expr,
            $numeric:expr,
            $symbol:expr,
            $fraction_symbol:expr,
            $fractions_per_unit:expr,
            $rounding:expr
            $(, $triangulation:expr)?
        )
    ),* $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
            pub struct $struct_name;

            impl $struct_name {
                /// Returns the [`Currency`](crate::Currency) specification for this currency.
                pub fn currency() -> $crate::currency::Currency {
                    static INSTANCE: std::sync::OnceLock<$crate::currency::Currency> =
                        std::sync::OnceLock::new();
                    INSTANCE
                        .get_or_init(|| {
                            let ccy = $crate::currency::Currency::new(
                                $name,
                                $code,
                                $numeric,
                                $symbol,
                                $fraction_symbol,
                                $fractions_per_unit,
                                $rounding,
                            );
                            $(
                                let ccy = ccy.with_triangulation_currency($triangulation);
                            )?
                            ccy
                        })
                        .clone()
                }

                /// Creates the [`Currency`](crate::Currency) specification for this currency.
                #[expect(
                    clippy::new_ret_no_self,
                    reason = "factory constructor returning Currency mirrors QuantLib C++ currency classes"
                )]
                pub fn new() -> $crate::currency::Currency {
                    Self::currency()
                }
            }

            impl From<$struct_name> for $crate::currency::Currency {
                fn from(_: $struct_name) -> Self {
                    $struct_name::currency()
                }
            }
        )*
    };
}

pub(crate) use define_currencies;
