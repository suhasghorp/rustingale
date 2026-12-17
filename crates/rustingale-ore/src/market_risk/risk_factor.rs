//! Risk-factor keys, classifications, and historical return transformations
//! (`OREAnalytics::ReturnConfiguration`).

use rustingale_core::{QlError, Real, Result, close, ql_require};
use std::collections::BTreeMap;
use std::fmt;

/// Asset-class bucket used to group risk factors in VaR breakdown reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RiskClass {
    /// Portfolio aggregate across all risk factors.
    All,
    /// Discount, yield, index curves, and IR option/swaption volatilities.
    InterestRate,
    /// FX spot rates and FX volatilities.
    Fx,
    /// Equity spot prices, dividend curves, and equity volatilities.
    Equity,
    /// Survival curves, recovery rates, CDS volatilities, and security spreads.
    Credit,
    /// CPI indices and zero/YoY inflation curves and volatilities.
    Inflation,
    /// Commodity curves and volatilities.
    Commodity,
}

impl fmt::Display for RiskClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::All => "All",
            Self::InterestRate => "InterestRate",
            Self::Fx => "FX",
            Self::Equity => "Equity",
            Self::Credit => "Credit",
            Self::Inflation => "Inflation",
            Self::Commodity => "Commodity",
        })
    }
}

/// Risk-factor category prefix matching ORE `RiskFactorKey::KeyType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RiskFactorKeyType {
    /// `DiscountCurve`
    DiscountCurve,
    /// `YieldCurve`
    YieldCurve,
    /// `IndexCurve`
    IndexCurve,
    /// `SwaptionVolatility`
    SwaptionVolatility,
    /// `YieldVolatility`
    YieldVolatility,
    /// `OptionletVolatility`
    OptionletVolatility,
    /// `FXSpot`
    FxSpot,
    /// `FXVolatility`
    FxVolatility,
    /// `EquitySpot`
    EquitySpot,
    /// `EquityVolatility`
    EquityVolatility,
    /// `DividendYield`
    DividendYield,
    /// `SurvivalProbability`
    SurvivalProbability,
    /// `RecoveryRate`
    RecoveryRate,
    /// `CDSVolatility`
    CdsVolatility,
    /// `BaseCorrelation`
    BaseCorrelation,
    /// `CPIIndex`
    CpiIndex,
    /// `ZeroInflationCurve`
    ZeroInflationCurve,
    /// `YoYInflationCurve`
    YoYInflationCurve,
    /// `ZeroInflationCapFloorVolatility`
    ZeroInflationCapFloorVolatility,
    /// `YoYInflationCapFloorVolatility`
    YoYInflationCapFloorVolatility,
    /// `CommodityCurve`
    CommodityCurve,
    /// `CommodityVolatility`
    CommodityVolatility,
    /// `SecuritySpread`
    SecuritySpread,
    /// `Correlation`
    Correlation,
}

impl RiskFactorKeyType {
    /// Parses the ORE string prefix for a risk-factor key type.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "DiscountCurve" => Ok(Self::DiscountCurve),
            "YieldCurve" => Ok(Self::YieldCurve),
            "IndexCurve" => Ok(Self::IndexCurve),
            "SwaptionVolatility" => Ok(Self::SwaptionVolatility),
            "YieldVolatility" => Ok(Self::YieldVolatility),
            "OptionletVolatility" => Ok(Self::OptionletVolatility),
            "FXSpot" => Ok(Self::FxSpot),
            "FXVolatility" => Ok(Self::FxVolatility),
            "EquitySpot" => Ok(Self::EquitySpot),
            "EquityVolatility" => Ok(Self::EquityVolatility),
            "DividendYield" => Ok(Self::DividendYield),
            "SurvivalProbability" => Ok(Self::SurvivalProbability),
            "RecoveryRate" => Ok(Self::RecoveryRate),
            "CDSVolatility" => Ok(Self::CdsVolatility),
            "BaseCorrelation" => Ok(Self::BaseCorrelation),
            "CPIIndex" => Ok(Self::CpiIndex),
            "ZeroInflationCurve" => Ok(Self::ZeroInflationCurve),
            "YoYInflationCurve" => Ok(Self::YoYInflationCurve),
            "ZeroInflationCapFloorVolatility" => Ok(Self::ZeroInflationCapFloorVolatility),
            "YoYInflationCapFloorVolatility" => Ok(Self::YoYInflationCapFloorVolatility),
            "CommodityCurve" => Ok(Self::CommodityCurve),
            "CommodityVolatility" => Ok(Self::CommodityVolatility),
            "SecuritySpread" => Ok(Self::SecuritySpread),
            "Correlation" => Ok(Self::Correlation),
            _ => Err(QlError::InvalidArgument(format!(
                "unknown RiskFactorKeyType '{s}'"
            ))),
        }
    }

    /// Canonical ORE key-type prefix string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiscountCurve => "DiscountCurve",
            Self::YieldCurve => "YieldCurve",
            Self::IndexCurve => "IndexCurve",
            Self::SwaptionVolatility => "SwaptionVolatility",
            Self::YieldVolatility => "YieldVolatility",
            Self::OptionletVolatility => "OptionletVolatility",
            Self::FxSpot => "FXSpot",
            Self::FxVolatility => "FXVolatility",
            Self::EquitySpot => "EquitySpot",
            Self::EquityVolatility => "EquityVolatility",
            Self::DividendYield => "DividendYield",
            Self::SurvivalProbability => "SurvivalProbability",
            Self::RecoveryRate => "RecoveryRate",
            Self::CdsVolatility => "CDSVolatility",
            Self::BaseCorrelation => "BaseCorrelation",
            Self::CpiIndex => "CPIIndex",
            Self::ZeroInflationCurve => "ZeroInflationCurve",
            Self::YoYInflationCurve => "YoYInflationCurve",
            Self::ZeroInflationCapFloorVolatility => "ZeroInflationCapFloorVolatility",
            Self::YoYInflationCapFloorVolatility => "YoYInflationCapFloorVolatility",
            Self::CommodityCurve => "CommodityCurve",
            Self::CommodityVolatility => "CommodityVolatility",
            Self::SecuritySpread => "SecuritySpread",
            Self::Correlation => "Correlation",
        }
    }

    /// Maps this risk-factor type to its standalone [`RiskClass`].
    #[must_use]
    pub const fn risk_class(self) -> RiskClass {
        match self {
            Self::DiscountCurve
            | Self::YieldCurve
            | Self::IndexCurve
            | Self::SwaptionVolatility
            | Self::YieldVolatility
            | Self::OptionletVolatility
            | Self::Correlation => RiskClass::InterestRate,
            Self::FxSpot | Self::FxVolatility => RiskClass::Fx,
            Self::EquitySpot | Self::EquityVolatility | Self::DividendYield => RiskClass::Equity,
            Self::SurvivalProbability
            | Self::RecoveryRate
            | Self::CdsVolatility
            | Self::BaseCorrelation
            | Self::SecuritySpread => RiskClass::Credit,
            Self::CpiIndex
            | Self::ZeroInflationCurve
            | Self::YoYInflationCurve
            | Self::ZeroInflationCapFloorVolatility
            | Self::YoYInflationCapFloorVolatility => RiskClass::Inflation,
            Self::CommodityCurve | Self::CommodityVolatility => RiskClass::Commodity,
        }
    }
}

impl fmt::Display for RiskFactorKeyType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unique identifier of one market risk factor pillar (`Type/Name/Index`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RiskFactorKey {
    /// Risk factor type (e.g., `DiscountCurve`, `IndexCurve`, `FXSpot`).
    pub key_type: RiskFactorKeyType,
    /// Factor name (e.g., `"EUR"`, `"EUR-EURIBOR-6M"`, `"USDEUR"`).
    pub name: String,
    /// Pillar / bucket index (0-based).
    pub index: usize,
}

impl RiskFactorKey {
    /// Constructs a new [`RiskFactorKey`].
    #[must_use]
    pub fn new(key_type: RiskFactorKeyType, name: impl Into<String>, index: usize) -> Self {
        Self {
            key_type,
            name: name.into(),
            index,
        }
    }

    /// Parses canonical ORE strings of the form `KeyType/Name/Index` (or `KeyType/Name` -> index 0).
    pub fn parse(s: &str) -> Result<Self> {
        let mut parts = s.split('/');
        let kt_str = parts.next().ok_or_else(|| {
            QlError::InvalidArgument(format!("empty RiskFactorKey string '{s}'"))
        })?;
        let name = parts.next().ok_or_else(|| {
            QlError::InvalidArgument(format!("missing name in RiskFactorKey '{s}'"))
        })?;
        let rest: Vec<&str> = parts.collect();
        let index = match rest.len() {
            0 => 0,
            1 => rest[0].parse::<usize>().map_err(|e| {
                QlError::InvalidArgument(format!("invalid pillar index in '{s}': {e}"))
            })?,
            _ => {
                // Allow slash inside correlation/composite names before final index
                let last = rest[rest.len() - 1];
                let idx = last.parse::<usize>().map_err(|e| {
                    QlError::InvalidArgument(format!("invalid pillar index in '{s}': {e}"))
                })?;
                let mut full_name = String::from(name);
                for seg in &rest[..rest.len() - 1] {
                    full_name.push('/');
                    full_name.push_str(seg);
                }
                return Ok(Self {
                    key_type: RiskFactorKeyType::parse(kt_str)?,
                    name: full_name,
                    index: idx,
                });
            }
        };
        Ok(Self {
            key_type: RiskFactorKeyType::parse(kt_str)?,
            name: name.to_owned(),
            index,
        })
    }

    /// Returns the asset-class bucket for this key.
    #[must_use]
    pub const fn risk_class(&self) -> RiskClass {
        self.key_type.risk_class()
    }
}

impl fmt::Display for RiskFactorKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}/{}", self.key_type.as_str(), self.name, self.index)
    }
}

/// Historical shift transformation rule (`ReturnConfiguration::ReturnType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ReturnType {
    /// Additive shift `r = v2 - v1`, applied as `base + r`.
    Absolute,
    /// Relative shift `r = (v2 + d) / (v1 + d) - 1`, applied as `base * (1 + r)`.
    Relative,
    /// Logarithmic shift `r = ln((v2 + d) / (v1 + d))`, applied as `base * exp(r)`.
    Log,
}

/// Return type plus optional scalar shift displacement.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReturnSpec {
    /// Transformation rule.
    pub return_type: ReturnType,
    /// Optional additive displacement before taking relative/log ratios (default `0.0`).
    pub displacement: Real,
}

impl ReturnSpec {
    /// Creates a [`ReturnSpec`] with zero displacement.
    #[must_use]
    pub const fn new(return_type: ReturnType) -> Self {
        Self {
            return_type,
            displacement: 0.0,
        }
    }

    /// Creates a [`ReturnSpec`] with explicit displacement.
    #[must_use]
    pub const fn with_displacement(return_type: ReturnType, displacement: Real) -> Self {
        Self {
            return_type,
            displacement,
        }
    }
}

/// Per-risk-factor historical return configuration (`OREAnalytics::ReturnConfiguration`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReturnConfiguration {
    specs: BTreeMap<(RiskFactorKeyType, String), ReturnSpec>,
}

impl Default for ReturnConfiguration {
    /// Matches ORE `ReturnConfiguration::ReturnConfiguration()`.
    fn default() -> Self {
        let mut specs = BTreeMap::new();
        let defaults = [
            (RiskFactorKeyType::DiscountCurve, ReturnType::Log),
            (RiskFactorKeyType::YieldCurve, ReturnType::Log),
            (RiskFactorKeyType::IndexCurve, ReturnType::Log),
            (RiskFactorKeyType::SwaptionVolatility, ReturnType::Relative),
            (RiskFactorKeyType::YieldVolatility, ReturnType::Relative),
            (RiskFactorKeyType::OptionletVolatility, ReturnType::Relative),
            (RiskFactorKeyType::FxSpot, ReturnType::Relative),
            (RiskFactorKeyType::FxVolatility, ReturnType::Relative),
            (RiskFactorKeyType::EquitySpot, ReturnType::Relative),
            (RiskFactorKeyType::EquityVolatility, ReturnType::Relative),
            (RiskFactorKeyType::DividendYield, ReturnType::Log),
            (RiskFactorKeyType::SurvivalProbability, ReturnType::Log),
            (RiskFactorKeyType::RecoveryRate, ReturnType::Absolute),
            (RiskFactorKeyType::CdsVolatility, ReturnType::Relative),
            (RiskFactorKeyType::BaseCorrelation, ReturnType::Absolute),
            (RiskFactorKeyType::CpiIndex, ReturnType::Relative),
            (RiskFactorKeyType::ZeroInflationCurve, ReturnType::Absolute),
            (RiskFactorKeyType::YoYInflationCurve, ReturnType::Absolute),
            (
                RiskFactorKeyType::ZeroInflationCapFloorVolatility,
                ReturnType::Relative,
            ),
            (
                RiskFactorKeyType::YoYInflationCapFloorVolatility,
                ReturnType::Relative,
            ),
            (RiskFactorKeyType::CommodityCurve, ReturnType::Relative),
            (RiskFactorKeyType::CommodityVolatility, ReturnType::Relative),
            (RiskFactorKeyType::SecuritySpread, ReturnType::Absolute),
            (RiskFactorKeyType::Correlation, ReturnType::Absolute),
        ];
        for (kt, rt) in defaults {
            specs.insert((kt, String::new()), ReturnSpec::new(rt));
        }
        Self { specs }
    }
}

impl ReturnConfiguration {
    /// Creates an empty configuration with no default key-type entries.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            specs: BTreeMap::new(),
        }
    }

    /// Sets or overrides the return rule for `(key_type, name)` (use `""` for key-type default).
    pub fn set_rule(
        &mut self,
        key_type: RiskFactorKeyType,
        name: impl Into<String>,
        spec: ReturnSpec,
    ) {
        self.specs.insert((key_type, name.into()), spec);
    }

    /// Resolves the [`ReturnSpec`] for a specific [`RiskFactorKey`], falling back to the type default.
    pub fn spec_for(&self, key: &RiskFactorKey) -> Result<ReturnSpec> {
        if let Some(&spec) = self.specs.get(&(key.key_type, key.name.clone())) {
            return Ok(spec);
        }
        if let Some(&spec) = self.specs.get(&(key.key_type, String::new())) {
            return Ok(spec);
        }
        Err(QlError::InvalidArgument(format!(
            "no ReturnSpec configured for risk factor '{key}'"
        )))
    }

    /// Computes the historical shift between `v1` and `v2`.
    pub fn return_value(&self, key: &RiskFactorKey, v1: Real, v2: Real) -> Result<Real> {
        let spec = self.spec_for(key)?;
        match spec.return_type {
            ReturnType::Absolute => Ok(v2 - v1),
            ReturnType::Relative => {
                let d1 = v1 + spec.displacement;
                ql_require!(
                    !close(d1, 0.0),
                    "zero displaced denominator for relative return on '{key}'"
                );
                Ok((v2 + spec.displacement) / d1 - 1.0)
            }
            ReturnType::Log => {
                let d1 = v1 + spec.displacement;
                let d2 = v2 + spec.displacement;
                ql_require!(
                    !close(d1, 0.0) && d2 / d1 > 0.0,
                    "non-positive ratio ({d2}/{d1}) for log return on '{key}'"
                );
                Ok((d2 / d1).ln())
            }
        }
    }

    /// Applies `ret` onto `base_value` to produce the shocked scenario value.
    pub fn apply_return(&self, key: &RiskFactorKey, base_value: Real, ret: Real) -> Result<Real> {
        let spec = self.spec_for(key)?;
        Ok(match spec.return_type {
            ReturnType::Absolute => base_value + ret,
            ReturnType::Relative => (base_value + spec.displacement) * (1.0 + ret) - spec.displacement,
            ReturnType::Log => (base_value + spec.displacement) * ret.exp() - spec.displacement,
        })
    }
}
