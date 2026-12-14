//! Results of a quanto option (`QuantLib::QuantoOptionResults`,
//! `ql/instruments/quantovanillaoption.hpp`).

use rustingale_core::{QlError, Real, Result};

use crate::instrument::InstrumentResults;
use crate::option_results::OptionResults;

/// A one-asset option's results plus the quanto sensitivities.
///
/// C++ `QuantoVanillaOption` and `QuantoForwardVanillaOption` differ from
/// their plain versions only in these results, so here a quanto option is a
/// [`VanillaOption`](crate::VanillaOption) or
/// [`ForwardVanillaOption`](crate::ForwardVanillaOption) priced by a quanto
/// engine.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantoOptionResults {
    /// Value and Greeks.
    pub results: OptionResults,
    /// Sensitivity to the exchange-rate volatility.
    pub qvega: Option<Real>,
    /// Sensitivity to the foreign risk-free rate.
    pub qrho: Option<Real>,
    /// Sensitivity to the correlation between underlying and exchange rate.
    pub qlambda: Option<Real>,
}

fn provided(value: Option<Real>, name: &str) -> Result<Real> {
    value.ok_or_else(|| QlError::InvalidOperation(format!("{name} not provided")))
}

impl QuantoOptionResults {
    /// Sensitivity to the exchange-rate volatility (C++ `qvega()`).
    pub fn qvega(&self) -> Result<Real> {
        provided(self.qvega, "exchange rate vega")
    }

    /// Sensitivity to the foreign risk-free rate (C++ `qrho()`).
    pub fn qrho(&self) -> Result<Real> {
        provided(self.qrho, "foreign interest rate rho")
    }

    /// Sensitivity to the correlation (C++ `qlambda()`).
    pub fn qlambda(&self) -> Result<Real> {
        provided(self.qlambda, "quanto correlation sensitivity")
    }
}

impl InstrumentResults for QuantoOptionResults {
    fn npv(&self) -> Real {
        self.results.value
    }
}
