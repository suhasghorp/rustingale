//! Results of a one-asset option (`QuantLib::OneAssetOption::results`, the
//! `Instrument`, `Greeks` and `MoreGreeks` results combined).

use std::collections::BTreeMap;

use rustingale_core::{QlError, Real, Result};

/// Value and sensitivities of a one-asset option.
///
/// A Greek is `None` when the engine does not provide it; the accessors then
/// return the C++ error ("delta not provided", …).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptionResults {
    /// Net present value.
    pub value: Real,
    /// Error estimate of `value` (Monte Carlo engines).
    pub error_estimate: Option<Real>,
    /// Sensitivity to the spot.
    pub delta: Option<Real>,
    /// Sensitivity to the forward.
    pub delta_forward: Option<Real>,
    /// Percentage sensitivity to a percentage change in the spot.
    pub elasticity: Option<Real>,
    /// Second derivative with respect to the spot.
    pub gamma: Option<Real>,
    /// Sensitivity to time.
    pub theta: Option<Real>,
    /// Theta per day.
    pub theta_per_day: Option<Real>,
    /// Sensitivity to volatility.
    pub vega: Option<Real>,
    /// Sensitivity to the risk-free rate.
    pub rho: Option<Real>,
    /// Sensitivity to the dividend yield.
    pub dividend_rho: Option<Real>,
    /// Sensitivity to the strike.
    pub strike_sensitivity: Option<Real>,
    /// Probability of ending in the money under the bond measure.
    pub itm_cash_probability: Option<Real>,
    /// Engine-specific numeric extra results (C++ `additionalResults`).
    pub additional_results: BTreeMap<String, Real>,
    /// Engine-specific text extra results (C++ `additionalResults` holding a
    /// `std::string`, e.g. the Bjerksund-Stensland `exerciseType`).
    pub additional_labels: BTreeMap<String, String>,
}

fn provided(value: Option<Real>, name: &str) -> Result<Real> {
    value.ok_or_else(|| QlError::InvalidOperation(format!("{name} not provided")))
}

impl OptionResults {
    /// Results holding only a value.
    pub fn from_value(value: Real) -> Self {
        Self {
            value,
            ..Self::default()
        }
    }

    /// Results of an expired option: no value and no sensitivities
    /// (C++ `setupExpired`).
    pub fn expired() -> Self {
        let zero = Some(0.0);
        Self {
            value: 0.0,
            error_estimate: zero,
            delta: zero,
            delta_forward: zero,
            elasticity: zero,
            gamma: zero,
            theta: zero,
            theta_per_day: zero,
            vega: zero,
            rho: zero,
            dividend_rho: zero,
            strike_sensitivity: zero,
            itm_cash_probability: zero,
            additional_results: BTreeMap::new(),
            additional_labels: BTreeMap::new(),
        }
    }

    /// Net present value (C++ `NPV()`).
    pub const fn npv(&self) -> Real {
        self.value
    }

    /// Error estimate of the value.
    pub fn error_estimate(&self) -> Result<Real> {
        provided(self.error_estimate, "error estimate")
    }

    /// Delta.
    pub fn delta(&self) -> Result<Real> {
        provided(self.delta, "delta")
    }

    /// Forward delta.
    pub fn delta_forward(&self) -> Result<Real> {
        provided(self.delta_forward, "forward delta")
    }

    /// Elasticity.
    pub fn elasticity(&self) -> Result<Real> {
        provided(self.elasticity, "elasticity")
    }

    /// Gamma.
    pub fn gamma(&self) -> Result<Real> {
        provided(self.gamma, "gamma")
    }

    /// Theta.
    pub fn theta(&self) -> Result<Real> {
        provided(self.theta, "theta")
    }

    /// Theta per day.
    pub fn theta_per_day(&self) -> Result<Real> {
        provided(self.theta_per_day, "theta per-day")
    }

    /// Vega.
    pub fn vega(&self) -> Result<Real> {
        provided(self.vega, "vega")
    }

    /// Rho.
    pub fn rho(&self) -> Result<Real> {
        provided(self.rho, "rho")
    }

    /// Dividend rho.
    pub fn dividend_rho(&self) -> Result<Real> {
        provided(self.dividend_rho, "dividend rho")
    }

    /// Strike sensitivity.
    pub fn strike_sensitivity(&self) -> Result<Real> {
        provided(self.strike_sensitivity, "strike sensitivity")
    }

    /// In-the-money cash probability.
    pub fn itm_cash_probability(&self) -> Result<Real> {
        provided(self.itm_cash_probability, "in-the-money cash probability")
    }

    /// An engine-specific text result.
    ///
    /// # Errors
    /// Returns an error if the engine does not provide it.
    pub fn additional_label(&self, name: &str) -> Result<&str> {
        self.additional_labels
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| QlError::InvalidOperation(format!("{name} not provided")))
    }

    /// An engine-specific extra result.
    pub fn additional_result(&self, name: &str) -> Result<Real> {
        self.additional_results
            .get(name)
            .copied()
            .ok_or_else(|| QlError::InvalidOperation(format!("{name} not provided")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_greek_is_an_error() {
        let r = OptionResults::from_value(1.5);
        assert!((r.npv() - 1.5).abs() < 1e-15);
        let err = r.delta().unwrap_err().to_string();
        assert!(err.contains("delta not provided"), "{err}");
    }
}
