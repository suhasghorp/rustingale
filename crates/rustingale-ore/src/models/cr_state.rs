//! Generic credit-state parametrization (`QuantExt::CrStateParametrization`).

use crate::models::parametrization::Parametrization;
use rustingale_core::Size;
use rustingale_currencies::Currency;

/// Generic credit-state parametrization (`QuantExt::CrStateParametrization`).
///
/// Represents an unparametrized standard Brownian state process with 1 Brownian
/// motion, 1 state variable, and 0 calibration parameters.
#[derive(Debug, Clone)]
pub struct CrStateParametrization {
    currency: Currency,
    name: String,
    id: Size,
}

impl CrStateParametrization {
    /// Creates a credit-state parametrization with identifier `id`.
    pub fn new(id: Size) -> Self {
        Self {
            currency: Currency::empty_currency(),
            name: format!("CrState_{id}"),
            id,
        }
    }

    /// Returns the component identifier.
    pub fn id(&self) -> Size {
        self.id
    }
}

impl Parametrization for CrStateParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        0
    }
}
