//! Jarrow-Yildirim (JY) inflation model parametrization (`QuantExt::InfJyParameterization`).

use crate::models::fx_bs::FxBsParametrization;
use crate::models::inf_dk::InfLgm1fParametrization;
use crate::models::parametrization::Parametrization;
use rustingale_core::{Real, Size};
use rustingale_currencies::Currency;
use rustingale_models::calibration::Parameter;
use std::fmt;

/// Jarrow-Yildirim inflation parametrization (`QuantExt::InfJyParameterization`).
///
/// Combines a real-rate 1-factor LGM parametrization over a zero-inflation term structure
/// (parameters `0` and `1`) with an FX-BS-like CPI index volatility parametrization
/// (parameter `2`), driven by two correlated Brownian motions.
pub struct InfJyParametrization {
    real_rate: InfLgm1fParametrization,
    index: Box<dyn FxBsParametrization>,
    index_name: String,
    index_is_interpolated: bool,
}

impl Clone for InfJyParametrization {
    fn clone(&self) -> Self {
        Self {
            real_rate: self.real_rate.clone(),
            index: self.index.clone_box(),
            index_name: self.index_name.clone(),
            index_is_interpolated: self.index_is_interpolated,
        }
    }
}

impl fmt::Debug for InfJyParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InfJyParametrization")
            .field("real_rate", &self.real_rate)
            .field("index_name", &self.index_name)
            .field("index_is_interpolated", &self.index_is_interpolated)
            .finish_non_exhaustive()
    }
}

impl InfJyParametrization {
    /// Creates a Jarrow-Yildirim inflation parametrization.
    pub fn new(
        real_rate: InfLgm1fParametrization,
        index: Box<dyn FxBsParametrization>,
        index_name: impl Into<String>,
        index_is_interpolated: bool,
    ) -> Self {
        Self {
            real_rate,
            index,
            index_name: index_name.into(),
            index_is_interpolated,
        }
    }

    /// Real-rate LGM1F parametrization component.
    pub fn real_rate(&self) -> &InfLgm1fParametrization {
        &self.real_rate
    }

    /// Mutable access to the real-rate LGM1F parametrization component.
    pub fn real_rate_mut(&mut self) -> &mut InfLgm1fParametrization {
        &mut self.real_rate
    }

    /// CPI index volatility component (modelled with FX Black-Scholes structure).
    pub fn index(&self) -> &dyn FxBsParametrization {
        self.index.as_ref()
    }

    /// Mutable access to the CPI index volatility component.
    pub fn index_mut(&mut self) -> &mut dyn FxBsParametrization {
        self.index.as_mut()
    }

    /// Inflation index name.
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Whether the inflation index is linearly interpolated across its period.
    pub fn index_is_interpolated(&self) -> bool {
        self.index_is_interpolated
    }
}

impl Parametrization for InfJyParametrization {
    fn currency(&self) -> &Currency {
        self.real_rate.currency()
    }

    fn name(&self) -> &str {
        self.real_rate.name()
    }

    fn number_of_parameters(&self) -> Size {
        3
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        match i {
            0 | 1 => self.real_rate.parameter_times(i),
            2 => self.index.parameter_times(0),
            _ => &[],
        }
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 | 1 => self.real_rate.parameter(i),
            2 => self.index.parameter(0),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 | 1 => self.real_rate.parameter_mut(i),
            2 => self.index.parameter_mut(0),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        match i {
            0 | 1 => self.real_rate.direct(i, x),
            2 => self.index.direct(0, x),
            _ => x,
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        match i {
            0 | 1 => self.real_rate.inverse(i, y),
            2 => self.index.inverse(0, y),
            _ => y,
        }
    }

    fn update(&mut self) {
        self.real_rate.update();
        self.index.update();
    }
}
