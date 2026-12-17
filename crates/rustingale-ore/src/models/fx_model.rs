//! FX model base trait and Black-Scholes implementation
//! (`QuantExt::FxModel`, `QuantExt::FxBsModel`).

use crate::models::fx_bs::FxBsParametrization;
use crate::models::parametrization::Parametrization;
use rustingale_core::{Quote, Real, Result, Size, Time};
use rustingale_math::Array;
use std::sync::Arc;

/// Discretization scheme for standalone FX models (`QuantExt::FxModel::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FxDiscretization {
    /// Standard Euler step.
    #[default]
    Euler,
    /// Predictor-corrector step (for local volatility).
    Pc,
    /// Exact step.
    Exact,
    /// Exact global step.
    ExactGlobal,
}

/// Base interface for FX components in `CrossAssetModel` (`QuantExt::FxModel`).
pub trait FxModel: Send + Sync + std::fmt::Debug {
    /// Underlying parametrization reference.
    fn parametrization_base(&self) -> &dyn Parametrization;

    /// Mutable underlying parametrization reference.
    fn parametrization_base_mut(&mut self) -> &mut dyn Parametrization;

    /// Today's FX spot quote (domestic per unit foreign).
    fn fx_spot_today(&self) -> &Arc<dyn Quote>;

    /// State dimension (excluding auxiliary states).
    fn n(&self) -> Size {
        1
    }

    /// Number of Brownian drivers.
    fn m(&self) -> Size {
        1
    }

    /// Dimension of auxiliary states.
    fn n_aux(&self) -> Size {
        0
    }

    /// Number of auxiliary Brownian drivers.
    fn m_aux(&self) -> Size {
        0
    }

    /// Instantaneous FX volatility $\sigma(t, s)$.
    fn volatility(&self, t: Time, s: &Array) -> Result<Real>;

    /// Performs a marginal Euler step for $\ln X(t)$ given domestic and foreign short rates.
    fn marginal_step(
        &self,
        t0: Time,
        x0: &Array,
        dt: Time,
        dw: &Array,
        r_dom: Real,
        r_for: Real,
    ) -> Result<Array>;

    /// Updates internal parametrization caches.
    fn update(&mut self) {
        self.parametrization_base_mut().update();
    }

    /// Clones the boxed `FxModel`.
    fn clone_box(&self) -> Box<dyn FxModel>;
}

/// Black-Scholes FX model (`QuantExt::FxBsModel`).
#[derive(Debug)]
pub struct FxBsModel {
    parametrization: Box<dyn FxBsParametrization>,
}

impl Clone for FxBsModel {
    fn clone(&self) -> Self {
        Self {
            parametrization: self.parametrization.clone_box(),
        }
    }
}

impl FxBsModel {
    /// Creates a new Black-Scholes FX model.
    pub fn new(parametrization: Box<dyn FxBsParametrization>) -> Self {
        Self { parametrization }
    }

    /// Returns the underlying FX BS parametrization.
    pub fn parametrization(&self) -> &dyn FxBsParametrization {
        self.parametrization.as_ref()
    }

    /// Mutable access to the underlying FX BS parametrization.
    pub fn parametrization_mut(&mut self) -> &mut dyn FxBsParametrization {
        self.parametrization.as_mut()
    }
}

impl FxModel for FxBsModel {
    fn parametrization_base(&self) -> &dyn Parametrization {
        self.parametrization.as_ref()
    }

    fn parametrization_base_mut(&mut self) -> &mut dyn Parametrization {
        self.parametrization.as_mut()
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        self.parametrization.fx_spot_today()
    }

    fn volatility(&self, t: Time, _s: &Array) -> Result<Real> {
        Ok(self.parametrization.sigma(t))
    }

    fn marginal_step(
        &self,
        t0: Time,
        x0: &Array,
        dt: Time,
        dw: &Array,
        r_dom: Real,
        r_for: Real,
    ) -> Result<Array> {
        let sigma = self.parametrization.sigma(t0);
        let drift = (r_dom - r_for - 0.5 * sigma * sigma) * dt;
        let diff = sigma * dt.sqrt() * dw.as_slice()[0];
        Ok(Array::from_vec(vec![x0.as_slice()[0] + drift + diff]))
    }

    fn clone_box(&self) -> Box<dyn FxModel> {
        Box::new(self.clone())
    }
}
