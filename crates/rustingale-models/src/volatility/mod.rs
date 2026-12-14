//! Volatility estimators and GARCH(1,1) model matching
//! `ql/volatilitymodel.hpp` and `ql/models/volatility/`.

pub mod estimators;
pub mod garch;
pub mod grid_model_local_vol_surface;

pub use estimators::{
    ConstantEstimator, GarmanKlassOpenClose, GarmanKlassPoint, GarmanKlassSigma1,
    GarmanKlassSigma3, GarmanKlassSigma4, GarmanKlassSigma5, GarmanKlassSigma6,
    GarmanKlassSimpleSigma, ParkinsonSigma, SimpleLocalEstimator,
};
pub use garch::{Garch11, Garch11Mode};
pub use grid_model_local_vol_surface::GridModelLocalVolSurface;

use rustingale_core::{Result, Volatility};
use rustingale_time::TimeSeries;

/// Local volatility estimator over a historical [`TimeSeries`] (`QuantLib::LocalVolatilityEstimator`).
pub trait LocalVolatilityEstimator<T>: Send + Sync {
    /// Computes a historical volatility time series from `quote_series`.
    fn calculate(&self, quote_series: &TimeSeries<T>) -> Result<TimeSeries<Volatility>>;
}

/// Volatility compositor transforming and calibrating against a volatility [`TimeSeries`]
/// (`QuantLib::VolatilityCompositor`).
pub trait VolatilityCompositor: Send + Sync {
    /// Computes the composed/forecasted volatility series from `volatility_series`.
    fn calculate(
        &self,
        volatility_series: &TimeSeries<Volatility>,
    ) -> Result<TimeSeries<Volatility>>;

    /// Calibrates the compositor parameters from `volatility_series`.
    fn calibrate(&mut self, volatility_series: &TimeSeries<Volatility>) -> Result<()>;
}
