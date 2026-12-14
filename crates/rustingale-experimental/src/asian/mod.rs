//! Asian option engines (`ql/experimental/asian/` and the Vecer engine of
//! `ql/experimental/exoticoptions/`).
//!
//! `AnalyticDiscreteGeometricAveragePriceAsianHestonEngine` is in
//! [`rustingale_engines::asian`], whose Monte Carlo engine needs it.

mod analytic_continuous_geometric_average_price_heston;
mod continuous_arithmetic_vecer;

pub use analytic_continuous_geometric_average_price_heston::AnalyticContinuousGeometricAveragePriceAsianHestonEngine;
pub use continuous_arithmetic_vecer::ContinuousArithmeticAsianVecerEngine;
