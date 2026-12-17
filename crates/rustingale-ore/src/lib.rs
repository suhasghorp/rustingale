//! Open Source Risk Engine (ORE) models, calibration engines, scenario simulation, and XVA exposure analytics.
//!
//! This crate ports `QuantExt` cross-asset models (`CrossAssetModel`, LGM1F, Hull-White, FX BS,
//! and multi-asset components), analytic calibration engines, Monte Carlo scenario generation,
//! PV cube valuation, and exposure reduction (EPE, ENE, PFE, Basel EE/EEE/EEPE).

pub mod market_risk;
pub mod models;
pub mod pricing_engines;
pub mod simulation;
pub mod xva;
