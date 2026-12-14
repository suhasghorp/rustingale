//! Options on credit default swaps, nth-to-default swaps and synthetic CDOs
//! (`ql/experimental/credit/`).
//!
//! In C++ a `Basket` holds its loss model, which keeps a pointer back to the
//! basket it was last used with. Here a [`Basket`] is immutable data and the
//! loss models are given to the engines: [`TrancheLossModel`] for the CDO
//! engines, [`DefaultCountModel`] for the nth-to-default engine.

mod affine_hazard_rate_curve;
mod base_correlation;
mod basket;
mod binomial_loss_model;
mod black_cds_option_engine;
mod cdo_engines;
mod cds_option;
mod conditional_loss_model;
mod constant_loss_model;
mod credit_event;
mod gaussian_lhp_loss_model;
mod integral_ntd_engine;
mod loss_distribution;
mod loss_distribution_model;
mod nth_to_default;
mod pool_loss_model;
mod recursive_loss_model;
mod risky_asset_swap;
mod risky_asset_swap_option;
mod saddle_point_loss_model;
mod simulated_default_model;
mod spot_recovery_model;
mod spreaded_hazard_rate_curves;
mod synthetic_cdo;

pub use affine_hazard_rate_curve::{
    InterpolatedAffineHazardRateCurve, OneFactorAffineSurvivalCurve,
};
pub use base_correlation::{BaseCorrelationLossModel, BaseCorrelationSurface};
pub use basket::{Basket, CreditName, DefaultCountModel, TrancheLossModel, TrancheRiskModel};
pub use binomial_loss_model::BinomialLossModel;
pub use black_cds_option_engine::{
    BlackCdsOptionEngine, CdsOptionImpliedVolatility, cds_option_implied_volatility,
};
pub use cdo_engines::{IntegralCdoEngine, MidPointCdoEngine, cdo_implied_correlation};
pub use cds_option::{CdsOption, CdsOptionResults};
pub use conditional_loss_model::ConditionalLossModel;
pub use constant_loss_model::ConstantLossModel;
pub use credit_event::{
    CoveredEvent, CreditEventType, DefaultEvent, DefaultKey, DefaultSettlement, Issuer,
    Restructuring, Seniority,
};
pub use gaussian_lhp_loss_model::GaussianLhpLossModel;
pub use integral_ntd_engine::IntegralNtdEngine;
pub use loss_distribution::{
    LossDistribution, probability_of_at_least_n_events, probability_of_n_events,
};
pub use loss_distribution_model::LossDistributionModel;
pub use nth_to_default::{NthToDefault, NthToDefaultResults, NthToDefaultTerms};
pub use pool_loss_model::PoolLossModel;
pub use recursive_loss_model::RecursiveLossModel;
pub use risky_asset_swap::{
    AssetSwapHelper, AssetSwapHelperLeg, AssetSwapHelperTerms, RiskyAssetSwap,
    RiskyAssetSwapEngine, RiskyAssetSwapLeg, RiskyAssetSwapResults,
};
pub use risky_asset_swap_option::{BachelierRiskyAssetSwapOptionEngine, RiskyAssetSwapOption};
pub use saddle_point_loss_model::SaddlePointLossModel;
pub use simulated_default_model::{ConfidenceInterval, SimulatedDefaultModel};
pub use spot_recovery_model::SpotRecoveryModel;
pub use spreaded_hazard_rate_curves::{FactorSpreadedHazardRateCurve, SpreadedHazardRateCurve};
pub use synthetic_cdo::{SyntheticCdo, SyntheticCdoResults, SyntheticCdoTerms};
