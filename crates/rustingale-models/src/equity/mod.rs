//! Equity stochastic-volatility models, calibration helpers, and analytic pricers matching
//! `ql/models/equity/` and `ql/pricingengines/vanilla/`.

pub mod analytic_pricers;
pub mod bates_model;
pub mod exponential_fitting_pricer;
mod exponential_fitting_rules;
pub mod fdm_slv_ops;
pub mod gjr_garch_model;
pub mod heston_black_vol_surface;
pub mod heston_control_variate;
pub mod heston_expansion;
mod heston_expansion_formulas;
pub mod heston_model;
pub mod heston_model_helper;
pub mod heston_optimal_alpha;
pub mod heston_slv_model;
pub mod hybrid_pricers;
pub mod rough_heston_model;
pub mod rough_heston_pricer;

pub use analytic_pricers::{
    AnalyticBatesDetJumpPricer, AnalyticBatesDoubleExpDetJumpPricer, AnalyticBatesDoubleExpPricer,
    AnalyticBatesPricer, AnalyticGjrGarchPricer, AnalyticHestonPricer, AnalyticPtdHestonPricer,
    ComplexLogFormula, CosHestonPricer, FourierIntegration, andersen_piterbarg_integration_limit,
    heston_chf, heston_ln_chf, ptd_heston_chf, ptd_heston_ln_chf,
};
pub use bates_model::{
    BatesDetJumpModel, BatesDoubleExpDetJumpModel, BatesDoubleExpModel, BatesModel,
};
pub use exponential_fitting_pricer::ExponentialFittingHestonPricer;
pub use fdm_slv_ops::{
    FdmHestonFwdOp, FdmHestonGreensAlgorithm, FdmHestonGreensFct, FdmMesherIntegral,
    FdmSquareRootFwdOp, FdmSquareRootTransform,
};
pub use gjr_garch_model::{GjrGarchModel, GjrGarchVolatilityConstraint};
pub use heston_black_vol_surface::HestonBlackVolSurface;
pub use heston_control_variate::{HestonControlVariate, HestonParameters, optimal_control_variate};
pub use heston_expansion::{
    FordeHestonExpansion, HestonExpansion, HestonExpansionFormula, HestonExpansionPricer,
    LppHestonExpansion,
};
pub use heston_model::{HestonFellerConstraint, HestonModel, PiecewiseTimeDependentHestonModel};
pub use heston_model_helper::{HestonModelHelper, HestonOptionPricer};
pub use heston_optimal_alpha::OptimalAlpha;
pub use heston_slv_model::{
    HestonSlvFdmModel, HestonSlvFokkerPlanckFdmParams, HestonSlvLogEntry, HestonSlvMcModel,
};
pub use hybrid_pricers::{
    AnalyticBsmHullWhitePricer, AnalyticH1HwPricer, AnalyticHestonHullWhitePricer,
};
pub use rough_heston_model::RoughHestonModel;
pub use rough_heston_pricer::{AnalyticRoughHestonPricer, RiccatiApproximation};
