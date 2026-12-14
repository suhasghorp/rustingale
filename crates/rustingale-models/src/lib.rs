//! Stochastic processes, model calibration, short-rate models, stochastic-volatility
//! equity models, realized/GARCH volatility estimators, and LIBOR market models
//! for Rustingale (`ql/processes/`, `ql/models/`).
//!
//! # Examples
//!
//! ```
//! use std::sync::Arc;
//! use rustingale_core::SimpleQuote;
//! use rustingale_models::HestonModel;
//! use rustingale_models::processes::HestonProcess;
//! use rustingale_termstructures::FlatForward;
//! use rustingale_time::{Date, DayCounter, Month, daycounters::Actual365Fixed};
//!
//! let ref_date = Date::new(15, Month::January, 2025)?;
//! let dc = DayCounter::new(Actual365Fixed::new());
//! let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone())?);
//! let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.01, dc)?);
//! let spot = Arc::new(SimpleQuote::new(100.0));
//! let process = Arc::new(HestonProcess::new(r_ts, q_ts, spot, 0.04, 1.5, 0.04, 0.3, -0.6));
//! let model = HestonModel::new(process)?;
//! assert!((model.v0() - 0.04).abs() < 1e-12);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod calibration;
pub mod equity;
pub mod finitedifferences;
pub mod marketmodels;
pub mod processes;
pub mod rnd;
pub mod shortrate;
pub mod volatility;

pub use calibration::{
    AffineModel, BlackCalibrationHelper, CalibratedModel, CalibratedModelBase,
    CalibrationErrorType, CalibrationHelper, CalibrationResult, ConstantParameter, G2FittingImpl,
    G2FittingParameter, NullParameter, Parameter, ParameterImpl, PiecewiseConstantParameter,
    PrivateConstraint, ShortRateModel, TermStructureConsistentModel, TermStructureFittingImpl,
    TermStructureFittingParameter, calibrate_model, evaluate_calibration_value,
};
pub use equity::{
    AnalyticBatesDetJumpPricer, AnalyticBatesDoubleExpDetJumpPricer, AnalyticBatesDoubleExpPricer,
    AnalyticBatesPricer, AnalyticBsmHullWhitePricer, AnalyticGjrGarchPricer, AnalyticH1HwPricer,
    AnalyticHestonHullWhitePricer, AnalyticHestonPricer, AnalyticPtdHestonPricer,
    AnalyticRoughHestonPricer, BatesDetJumpModel, BatesDoubleExpDetJumpModel, BatesDoubleExpModel,
    BatesModel, ComplexLogFormula, CosHestonPricer, FdmHestonFwdOp, FdmHestonGreensAlgorithm,
    FdmHestonGreensFct, FdmMesherIntegral, FdmSquareRootFwdOp, FdmSquareRootTransform,
    FourierIntegration, GjrGarchModel, GjrGarchVolatilityConstraint, HestonBlackVolSurface,
    HestonFellerConstraint, HestonModel, HestonModelHelper, HestonOptionPricer, HestonSlvFdmModel,
    HestonSlvFokkerPlanckFdmParams, HestonSlvLogEntry, HestonSlvMcModel,
    PiecewiseTimeDependentHestonModel, RiccatiApproximation, RoughHestonModel,
    andersen_piterbarg_integration_limit, heston_chf, heston_ln_chf, ptd_heston_chf,
};
pub use finitedifferences::{
    FdmBlackScholesMesherParams, FdmBlackScholesOp, FdmHestonOp, fdm_black_scholes_mesher,
};
pub use marketmodels::{
    BrownianGenerator, BrownianGeneratorFactory, Burley2020SobolBrownianGenerator,
    Burley2020SobolBrownianGeneratorFactory, MtBrownianGenerator, MtBrownianGeneratorFactory,
    SobolBrownianGenerator, SobolBrownianGeneratorFactory, SobolBrownianOrdering,
};
pub use rnd::{
    BsmRndCalculator, CevRndCalculator, FdmLocalVolFwdOp, GbsmRndCalculator, HestonRndCalculator,
    InvCdfHelper, LocalVolRndCalculator, RiskNeutralDensityCalculator, SmileSectionRndCalculator,
    SquareRootProcessRndCalculator,
};
pub use shortrate::{
    AnalyticCapFloorPricer, BlackKarasinski, BlackKarasinskiDynamics, CapArguments, CapHelper,
    CapPricer, CirDynamics, CirVolatilityConstraint, CouponAdjustment, CoxIngersollRoss,
    CustomSmileFactory, CustomSmileSection, DiscretizedSwap, ExerciseProbabilities,
    ExerciseProbabilityKind, ExtendedCirDynamics, ExtendedCirFittingImpl,
    ExtendedCirFittingParameter, ExtendedCoxIngersollRoss, G2, G2Dynamics, G2SwaptionPricer,
    Gaussian1dCapFloorPricer, Gaussian1dDiscounting, Gaussian1dIntegration,
    Gaussian1dJamshidianSwaptionPricer, Gaussian1dModel, Gaussian1dRollback,
    Gaussian1dSwaptionPricer, Gsr, HullWhite, HullWhiteDynamics, HullWhiteFittingImpl,
    HullWhiteFittingParameter, JamshidianSwaptionPricer, MarkovFunctional,
    MarkovFunctionalAdjustments, MarkovFunctionalOutputs, MarkovFunctionalSettings,
    OneFactorAffineModel, OneFactorModel, OneFactorShortRateDynamics, OneFactorShortRateTree,
    OneFactorShortRateTreeModel, SnappedSwaption, SwapEnd, SwapType, SwaptionArguments,
    SwaptionExpiry, SwaptionHelper, SwaptionHelperIndex, SwaptionHelperTerms, SwaptionPricer,
    TwoFactorModel, TwoFactorShortRateDynamics, TwoFactorShortRateTree,
    TwoFactorShortRateTreeModel, Vasicek, VasicekDynamics, gaussian_polynomial_integral,
    gaussian_shifted_polynomial_integral, integrate_gaussian_cubic_payoff,
};
pub use volatility::{
    ConstantEstimator, Garch11, Garch11Mode, GarmanKlassOpenClose, GarmanKlassPoint,
    GarmanKlassSigma1, GarmanKlassSigma3, GarmanKlassSigma4, GarmanKlassSigma5, GarmanKlassSigma6,
    GarmanKlassSimpleSigma, LocalVolatilityEstimator, ParkinsonSigma, SimpleLocalEstimator,
    VolatilityCompositor,
};
