//! Term structures (yield, volatility, and inflation curves) and Black pricing formulas
//! for Rustingale.
//!
//! # Examples
//!
//! ```
//! use rustingale_core::Compounding;
//! use rustingale_termstructures::{FlatForward, YieldTermStructure};
//! use rustingale_time::{Date, DayCounter, Month, daycounters::Actual365Fixed};
//!
//! let ref_date = Date::new(15, Month::January, 2025)?;
//! let dc = DayCounter::new(Actual365Fixed::new());
//! let curve = FlatForward::continuous(ref_date, 0.05, dc)?;
//! let df = curve.discount_time(2.0, false)?;
//! assert!((df - (-0.10_f64).exp()).abs() < 1e-12);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod black_formula;
pub mod bootstrap;
pub mod credit;
pub mod inflation;
mod interpolated_curve;
pub mod quotes;
pub mod termstructure;
pub mod volatility;
pub mod yields;

pub use black_formula::{
    bachelier_black_formula, bachelier_black_formula_asset_itm_probability,
    bachelier_black_formula_forward_derivative, bachelier_black_formula_implied_vol,
    bachelier_black_formula_implied_vol_choi, bachelier_black_formula_std_dev_derivative,
    black_formula, black_formula_asset_itm_probability, black_formula_cash_itm_probability,
    black_formula_forward_derivative, black_formula_implied_std_dev,
    black_formula_implied_std_dev_approximation, black_formula_implied_std_dev_approximation_rs,
    black_formula_implied_std_dev_chambers, black_formula_implied_std_dev_li_rs,
    black_formula_std_dev_derivative, black_formula_std_dev_second_derivative,
    black_formula_vol_derivative,
};
pub use bootstrap::{
    AdditionalBootstrapVariables, AdditionalDatesFn, AdditionalPenaltiesFn, BootstrapHelper,
    BootstrapQuote, BootstrapTraits, BootstrappableCurve, GlobalBootstrap, InitialGuessFn,
    IterativeBootstrap, LocalBootstrap, MultiCurveBootstrap, MultiCurveBootstrapContributor,
    PillarChoice, PreparedGlobalState, SimpleQuoteVariables, read_quote_value,
    sort_helpers_by_pillar,
};
pub use credit::{
    CreditBootstrapSolver, CreditBootstrapTrait, CreditInterpolatorKind, DefaultDensityCurve,
    DefaultDensityStructure, DefaultDensityTraits, DefaultProbabilityHelper,
    DefaultProbabilityTermStructure, FlatHazardRate, HazardRateCurve, HazardRateStructure,
    HazardRateTraits, InterpolatedDefaultDensityCurve, InterpolatedHazardRateCurve,
    InterpolatedSurvivalProbabilityCurve, PiecewiseDefaultCurve, SurvivalProbabilityCurve,
    SurvivalProbabilityStructure, SurvivalProbabilityTraits,
    default_density_survival_probability_impl, hazard_rate_default_density_impl,
    hazard_rate_survival_probability_impl, survival_probability_default_density_impl,
};
pub use inflation::{
    FlatYoYInflationCurve, FlatZeroInflationCurve, InflationTermStructure,
    InterpolatedYoYInflationCurve, InterpolatedZeroInflationCurve, KerkhofSeasonality,
    MultiplicativePriceSeasonality, PiecewiseYoYInflationCurve, PiecewiseZeroInflationCurve,
    Seasonality, YoYInflationCurve, YoYInflationTermStructure, YoYInflationTraits,
    ZeroInflationCurve, ZeroInflationTermStructure, ZeroInflationTraits, inflation_period,
    inflation_year_fraction,
};
pub use quotes::{EurodollarFuturesImpliedStdDevQuote, ImpliedStdDevQuote};
pub use termstructure::{TermStructure, TermStructureHeader, date_from_time};
pub use volatility::{
    Abcd, AbcdCalibration, AbcdFunction, AbcdInterpolation, AndreasenHugeCalibrationOption,
    AndreasenHugeCalibrationType, AndreasenHugeConfig, AndreasenHugeInterpolationType,
    AndreasenHugeLocalVolAdapter, AndreasenHugeVolatilityAdapter, AndreasenHugeVolatilityInterpl,
    AtmAdjustedSmileSection, AtmSmileSection, AtmType, BlackConstantVol, BlackDeltaCalculator,
    BlackVarianceCurve, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVarianceTermStructure, BlackVolSmileSection, BlackVolTermStructure,
    BlackVolTimeExtrapolation, BlackVolatilitySurfaceDelta, BlackVolatilitySurfaceDeltaConfig,
    BlackVolatilityTermStructure, CPIVolatilitySurface, CapFloorTermVolCurve,
    CapFloorTermVolSurface, CapFloorTermVolatilityStructure, CapletVarianceCurve,
    ConstantCPIVolatility, ConstantCapFloorTermVol, ConstantCapFloorTermVolatility,
    ConstantOptionletVolatility, ConstantSwaptionVolatility, ConstantYoYOptionletVolatility,
    DeltaType, ExtendedBlackVarianceSurface, FixedLocalVolSurface, FlatSmileSection,
    ImpliedVolTermStructure, InterpolatedSmileSection, InterpolatedSmileSectionBuilder,
    InterpolatedSwaptionVolatilityCube, InterpolatedYoYCapFloorTermPriceSurface,
    InterpolatedYoYOptionletStripper, InterpolatedYoYOptionletVolatilityCurve,
    KInterpolatedYoYOptionletVolatilitySurface, KahaleSmileSection, LocalConstantVol,
    LocalVolCurve, LocalVolSurface, LocalVolTermStructure, NoExceptLocalVolSurface,
    OptionletAtmRateProvider, OptionletCapProvider, OptionletInfo, OptionletStripper,
    OptionletStripper1, OptionletStripper2, OptionletVolatilityStructure,
    PiecewiseBlackVarianceSurface, PiecewiseYoYOptionletVolatilityCurve, SabrCubeModel,
    SabrInterpolatedSmileSection, SabrSmileSection, SabrSwaptionVolatilityCube,
    SabrVolTermStructure, SmileInterpolationMethod, SmileSection, SmileSectionUtils,
    SpreadedOptionletVolatility, SpreadedSmileSection, SpreadedSwaptionVolatility,
    StrippedOptionlet, StrippedOptionletAdapter, StrippedOptionletBase,
    SviInterpolatedSmileSection, SviInterpolation, SviSmileSection, SwaptionAtmStrikeProvider,
    SwaptionVolatilityCube, SwaptionVolatilityDiscrete, SwaptionVolatilityMatrix,
    SwaptionVolatilityStructure, VolatilityTermStructure, VolatilityType, XabrCalibrationResult,
    XabrCubeConfig, XabrCubeModel, XabrSwaptionVolatilityCube, YoYCapFloorPricingProvider,
    YoYCapFloorTermPriceSurface, YoYInflationVolatilityTraits, YoYOptionletStripper,
    YoYOptionletVolatilitySurface, Zabr, ZabrCubeModel, ZabrEvaluation, ZabrFullFd,
    ZabrInterpolatedSmileSection, ZabrInterpolation, ZabrLocalVolatility, ZabrModel,
    ZabrShortMaturityLognormal, ZabrShortMaturityNormal, ZabrSmileEvaluation, ZabrSmileSection,
    ZabrSwaptionVolatilityCube, abcd_black_volatility, check_svi_parameters, sabr_volatility,
    shifted_sabr_volatility, svi_total_variance, unsafe_sabr_volatility,
    unsafe_shifted_sabr_volatility, validate_sabr_parameters,
};
pub use yields::{
    BondCashFlow, BondCashFlowSchedule, BondFittingConfig, BondFittingMethod, BondHelper,
    BondPriceType, CompositeZeroYieldStructure, CubicBSplinesFitting, DiscountCurve,
    DiscountTraits, ExponentialSplinesFitting, FitResults, FittedBondConfig,
    FittedBondDiscountCurve, FittedBondHelper, FlatForward, ForwardCurve, ForwardRateStructure,
    ForwardRateTraits, ForwardSpreadedTermStructure, ImpliedTermStructure,
    InterpolatedDiscountCurve, InterpolatedForwardCurve,
    InterpolatedPiecewiseForwardSpreadedTermStructure,
    InterpolatedPiecewiseZeroSpreadedTermStructure, InterpolatedSimpleZeroCurve,
    InterpolatedSpreadDiscountCurve, InterpolatedZeroCurve, MultiCurve, MultiCurveBootstrappedSpec,
    NaturalCubicFitting, NelsonSiegelFitting, PiecewiseForwardSpreadedTermStructure,
    PiecewiseSpreadYieldCurve, PiecewiseYieldCurve, PiecewiseZeroSpreadedTermStructure,
    RelinkableYieldTermStructure, SimplePolynomialFitting, SimpleZeroCurve, SimpleZeroYieldTraits,
    SpreadDiscountCurve, SpreadFittingMethod, SvenssonFitting, UltimateForwardTermStructure,
    YieldBootstrapSolver, YieldBootstrapTrait, YieldInterpolatorKind, YieldTermStructure,
    ZeroCurve, ZeroSpreadedTermStructure, ZeroYieldStructure, ZeroYieldTraits,
    forward_rate_zero_yield_impl,
};
