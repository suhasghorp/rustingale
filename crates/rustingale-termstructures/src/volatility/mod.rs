//! Volatility term structures, smile sections, and constant surfaces matching
//! `ql/termstructures/voltermstructure.hpp` and `ql/termstructures/volatility/`.

pub mod andreasen_huge;
pub mod black_constant_vol;
pub mod black_vol_term_structure;
pub mod capfloor_optionlet;
pub mod constant_optionlet_vol;
pub mod equityfx_surfaces;
pub mod inflation_stripper;
pub mod inflation_vol;
pub mod local_vol;
pub mod optionlet_vol_structure;
pub mod smile_section;
pub mod smiles;
mod smiles_noarb_sabr;
pub mod swaption;
pub mod vol_term_structure;

pub use andreasen_huge::{
    AndreasenHugeCalibrationOption, AndreasenHugeCalibrationType, AndreasenHugeConfig,
    AndreasenHugeInterpolationType, AndreasenHugeLocalVolAdapter, AndreasenHugeVolatilityAdapter,
    AndreasenHugeVolatilityInterpl,
};
pub use black_constant_vol::BlackConstantVol;
pub use black_vol_term_structure::{
    BlackVarianceTermStructure, BlackVolSmileSection, BlackVolTermStructure,
    BlackVolatilityTermStructure,
};
pub use capfloor_optionlet::{
    AtmCapLegInfo, CapFloorTermVolCurve, CapFloorTermVolSurface, CapFloorTermVolatilityStructure,
    CapletVarianceCurve, ConstantCapFloorTermVol, ConstantCapFloorTermVolatility,
    OptionletAtmRateProvider, OptionletCapProvider, OptionletInfo, OptionletStripper,
    OptionletStripper1, OptionletStripper2, SpreadedOptionletVolatility, StrippedOptionlet,
    StrippedOptionletAdapter, StrippedOptionletBase,
};
pub use constant_optionlet_vol::ConstantOptionletVolatility;
pub use equityfx_surfaces::{
    AtmType, BlackDeltaCalculator, BlackVarianceCurve, BlackVarianceSurface,
    BlackVarianceSurfaceExtrapolation, BlackVolTimeExtrapolation, BlackVolatilitySurfaceDelta,
    BlackVolatilitySurfaceDeltaConfig, DeltaType, ExtendedBlackVarianceSurface,
    ImpliedVolTermStructure, PiecewiseBlackVarianceSurface, SabrVolTermStructure,
    SmileInterpolationMethod,
};
pub use inflation_stripper::{
    InterpolatedYoYCapFloorTermPriceSurface, InterpolatedYoYOptionletStripper,
    InterpolatedYoYOptionletVolatilityCurve, KInterpolatedYoYOptionletVolatilitySurface,
    PiecewiseYoYOptionletVolatilityCurve, YoYCapFloorPricingProvider, YoYCapFloorTermPriceSurface,
    YoYInflationVolatilityTraits, YoYOptionletStripper,
};
pub use inflation_vol::{
    CPIVolatilitySurface, ConstantCPIVolatility, ConstantYoYOptionletVolatility,
    YoYOptionletVolatilitySurface,
};
pub use local_vol::{
    FixedLocalVolSurface, LocalConstantVol, LocalVolCurve, LocalVolSurface, LocalVolTermStructure,
    NoExceptLocalVolSurface,
};
pub use optionlet_vol_structure::OptionletVolatilityStructure;
pub use smile_section::{FlatSmileSection, SmileSection};
pub use smiles::{
    Abcd, AbcdCalibration, AbcdFunction, AbcdInterpolation, AtmAdjustedSmileSection,
    AtmSmileSection, InterpolatedSmileSection, InterpolatedSmileSectionBuilder, KahaleSmileSection,
    SabrInterpolatedSmileSection, SabrSmileSection, SmileSectionUtils, SpreadedSmileSection,
    SviInterpolatedSmileSection, SviInterpolation, SviSmileSection, Zabr, ZabrEvaluation,
    ZabrFullFd, ZabrInterpolatedSmileSection, ZabrInterpolation, ZabrLocalVolatility, ZabrModel,
    ZabrShortMaturityLognormal, ZabrShortMaturityNormal, ZabrSmileEvaluation, ZabrSmileSection,
    abcd_black_volatility, check_svi_parameters, sabr_volatility, shifted_sabr_volatility,
    svi_total_variance, unsafe_sabr_volatility, unsafe_shifted_sabr_volatility,
    validate_sabr_parameters,
};
pub use swaption::{
    ConstantSwaptionVolatility, InterpolatedSwaptionVolatilityCube, SabrCubeModel,
    SabrSwaptionVolatilityCube, SpreadedSwaptionVolatility, SwaptionAtmStrikeProvider,
    SwaptionVolatilityCube, SwaptionVolatilityDiscrete, SwaptionVolatilityMatrix,
    SwaptionVolatilityStructure, XabrCalibrationResult, XabrCubeConfig, XabrCubeModel,
    XabrSwaptionVolatilityCube, ZabrCubeModel, ZabrSwaptionVolatilityCube,
};
pub use vol_term_structure::{VolatilityTermStructure, VolatilityType};
