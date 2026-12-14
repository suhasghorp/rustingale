//! Pricing engines and closed-form calculators, ported from QuantLib's
//! `ql/pricingengines`.
//!
//! Instruments are immutable data; an engine computes results on demand from an
//! instrument and market data, with no caching or observer notification.
//!
//! # Examples
//!
//! ```
//! use std::sync::Arc;
//! use rustingale_core::{OptionType, PlainVanillaPayoff, SimpleQuote};
//! use rustingale_engines::AnalyticEuropeanEngine;
//! use rustingale_instruments::{PricingEngine, VanillaOption};
//! use rustingale_models::processes::GeneralizedBlackScholesProcess;
//! use rustingale_termstructures::{BlackConstantVol, FlatForward};
//! use rustingale_time::{
//!     Date, DayCounter, Exercise, Month, calendars::NullCalendar, daycounters::Actual365Fixed,
//! };
//!
//! let ref_date = Date::new(15, Month::January, 2025)?;
//! let expiry = Date::new(15, Month::January, 2026)?;
//! let dc = DayCounter::new(Actual365Fixed::new());
//! let spot = Arc::new(SimpleQuote::new(100.0));
//! let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.05, dc.clone())?);
//! let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.0, dc.clone())?);
//! let vol = Arc::new(BlackConstantVol::new(ref_date, NullCalendar::new().into(), 0.20, dc));
//! let process = Arc::new(GeneralizedBlackScholesProcess::new(spot, q_ts, r_ts, vol));
//! let option = VanillaOption::new(
//!     PlainVanillaPayoff::new(OptionType::Call, 100.0),
//!     Exercise::european(expiry),
//! );
//! let results = AnalyticEuropeanEngine::new(process).calculate(&option)?;
//! assert!(results.value > 0.0);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod american_payoff;
pub mod asian;
pub mod bachelier_calculator;
pub mod barrier;
pub mod basket;
pub mod black_calculator;
pub mod black_scholes_calculator;
pub mod bond;
pub mod capfloor;
pub mod cliquet;
pub mod cms;
pub mod credit;
pub mod exotic;
pub mod forward;
pub mod futures;
pub mod historical_forward_rates;
pub mod inflation;
mod lattice_steps;
pub mod lookback;
mod lsm;
pub mod mc_simulation;
pub mod multi_asset_simulation;
pub mod quanto;
pub mod quotes;
pub mod ratehelpers;
pub mod swap;
pub mod swaption;
pub mod vanilla;

pub use american_payoff::{AmericanPayoffAtExpiry, AmericanPayoffAtHit};
pub use asian::{
    AnalyticContinuousGeometricAveragePriceAsianEngine,
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
    AnalyticDiscreteGeometricAverageStrikeAsianEngine, ChoiAsianEngine,
    ContinuousArithmeticAsianLevyEngine, FdBlackScholesAsianEngine, McDiscreteArithmeticAPEngine,
    McDiscreteArithmeticAPHestonEngine, McDiscreteArithmeticASEngine, McDiscreteGeometricAPEngine,
    McDiscreteGeometricAPHestonEngine, TurnbullWakemanAsianEngine,
};
pub use bachelier_calculator::BachelierCalculator;
pub use barrier::{
    AnalyticBarrierEngine, AnalyticBinaryBarrierEngine, AnalyticDoubleBarrierBinaryEngine,
    AnalyticDoubleBarrierEngine, AnalyticPartialTimeBarrierOptionEngine, AnalyticSoftBarrierEngine,
    AnalyticTwoAssetBarrierEngine, BarrierDiscretization, BinomialBarrierEngine,
    FdBlackScholesBarrierEngine, FdBlackScholesRebateEngine, FdHestonBarrierEngine,
    FdHestonDoubleBarrierEngine, FdHestonRebateEngine, McBarrierEngine, barrier_implied_volatility,
    barrier_implied_volatility_with_dividends, double_barrier_implied_volatility,
    soft_barrier_implied_volatility,
};
pub use basket::{
    BjerksundStenslandSpreadEngine, ChoiBasketEngine, DengLiZhouBasketEngine,
    Fd2dBlackScholesVanillaEngine, FdndimBlackScholesVanillaEngine, GaussianCopulaSpreadEngine,
    KirkEngine, McAmericanBasketEngine, McEuropeanBasketEngine, OperatorSplittingSpreadEngine,
    PearsonSpreadEngine, SingleFactorBsmBasketEngine, SplittingOrder, StulzEngine,
    SumExponentialsRootSolver, SumExponentialsStrategy,
};
pub use black_calculator::BlackCalculator;
pub use black_scholes_calculator::BlackScholesCalculator;
pub use bond::{
    BinomialConvertibleEngine, DiscountingBondEngine, DiscretizedConvertible, RendistatoCalculator,
    RendistatoEquivalentSwapLengthQuote, RendistatoEquivalentSwapSpreadQuote, RendistatoSwap,
    RiskyBondEngine, TsiveriotisFernandesLattice,
};
pub use capfloor::{
    AnalyticCapFloorEngine, BachelierCapFloorEngine, BlackCapFloorEngine,
    CapFloorImpliedVolatility, CapFloorPricerEngine, DiscretizedCapFloor, Gaussian1dCapFloorEngine,
    MakeCapFloor, MakeYoYInflationCapFloor, McHullWhiteCapFloorEngine, TreeCapFloorEngine,
    cap_floor_implied_volatility,
};
pub use cliquet::{AnalyticCliquetEngine, AnalyticPerformanceEngine, McPerformanceEngine};
pub use cms::{CmsCalibrationResult, CmsCalibrationType, CmsMarket, CmsMarketCalibration};
pub use credit::{
    AccrualBias, ForwardsInCouponPeriod, IntegralCdsEngine, IsdaCdsEngine, MidPointCdsEngine,
    NumericalFix, conventional_spread, implied_hazard_rate,
};
pub use exotic::{
    AnalyticAmericanMargrabeEngine, AnalyticComplexChooserEngine, AnalyticCompoundOptionEngine,
    AnalyticEuropeanMargrabeEngine, AnalyticHolderExtensibleOptionEngine,
    AnalyticSimpleChooserEngine, AnalyticTwoAssetCorrelationEngine,
    AnalyticWriterExtensibleOptionEngine,
};
pub use forward::{
    DiscountingFxForwardEngine, ForwardPerformanceVanillaEngine, ForwardVanillaEngine,
    McForwardEuropeanBsEngine, McForwardEuropeanHestonEngine, McVarianceSwapEngine,
    ReplicatingVarianceSwapEngine,
};
pub use futures::{DiscountingPerpetualFuturesEngine, FundingInterpolation};
pub use inflation::{
    YoYInflationCapFloorEngine, YoYOptionletFormula, price_yoy_inflation_cap_floor,
};
pub use lookback::{
    AnalyticContinuousFixedLookbackEngine, AnalyticContinuousFloatingLookbackEngine,
    AnalyticContinuousPartialFixedLookbackEngine, AnalyticContinuousPartialFloatingLookbackEngine,
    McLookbackEngine,
};
pub use mc_simulation::{McAccuracy, McTimeSteps, mc_value};
pub use multi_asset_simulation::MultiAssetSimulation;
pub use quanto::QuantoEngine;
pub use quotes::{ForwardSwapQuote, FuturesConvAdjustmentQuote};
pub use ratehelpers::{
    BMASwapRateHelper, CdsHelperTerms, DepositRateHelper, FraHelperOptions, FraRateHelper,
    FraStart, FuturesRateHelper, FxSwapRateHelper, FxSwapTenor, MultipleResetsSwapRateHelper,
    OisRateHelper, OisRateHelperTerms, OisSchedule, OvernightIndexFutureRateHelper,
    SpreadCdsHelper, SwapDates, SwapRateHelper, SwapRateHelperTerms, UpfrontCdsHelper,
    YearOnYearInflationSwapHelper, ZeroCouponInflationSwapHelper, bond_helper, bond_schedule,
    cpi_bond_helper, fixed_rate_bond_helper,
};
pub use swap::{
    CounterpartyAdjSwapEngine, CounterpartyAdjSwapResults,
    DiscountingConstNotionalCrossCurrencySwapEngine, DiscountingSwapEngine, MakeCms,
    MakeMultipleResetsSwap, MakeOis, MakeVanillaSwap, MultipleResetsSwapEngine,
    OvernightIndexedSwapEngine, SwaptionEngine, VanillaSwapEngine, underlying_swap,
    underlying_swap_engine,
};
pub use swaption::{
    BachelierSwaptionEngine, BasketGeneratingEngine, BlackSwaptionEngine, CalibrationBasketType,
    CashAnnuityModel, FdG2SwaptionEngine, FdHullWhiteSwaptionEngine, G2SwaptionEngine,
    Gaussian1dExoticSettings, Gaussian1dFloatFloatSwaptionEngine,
    Gaussian1dJamshidianSwaptionEngine, Gaussian1dNonstandardSwaptionEngine,
    Gaussian1dSmileSection, Gaussian1dSwaptionEngine, Gaussian1dSwaptionVolatility,
    JamshidianSwaptionEngine, MakeSwaption, SwaptionImpliedVolatility, SwaptionPricerEngine,
    TreeSwaptionEngine, swaption_implied_volatility,
};
pub use vanilla::{
    AnalyticBlackVasicekEngine, AnalyticBsmHullWhiteEngine, AnalyticCevEngine,
    AnalyticDigitalAmericanEngine, AnalyticDividendEuropeanEngine, AnalyticEuropeanEngine,
    AnalyticGjrGarchEngine, AnalyticH1HwEngine, AnalyticHestonEngine,
    AnalyticHestonHullWhiteEngine, AnalyticPdfHestonEngine, AnalyticPtdHestonEngine,
    AnalyticRoughHestonEngine, BaroneAdesiWhaleyApproximationEngine, BatesDetJumpEngine,
    BatesDoubleExpDetJumpEngine, BatesDoubleExpEngine, BatesEngine, BinomialTreeType,
    BinomialVanillaEngine, BjerksundStenslandApproximationEngine, CashDividendEuropeanEngine,
    CashDividendModel, CevCalculator, CosHestonEngine, EuropeanPricerEngine,
    ExponentialFittingHestonEngine, FdBatesVanillaEngine, FdBlackScholesShoutEngine,
    FdBlackScholesVanillaEngine, FdCevVanillaEngine, FdCirVanillaEngine,
    FdHestonHullWhiteVanillaEngine, FdHestonVanillaEngine, FdSabrVanillaEngine,
    FdSimpleBsSwingEngine, HestonExpansionEngine, IntegralEngine, JuQuadraticApproximationEngine,
    JumpDiffusionEngine, McAmericanEngine, McDigitalEngine, McEuropeanEngine,
    McEuropeanGjrGarchEngine, McEuropeanHestonEngine, McHestonHullWhiteEngine, QdFpAmericanEngine,
    QdFpFixedPointEquation, QdFpIterationScheme, QdPlusAmericanEngine, QdPlusBoundary,
    QdPlusSolverType, StochasticVolatilityProcess, black_scholes_theta,
    qd_gauss_lobatto_integrator, vanilla_implied_volatility,
    vanilla_implied_volatility_with_dividends,
};
