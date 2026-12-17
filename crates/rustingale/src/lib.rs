//! # Rustingale
//!
//! An idiomatic, thread-safe Rust port of QuantLib C++ (`v1.44`).
//!
//! This top-level facade crate re-exports the layered workspace crates under a
//! unified module hierarchy mirroring QuantLib's domain structure.
//!
//! ## Features
//!
//! - `serde`: Enables `serde::{Serialize, Deserialize}` across workspace domain types.
//!
//! # Examples
//!
//! ```
//! use std::sync::Arc;
//! use rustingale::prelude::*;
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
//! # Ok::<(), QlError>(())
//! ```

pub use rustingale_cashflows as cashflows;
pub use rustingale_core as core;
pub use rustingale_currencies as currencies;
pub use rustingale_engines as engines;
pub use rustingale_experimental as experimental;
pub use rustingale_indexes as indexes;
pub use rustingale_instruments as instruments;
pub use rustingale_math as math;
pub use rustingale_methods as methods;
pub use rustingale_models as models;
pub use rustingale_ore as ore;
pub use rustingale_termstructures as termstructures;
pub use rustingale_time as time;

pub use rustingale_core::{
    BigInteger, BigNatural, CompositeQuote, Compounding, Decimal, DerivedQuote, DiscountFactor,
    Integer, IntervalPrice, IntervalPriceType, MultiCompositeQuote, Natural, OptionType, Position,
    PriceType, Probability, QL_EPSILON, QL_MAX_INTEGER, QL_MAX_REAL, QL_MIN_INTEGER,
    QL_MIN_POSITIVE_REAL, QL_MIN_REAL, QlError, Quote, Rate, Real, Result, Rounding, RoundingType,
    SimpleQuote, Size, Spread, Time, Volatility, close, close_enough, close_enough_n, close_n,
    mid_equivalent, mid_safe,
};

pub use rustingale_time::{
    Asx, BusinessDayConvention, Calendar, CalendarImpl, Date, DateGenerationRule, DateSerialSystem,
    Day, DayCounter, DayCounterImpl, Ecb, Event, Exercise, ExerciseType, Frequency, Imm,
    InterestRate, MakeSchedule, Month, Period, RebatedExercise, Schedule, SerialNumber,
    SimpleEvent, TimeGrid, TimeSeries, TimeUnit, Weekday, Year,
};

pub use rustingale_math::{
    AdaptiveRungeKutta, Array, Bisection, Brent, BrownianBridge, Cubic, CubicInterpolation,
    CumulativeNormalDistribution, ErrorFunction, Extrapolator, FastFourierTransform,
    GaussKronrodAdaptive, GaussLobattoIntegral, GeneralStatistics, IncrementalStatistics,
    Integrator, Interpolation, Interpolation2D, InverseCumulativeNormal, LevenbergMarquardt,
    Linear, LinearInterpolation, LogLinear, Matrix, MersenneTwisterUniformRng, Newton, NewtonSafe,
    NormalDistribution, OptimizationMethod, Problem, Ridder, RiskStatistics, Sample,
    SequenceStatistics, Simplex, SobolRsg, Solver1D, Statistics, Svd, cholesky_decomposition, erf,
    pseudo_sqrt,
};

pub use rustingale_currencies::{
    AUDCurrency, CADCurrency, CHFCurrency, CNYCurrency, ConversionType, Currency, EURCurrency,
    ExchangeRate, ExchangeRateEntry, ExchangeRateManager, ExchangeRateType, GBPCurrency,
    HKDCurrency, INRCurrency, JPYCurrency, Money, MoneySettings, NZDCurrency, SEKCurrency,
    SGDCurrency, USDCurrency,
};

pub use rustingale_termstructures::{
    AndreasenHugeVolatilityAdapter, AndreasenHugeVolatilityInterpl, BlackConstantVol,
    BlackVarianceCurve, BlackVarianceSurface, BlackVolTermStructure, BlackVolTimeExtrapolation,
    BlackVolatilitySurfaceDelta, BootstrapHelper, CapFloorTermVolCurve, CapFloorTermVolSurface,
    CapFloorTermVolatilityStructure, ConstantCapFloorTermVol, ConstantOptionletVolatility,
    ConstantSwaptionVolatility, ConstantYoYOptionletVolatility, DefaultProbabilityHelper,
    DefaultProbabilityTermStructure, DiscountCurve, ExponentialSplinesFitting,
    ExtendedBlackVarianceSurface, FittedBondDiscountCurve, FlatForward, FlatHazardRate,
    ForwardCurve, ForwardRateStructure, ForwardSpreadedTermStructure, GlobalBootstrap,
    ImpliedTermStructure, InflationTermStructure, InterpolatedDefaultDensityCurve,
    InterpolatedDiscountCurve, InterpolatedForwardCurve, InterpolatedHazardRateCurve,
    InterpolatedSmileSection, InterpolatedSurvivalProbabilityCurve,
    InterpolatedSwaptionVolatilityCube, InterpolatedYoYInflationCurve, InterpolatedZeroCurve,
    InterpolatedZeroInflationCurve, IterativeBootstrap, KahaleSmileSection, LocalBootstrap,
    LocalConstantVol, LocalVolSurface, LocalVolTermStructure, MultiplicativePriceSeasonality,
    NelsonSiegelFitting, OptionletStripper1, OptionletStripper2, OptionletVolatilityStructure,
    PiecewiseBlackVarianceSurface, PiecewiseDefaultCurve, PiecewiseForwardSpreadedTermStructure,
    PiecewiseYieldCurve, PiecewiseYoYInflationCurve, PiecewiseZeroInflationCurve,
    PiecewiseZeroSpreadedTermStructure, PillarChoice, SabrSmileSection, SabrSwaptionVolatilityCube,
    Seasonality, SimplePolynomialFitting, SmileSection, StrippedOptionletAdapter, SvenssonFitting,
    SwaptionVolatilityCube, SwaptionVolatilityMatrix, SwaptionVolatilityStructure, TermStructure,
    UltimateForwardTermStructure, VolatilityTermStructure, VolatilityType, YieldTermStructure,
    YoYInflationCurve, YoYInflationTermStructure, YoYOptionletVolatilitySurface, ZabrSmileSection,
    ZabrSwaptionVolatilityCube, ZeroCurve, ZeroInflationCurve, ZeroInflationTermStructure,
    bachelier_black_formula, black_formula,
};

pub use rustingale_indexes::{
    BMAIndex, Cpi, CpiInterpolationType, Eonia, EquityIndex, Estr, Euribor, Euribor1M, Euribor1Y,
    Euribor3M, Euribor6M, FedFunds, FixingHistory, GBPLibor, IborIndex, Index, InflationIndex,
    InterestRateIndex, OvernightIndex, OvernightIndexedSwapIndex, RateAveragingType, Region, Saron,
    Sofr, Sonia, SwapIndex, Tonar, USDLibor, YoYInflationIndex, ZeroInflationIndex,
};

pub use rustingale_cashflows::{
    AmortizingPayment, AverageBMACoupon, BachelierYoYInflationCouponPricer, BlackIborCouponPricer,
    BlackYoYInflationCouponPricer, CPICoupon, CPILeg, CappedFlooredCoupon, CappedFlooredIborCoupon,
    CappedFlooredOvernightIndexedCoupon, CappedFlooredYoYInflationCoupon, CashFlow, CashFlows,
    CmsCoupon, Coupon, DigitalCoupon, DigitalIborCoupon, DigitalIborLeg, DigitalReplication,
    DurationType, EquityCashFlow, EquityCashFlowPricer, EquityQuantoCashFlowPricer,
    FixedRateCoupon, FixedRateLeg, FloatingRateCoupon, FloatingRateCouponPricer, IborCoupon,
    IborCouponSettings, IborLeg, InflationCoupon, InflationCouponPricer, Leg, MultipleResetsCoupon,
    MultipleResetsLeg, OvernightIndexedCoupon, OvernightLeg, Redemption, ReplicationType,
    SimpleCashFlow, StubIborCoupon, UnitDisplacedBlackYoYInflationCouponPricer, YoYInflationCoupon,
    YoYInflationLeg, ZeroInflationCashFlow, set_coupon_pricer, set_equity_cashflow_pricer,
    set_inflation_coupon_pricer,
};

pub use rustingale_engines::{
    AnalyticEuropeanEngine, BMASwapRateHelper, CdsHelperTerms, DepositRateHelper,
    DiscountingBondEngine, DiscountingSwapEngine, FraRateHelper, FuturesRateHelper,
    FxSwapRateHelper, OisRateHelper, SpreadCdsHelper, SwapRateHelper, UpfrontCdsHelper,
};
pub use rustingale_instruments::{
    BarrierOption, Bond, CdsPricingModel, FixedRateBond, Instrument, OptionResults, PricingEngine,
    ProtectionSide, Swap, VanillaOption, VanillaSwap,
};

/// Commonly used types and traits for pricing financial instruments with Rustingale.
pub mod prelude {
    pub use crate::{
        AnalyticEuropeanEngine, BarrierOption, BlackConstantVol, Bond, BusinessDayConvention,
        CashFlows, Compounding, Currency, Date, DayCounter, DiscountingBondEngine,
        DiscountingSwapEngine, Exercise, FixedRateBond, FlatForward, Frequency, Instrument,
        MakeSchedule, Month, OptionResults, OptionType, Period, PricingEngine, QlError, Quote,
        Real, Result, Schedule, SimpleQuote, Swap, VanillaOption, VanillaSwap, YieldTermStructure,
    };
    pub use rustingale_core::PlainVanillaPayoff;
    pub use rustingale_models::processes::{
        BlackScholesMertonProcess, GeneralizedBlackScholesProcess,
    };
    pub use rustingale_time::calendars::NullCalendar;
    pub use rustingale_time::daycounters::Actual365Fixed;
}
