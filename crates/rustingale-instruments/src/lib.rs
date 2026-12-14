//! Financial instruments, ported from QuantLib's `ql/instruments`.
//!
//! An instrument here is immutable data (payoff, exercise, …). It does not own a
//! pricing engine and caches nothing: a [`PricingEngine`] computes its results on
//! demand from the instrument and the market data the engine holds. To reprice
//! after a market move, build an engine on the new market data and call it again.
//!
//! # Examples
//!
//! ```
//! use rustingale_core::{OptionType, PlainVanillaPayoff};
//! use rustingale_instruments::{BarrierOption, BarrierType, Instrument};
//! use rustingale_time::{Date, Exercise, Month};
//!
//! let eval_date = Date::new(15, Month::January, 2025)?;
//! let expiry = Date::new(15, Month::January, 2026)?;
//! let payoff = PlainVanillaPayoff::new(OptionType::Call, 100.0);
//! let opt = BarrierOption::try_new(
//!     BarrierType::DownOut,
//!     85.0,
//!     0.0,
//!     payoff,
//!     Exercise::european(expiry),
//! )?;
//! assert!(!opt.is_expired(eval_date)?);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod asian_option;
pub mod asset_swap;
pub mod barrier_option;
pub mod basket_option;
pub mod bma_swap;
pub mod bond_forward;
pub mod bonds;
pub mod cap_floor;
pub mod chooser_option;
pub mod cliquet_option;
pub mod composite_instrument;
pub mod compound_option;
pub mod cpi_cap_floor;
pub mod cpi_swap;
pub mod credit_default_swap;
pub mod cross_currency_swap;
pub mod double_barrier_option;
pub mod equity_total_return_swap;
pub mod exotic_swaption;
pub mod float_float_swap;
pub mod floating_leg;
pub mod forward_rate_agreement;
pub mod forward_vanilla_option;
pub mod futures;
pub mod fx_forward;
pub mod holder_extensible_option;
pub mod implied_volatility;
pub mod instrument;
pub mod lookback_option;
pub mod margrabe_option;
pub mod multiple_resets_swap;
pub mod nonstandard_swap;
pub mod option_results;
pub mod overnight_index_future;
pub mod overnight_indexed_swap;
pub mod partial_time_barrier_option;
pub mod perpetual_futures;
pub mod pricing_engine;
pub mod quanto_option_results;
pub mod soft_barrier_option;
pub mod sticky_ratchet;
pub mod stock;
pub mod storage_option;
pub mod swap;
pub mod swaption;
pub mod swing_option;
pub mod two_asset_barrier_option;
pub mod two_asset_correlation_option;
pub mod vanilla_option;
pub mod variance_swap;
pub mod writer_extensible_option;
pub mod year_on_year_inflation_swap;
pub mod yoy_inflation_cap_floor;
pub mod zero_coupon_inflation_swap;
pub mod zero_coupon_swap;

pub use asian_option::{
    AverageType, ContinuousAveragingAsianOption, DiscreteAveraging, DiscreteAveragingAsianOption,
};
pub use asset_swap::{AssetSwap, AssetSwapIndex, AssetSwapTerms};
pub use barrier_option::{BarrierOption, BarrierType};
pub use basket_option::{BasketOption, BasketPayoff, BasketType};
pub use bma_swap::{BMASwap, BMASwapTerms};
pub use bond_forward::{BondForward, BondForwardResults};
pub use bonds::{
    AmortizingCmsRateBond, AmortizingCmsRateBondTerms, AmortizingFixedRateBond,
    AmortizingFixedRateBondTerms, AmortizingFloatingRateBond, AmortizingFloatingRateBondTerms,
    Bond, BondFunctions, BondPrice, BondPriceType, BondResults, Btp, CPIBond, CPIBondTerms,
    Callability, CallabilityType, Ccteu, CmsRateBond, CmsRateBondTerms, ConvertibleBond,
    ConvertibleBondArguments, ConvertibleBondTerms, ExCoupon, FixedRateBond, FixedRateBondTerms,
    FloatingRateBond, FloatingRateBondTerms, RendistatoBasket, RendistatoBond, YieldSolverOptions,
    ZeroCouponBond, placeholder_start_date, sinking_notionals, sinking_schedule,
};
pub use cap_floor::{CapFloor, CapFloorResults, CapFloorType, Optionlet};
pub use chooser_option::{ComplexChooserOption, SimpleChooserOption};
pub use cliquet_option::CliquetOption;
pub use composite_instrument::CompositeInstrument;
pub use compound_option::CompoundOption;
pub use cpi_cap_floor::{CPICapFloor, CPICapFloorTerms};
pub use cpi_swap::{CPISwap, CPISwapTerms};
pub use credit_default_swap::{
    CdsPricingModel, Claim, CreditDefaultSwap, CreditDefaultSwapBuilder, CreditDefaultSwapResults,
    FaceValueAccrualClaim, FaceValueClaim, MakeCreditDefaultSwap, ProtectionSide,
};
pub use cross_currency_swap::{
    ConstNotionalCrossCurrencyBasisSwap, ConstNotionalCrossCurrencyFixedVsFloatingSwap,
    ConstNotionalCrossCurrencySwap, CrossCurrencyFixedLegTerms,
    CrossCurrencyFixedVsFloatingLegTerms, CrossCurrencyFloatingLegTerms, CrossCurrencySwap,
    CrossCurrencySwapResults, add_notional_exchanges,
};
pub use double_barrier_option::{DoubleBarrierOption, DoubleBarrierType};
pub use equity_total_return_swap::{
    EquityTotalReturnSwap, EquityTotalReturnSwapBuilder, TotalReturnInterestIndex,
};
pub use exotic_swaption::{
    FloatFloatSwaption, FloatFloatSwaptionResults, NonstandardSwaption, NonstandardSwaptionResults,
    SwaptionExercise, SwaptionOn,
};
pub use float_float_swap::{
    FloatFloatFlow, FloatFloatFlowKind, FloatFloatLegTerms, FloatFloatSwap, FloatingIndex,
};
pub use floating_leg::{FloatingLegIndex, FloatingLegSpec, OvernightConventions};
pub use forward_rate_agreement::ForwardRateAgreement;
pub use forward_vanilla_option::ForwardVanillaOption;
pub use futures::FuturesType;
pub use fx_forward::{FxForward, FxForwardResults};
pub use holder_extensible_option::HolderExtensibleOption;
pub use implied_volatility::implied_volatility;
pub use instrument::{EnginePriced, Instrument, InstrumentResults, OneAssetOption, Priced};
pub use lookback_option::{
    ContinuousFixedLookbackOption, ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption, ContinuousPartialFloatingLookbackOption,
};
pub use margrabe_option::{MargrabeOption, MargrabeOptionResults};
pub use multiple_resets_swap::{MultipleResetsSwap, MultipleResetsSwapTerms};
pub use nonstandard_swap::{NonstandardSwap, NonstandardSwapArguments, NonstandardSwapTerms};
pub use option_results::OptionResults;
pub use overnight_index_future::OvernightIndexFuture;
pub use overnight_indexed_swap::{OvernightIndexedSwap, OvernightIndexedSwapTerms};
pub use partial_time_barrier_option::{PartialBarrierRange, PartialTimeBarrierOption};
pub use perpetual_futures::{
    PerpetualFutures, PerpetualFuturesFundingType, PerpetualFuturesPayoffType,
    PerpetualFuturesResults,
};
pub use pricing_engine::PricingEngine;
pub use quanto_option_results::QuantoOptionResults;
pub use soft_barrier_option::SoftBarrierOption;
pub use sticky_ratchet::{GearedRate, StickyRatchetBounds, StickyRatchetPayoff};
pub use stock::Stock;
pub use storage_option::VanillaStorageOption;
pub use swap::{
    FixedVsFloatingSwap, FixedVsFloatingTerms, Swap, SwapResults, SwapType, VanillaSwap,
    VanillaSwapTerms,
};
pub use swaption::{
    SettlementMethod, SettlementType, Swaption, SwaptionPriceType, SwaptionResults,
    SwaptionUnderlying, check_settlement_consistency,
};
pub use swing_option::{SwingExercise, SwingPayoff, VanillaSwingOption};
pub use two_asset_barrier_option::TwoAssetBarrierOption;
pub use two_asset_correlation_option::TwoAssetCorrelationOption;
pub use vanilla_option::VanillaOption;
pub use variance_swap::{VarianceSwap, VarianceSwapResults};
pub use writer_extensible_option::WriterExtensibleOption;
pub use year_on_year_inflation_swap::{YearOnYearInflationSwap, YearOnYearInflationSwapTerms};
pub use yoy_inflation_cap_floor::{
    YoYInflationCapFloor, YoYInflationCapFloorResults, YoYOptionlet,
};
pub use zero_coupon_inflation_swap::{ZeroCouponInflationSwap, ZeroCouponInflationSwapTerms};
pub use zero_coupon_swap::{ZeroCouponFixedLeg, ZeroCouponSwap, ZeroCouponSwapTerms};
