//! `compute_portfolio_xva` tool for multi-asset EPE, ENE, PFE, and CVA/DVA across vanilla and path-dependent portfolios.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::{PlainVanillaPayoff, Quote, SimpleQuote};
use rustingale::engines::{
    AnalyticBarrierEngine, AnalyticContinuousFixedLookbackEngine,
    AnalyticContinuousFloatingLookbackEngine, AnalyticDiscreteGeometricAveragePriceAsianEngine,
    DiscountingSwapEngine, TurnbullWakemanAsianEngine,
};
use rustingale::indexes::{FixingHistory, IborIndex, Index, InterestRateIndex};
use rustingale::instruments::{
    AverageType, BarrierOption, BarrierType, ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption, DiscreteAveragingAsianOption, PricingEngine, SwapType,
    VanillaSwap, VanillaSwapTerms,
};
use rustingale::math::distributions::CumulativeNormalDistribution;
use rustingale::math::randomnumbers::sobol::DirectionIntegers;
use rustingale::math::randomnumbers::sobol_brownian_bridge::SobolBrownianGeneratorOrdering;
use rustingale::math::{Matrix, SalvagingAlgorithm};
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::ore::models::cross_asset_model::{
    CamParametrization, CrossAssetModel, Discretization,
};
use rustingale::ore::models::eq_bs::EqBsPiecewiseConstantParametrization;
use rustingale::ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale::ore::models::ir_lgm1f::IrLgm1fConstantParametrization;
use rustingale::ore::models::ir_model::IrMeasure;
use rustingale::ore::simulation::{
    CrossAssetModelScenarioGenerator, DateGrid, DynamicYieldTermStructure, SequenceType,
    apply_projected_fixings, build_lgm_simulated_discount_curve,
};
use rustingale::ore::xva::{ExposureCalculator, NpvCube, compute_cva_dva};
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BlackConstantVol, BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter,
    DefaultProbabilityTermStructure, Exercise, Extrapolator, FlatForward, FlatHazardRate, Period,
    Schedule, TimeUnit, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{CurrencyKind, CurveInput, DayCountKind, FrequencyKind, OptionKind};
use crate::tools::exotic_option::{AsianAverageKind, BarrierKind, LookbackStyle};
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

const NUM_BASIS: usize = 4;

// ---------------------------------------------------------------------------
// Input Schema Types
// ---------------------------------------------------------------------------

/// Position sign (Long = +1, Short = -1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PositionSide {
    /// Long option position (+1 PV).
    #[default]
    Long,
    /// Short option position (-1 PV).
    Short,
}

impl PositionSide {
    pub(crate) const fn sign(self) -> f64 {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }
}

/// Interest rate swap fixed/floating direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SwapDirection {
    /// Pay fixed rate, receive floating rate.
    Payer,
    /// Receive fixed rate, pay floating rate.
    Receiver,
}

impl SwapDirection {
    const fn into_ql(self) -> SwapType {
        match self {
            Self::Payer => SwapType::Payer,
            Self::Receiver => SwapType::Receiver,
        }
    }
}

/// FX forward direction on the foreign notional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FxSide {
    /// Long foreign currency against base currency (`FX(t) - strike`).
    BuyForeign,
    /// Short foreign currency against base currency (`strike - FX(t)`).
    SellForeign,
}

impl FxSide {
    pub(crate) const fn sign(self) -> f64 {
        match self {
            Self::BuyForeign => 1.0,
            Self::SellForeign => -1.0,
        }
    }
}

/// Settlement type after Bermudan swaption exercise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SwaptionSettlement {
    /// Physical delivery into the underlying swap (post-exercise exposure equals swap MTM).
    #[default]
    Physical,
    /// Cash settlement at exercise date (post-exercise future exposure drops to zero).
    Cash,
}

/// Per-currency IR + FX market and LGM1F specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurrencyMarketSpec {
    /// Currency code (`USD`, `EUR`, `GBP`, or `JPY`).
    pub currency: CurrencyKind,
    /// Initial `t0` discount yield curve.
    pub discount_curve: CurveInput,
    /// LGM1F short-rate volatility parameter `alpha` (e.g., 0.01).
    #[serde(default = "default_lgm_sigma")]
    #[schemars(extend("minimum" = 1e-4, "maximum" = 0.25))]
    pub lgm_sigma: f64,
    /// LGM1F mean reversion `kappa` (e.g., 0.02).
    #[serde(default = "default_lgm_kappa")]
    #[schemars(extend("minimum" = -0.10, "maximum" = 0.50))]
    pub lgm_kappa: f64,
    /// Spot FX rate expressed as units of `base_currency` per 1 unit of `currency` (required for non-base currencies).
    #[serde(default)]
    #[schemars(extend("minimum" = 1e-4, "maximum" = 10_000.0))]
    pub fx_spot: Option<f64>,
    /// Black-Scholes FX annualized volatility (used for non-base currencies).
    #[serde(default = "default_fx_vol")]
    #[schemars(extend("minimum" = 1e-4, "maximum" = 2.0))]
    pub fx_vol: f64,
}

const fn default_lgm_sigma() -> f64 {
    0.01
}

const fn default_lgm_kappa() -> f64 {
    0.02
}

const fn default_fx_vol() -> f64 {
    0.12
}

/// Equity Black-Scholes market specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquityMarketSpec {
    /// Unique equity ticker / underlying identifier referenced by equity trades.
    #[schemars(length(min = 1, max = 32))]
    pub underlying_id: String,
    /// Currency in which the equity is quoted and settled.
    pub currency: CurrencyKind,
    /// Initial `t0` spot equity price.
    #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
    pub spot: f64,
    /// Annualized Black-Scholes equity volatility as decimal (e.g., 0.25 for 25%).
    #[schemars(extend("minimum" = 1e-4, "maximum" = 5.0))]
    pub volatility: f64,
    /// Continuous dividend yield as decimal (default 0.0).
    #[serde(default)]
    #[schemars(extend("minimum" = 0.0, "maximum" = 0.50))]
    pub dividend_yield: f64,
}

/// Asset factor classification for cross-asset correlation entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FactorKind {
    /// Short-rate LGM factor identified by currency code (`"USD"`, `"EUR"`, `"GBP"`, `"JPY"`).
    Ir,
    /// Spot FX factor identified by foreign currency code (`"EUR"`, `"GBP"`, etc.).
    Fx,
    /// Spot equity factor identified by `underlying_id` (e.g., `"SPX"`).
    Eq,
}

/// Identifier of one cross-asset Brownian factor.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FactorId {
    /// Factor asset class (`ir`, `fx`, or `eq`).
    pub kind: FactorKind,
    /// Currency code (`"USD"`, `"EUR"`, ...) for `ir`/`fx`, or `underlying_id` for `eq`.
    #[schemars(length(min = 1, max = 32))]
    pub id: String,
}

/// Pairwise instantaneous correlation between two Brownian factors.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FactorCorrelationSpec {
    /// First factor.
    pub factor_a: FactorId,
    /// Second factor.
    pub factor_b: FactorId,
    /// Instantaneous correlation in `[-1.0, 1.0]`.
    #[schemars(extend("minimum" = -1.0, "maximum" = 1.0))]
    pub correlation: f64,
}

/// Counterparty or own credit curve input specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CreditCurveInput {
    /// Look up a cached default-probability curve returned by `bootstrap_credit_curve`.
    Cached {
        /// UUID returned by `bootstrap_credit_curve`.
        credit_curve_id: String,
        /// Recovery rate as decimal in `[0.0, 0.99]`.
        #[schemars(extend("minimum" = 0.0, "maximum" = 0.99))]
        recovery_rate: f64,
    },
    /// Flat continuous hazard rate curve (`FlatHazardRate`).
    FlatHazard {
        /// Constant hazard rate as decimal (e.g., 0.02 for 200 bps hazard rate).
        #[schemars(extend("minimum" = 0.0, "maximum" = 5.0))]
        hazard_rate_decimal: f64,
        /// Recovery rate as decimal in `[0.0, 0.99]`.
        #[schemars(extend("minimum" = 0.0, "maximum" = 0.99))]
        recovery_rate: f64,
    },
    /// Flat credit spread approximated as constant hazard rate `spread / (1 - recovery_rate)`.
    FlatSpread {
        /// Par credit spread in basis points (e.g., 150.0 for 150 bps).
        #[schemars(extend("minimum" = 0.0, "maximum" = 50_000.0))]
        spread_bps: f64,
        /// Recovery rate as decimal in `[0.0, 0.99]`.
        #[schemars(extend("minimum" = 0.0, "maximum" = 0.99))]
        recovery_rate: f64,
    },
}

const fn default_fixed_freq() -> FrequencyKind {
    FrequencyKind::Semiannual
}

const fn default_float_freq() -> FrequencyKind {
    FrequencyKind::Quarterly
}

const fn default_fixed_dc() -> DayCountKind {
    DayCountKind::Thirty360
}

const fn default_float_dc() -> DayCountKind {
    DayCountKind::Actual360
}

/// Discriminated union of portfolio instruments supported by `compute_portfolio_xva`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "instrument_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum PortfolioInstrument {
    /// Vanilla fixed-vs-floating interest rate swap valued on simulated LGM curves.
    InterestRateSwap {
        /// Swap currency (must be declared in `curves`).
        currency: CurrencyKind,
        /// `payer` (pay fixed) or `receiver` (receive fixed).
        side: SwapDirection,
        /// Swap notional in trade currency.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        notional: f64,
        /// Fixed coupon rate as decimal (e.g., 0.04 for 4%).
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        fixed_rate: f64,
        /// Effective date (`evaluation_date` if omitted).
        #[serde(default)]
        start_date: Option<NaiveDate>,
        /// Swap maturity date (strictly after `evaluation_date` and `start_date`).
        maturity_date: NaiveDate,
        /// Fixed leg payment frequency (default `Semiannual`).
        #[serde(default = "default_fixed_freq")]
        fixed_frequency: FrequencyKind,
        /// Floating leg payment frequency (default `Quarterly`).
        #[serde(default = "default_float_freq")]
        float_frequency: FrequencyKind,
        /// Fixed leg day-count convention (default `Thirty360`).
        #[serde(default = "default_fixed_dc")]
        fixed_day_count: DayCountKind,
        /// Floating leg day-count convention (default `Actual360`).
        #[serde(default = "default_float_dc")]
        float_day_count: DayCountKind,
    },
    /// FX forward exchanging `foreign_notional` against `base_currency` at `strike`.
    FxForward {
        /// Non-base currency code (must be present in `curves` and differ from `base_currency`).
        foreign_currency: CurrencyKind,
        /// `buy_foreign` or `sell_foreign`.
        side: FxSide,
        /// Notional in foreign currency.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        foreign_notional: f64,
        /// Contracted FX forward rate (`base_currency` per 1 unit `foreign_currency`).
        #[schemars(extend("minimum" = 1e-4, "maximum" = 10_000.0))]
        strike: f64,
        /// Settlement date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
    },
    /// European FX option on `foreign_currency` against `base_currency` (Garman-Kohlhagen).
    FxOption {
        /// Non-base currency code (must be present in `curves` and differ from `base_currency`).
        foreign_currency: CurrencyKind,
        /// Call or put on `foreign_currency`.
        option_type: OptionKind,
        /// Long or short position.
        #[serde(default)]
        position: PositionSide,
        /// Notional in foreign currency.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        foreign_notional: f64,
        /// Strike FX rate (`base_currency` per 1 unit `foreign_currency`).
        #[schemars(extend("minimum" = 1e-4, "maximum" = 10_000.0))]
        strike: f64,
        /// Expiry date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
    },
    /// European vanilla equity option.
    EuropeanEquityOption {
        /// Identifier matching an entry in `equities`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Call or put option.
        option_type: OptionKind,
        /// Long or short position.
        #[serde(default)]
        position: PositionSide,
        /// Number of equity shares / contracts.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike price.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Expiry date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
    },
    /// Path-dependent single-barrier European equity option (`AnalyticBarrierEngine` with pathwise hit tracking).
    BarrierEquityOption {
        /// Identifier matching an entry in `equities`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Call or put option.
        option_type: OptionKind,
        /// Long or short position.
        #[serde(default)]
        position: PositionSide,
        /// Barrier direction and knock-in/knock-out style.
        barrier_type: BarrierKind,
        /// Number of equity shares / contracts.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike price.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Barrier trigger level.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        barrier_level: f64,
        /// Rebate paid on knock-out (or at expiry if knock-in never triggers). Default `0.0`.
        #[serde(default)]
        #[schemars(extend("minimum" = 0.0, "maximum" = 1_000_000.0))]
        rebate: f64,
        /// Expiry date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
    },
    /// Path-dependent discrete-averaging Asian equity option (`TurnbullWakemanAsianEngine` / geometric analytic with pathwise seasoned accumulator).
    AsianEquityOption {
        /// Identifier matching an entry in `equities`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Call or put option.
        option_type: OptionKind,
        /// Long or short position.
        #[serde(default)]
        position: PositionSide,
        /// `arithmetic` or `geometric` averaging.
        average_type: AsianAverageKind,
        /// Number of equity shares / contracts.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike price.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Expiry date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
        /// Explicit averaging fixing dates (strictly between `evaluation_date` and `maturity_date`). If omitted, generated automatically along the simulation grid up to `maturity_date`.
        #[serde(default)]
        #[schemars(length(max = 120))]
        fixing_dates: Vec<NaiveDate>,
    },
    /// Path-dependent lookback equity option (`AnalyticContinuous*LookbackEngine` with pathwise extremum tracking).
    LookbackEquityOption {
        /// Identifier matching an entry in `equities`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Call or put option.
        option_type: OptionKind,
        /// Long or short position.
        #[serde(default)]
        position: PositionSide,
        /// `fixed_strike` or `floating_strike`.
        style: LookbackStyle,
        /// Number of equity shares / contracts.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Fixed strike (required when `style` is `fixed_strike`).
        #[serde(default)]
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: Option<f64>,
        /// Expiry date (strictly after `evaluation_date`).
        maturity_date: NaiveDate,
    },
    /// Path-dependent Bermudan swaption priced via backward Longstaff-Schwartz American Monte Carlo.
    BermudanSwaption {
        /// Underlying swap currency (must be declared in `curves`).
        currency: CurrencyKind,
        /// Underlying swap side (`payer` or `receiver`).
        swap_side: SwapDirection,
        /// `long` (option holder) or `short` (option writer).
        #[serde(default)]
        position: PositionSide,
        /// Underlying swap notional in trade currency.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        notional: f64,
        /// Underlying swap fixed coupon rate as decimal.
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        fixed_rate: f64,
        /// Bermudan exercise dates (1..=20 strictly increasing dates in `(evaluation_date, maturity_date)`).
        #[schemars(length(min = 1, max = 20))]
        exercise_dates: Vec<NaiveDate>,
        /// Underlying swap maturity date (strictly after final exercise date).
        maturity_date: NaiveDate,
        /// Settlement style upon optimal exercise (default `physical`).
        #[serde(default)]
        settlement: SwaptionSettlement,
        /// Fixed leg payment frequency (default `Semiannual`).
        #[serde(default = "default_fixed_freq")]
        fixed_frequency: FrequencyKind,
        /// Floating leg payment frequency (default `Quarterly`).
        #[serde(default = "default_float_freq")]
        float_frequency: FrequencyKind,
        /// Fixed leg day-count convention (default `Thirty360`).
        #[serde(default = "default_fixed_dc")]
        fixed_day_count: DayCountKind,
        /// Floating leg day-count convention (default `Actual360`).
        #[serde(default = "default_float_dc")]
        float_day_count: DayCountKind,
    },
}

impl PortfolioInstrument {
    const fn label(&self) -> &'static str {
        match self {
            Self::InterestRateSwap { .. } => "interest_rate_swap",
            Self::FxForward { .. } => "fx_forward",
            Self::FxOption { .. } => "fx_option",
            Self::EuropeanEquityOption { .. } => "european_equity_option",
            Self::BarrierEquityOption { .. } => "barrier_equity_option",
            Self::AsianEquityOption { .. } => "asian_equity_option",
            Self::LookbackEquityOption { .. } => "lookback_equity_option",
            Self::BermudanSwaption { .. } => "bermudan_swaption",
        }
    }

    const fn maturity_naive(&self) -> NaiveDate {
        match *self {
            Self::InterestRateSwap { maturity_date, .. }
            | Self::FxForward { maturity_date, .. }
            | Self::FxOption { maturity_date, .. }
            | Self::EuropeanEquityOption { maturity_date, .. }
            | Self::BarrierEquityOption { maturity_date, .. }
            | Self::AsianEquityOption { maturity_date, .. }
            | Self::LookbackEquityOption { maturity_date, .. }
            | Self::BermudanSwaption { maturity_date, .. } => maturity_date,
        }
    }
}

/// Named portfolio trade wrapper.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PortfolioTrade {
    /// Unique trade identifier in the netting set.
    #[schemars(length(min = 1, max = 64))]
    pub trade_id: String,
    /// Instrument contract specification.
    pub instrument: PortfolioInstrument,
}

const fn default_base_currency() -> CurrencyKind {
    CurrencyKind::USD
}

fn default_grid_tenor() -> String {
    "3M".into()
}

const fn default_num_paths() -> usize {
    500
}

const fn default_seed() -> u64 {
    42
}

const fn default_pfe_quantile() -> f64 {
    0.95
}

const fn default_netting_enabled() -> bool {
    true
}

/// Input parameters for `compute_portfolio_xva`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputePortfolioXvaParams {
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Domestic / reporting numeraire currency (default `USD`).
    #[serde(default = "default_base_currency")]
    pub base_currency: CurrencyKind,
    /// Initial yield curves and LGM/FX parameters per currency (1 to 8; must contain `base_currency`).
    #[schemars(length(min = 1, max = 8))]
    pub curves: Vec<CurrencyMarketSpec>,
    /// Equity underlying market specs referenced by equity trades.
    #[serde(default)]
    #[schemars(length(max = 16))]
    pub equities: Vec<EquityMarketSpec>,
    /// Optional pairwise instantaneous correlations across IR, FX, and Equity factors (salvaged to PSD via spectral clipping).
    #[serde(default)]
    #[schemars(length(max = 120))]
    pub correlations: Vec<FactorCorrelationSpec>,
    /// Counterparty default-probability curve for CVA calculation.
    pub counterparty_credit: CreditCurveInput,
    /// Optional own-default curve for DVA and bilateral CVA (`CVA - DVA`).
    #[serde(default)]
    pub own_credit: Option<CreditCurveInput>,
    /// Portfolio trades (1 to 50 trades).
    #[schemars(length(min = 1, max = 50))]
    pub trades: Vec<PortfolioTrade>,
    /// Base simulation grid step tenor (e.g., `"1M"`, `"3M"`, `"6M"`). Default `"3M"`.
    #[serde(default = "default_grid_tenor")]
    #[schemars(regex(pattern = r"^\d+[WMY]$"))]
    pub grid_tenor: String,
    /// Number of Sobol-Brownian-Bridge Monte Carlo scenarios (`50..=10_000`, default `500`).
    #[serde(default = "default_num_paths")]
    #[schemars(extend("minimum" = 50, "maximum" = 10_000))]
    pub num_paths: usize,
    /// Quasi-random Sobol scrambling seed (default `42`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Quantile for Potential Future Exposure (`0.50..=0.999`, default `0.95`).
    #[serde(default = "default_pfe_quantile")]
    #[schemars(extend("minimum" = 0.50, "maximum" = 0.999))]
    pub pfe_quantile: f64,
    /// Aggregate netting-set exposure with close-out netting (`true`, default) or unnetted additive sum (`false`).
    #[serde(default = "default_netting_enabled")]
    pub netting_enabled: bool,
}

// ---------------------------------------------------------------------------
// Output Schema Types
// ---------------------------------------------------------------------------

/// One time-step point in the portfolio exposure profile.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PortfolioExposurePoint {
    /// Valuation date (`YYYY-MM-DD`).
    pub date: NaiveDate,
    /// Year fraction from `evaluation_date` (`ActualActual::ISDA`).
    pub time: f64,
    /// Discounted Expected Positive Exposure in `base_currency`.
    pub epe: f64,
    /// Discounted Expected Negative Exposure in `base_currency`.
    pub ene: f64,
    /// Discounted Potential Future Exposure at `pfe_quantile` in `base_currency`.
    pub pfe: f64,
    /// Undiscounted Basel Expected Exposure `EPE(t) / P(0, t)`.
    pub basel_ee: f64,
    /// Undiscounted Basel Effective Expected Exposure `max_{s <= t} BaselEE(s)`.
    pub basel_eee: f64,
}

/// Standalone exposure and CVA/DVA summary for one trade.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TradeXvaSummary {
    /// Trade identifier.
    pub trade_id: String,
    /// Discriminant label of the instrument.
    pub instrument_type: String,
    /// Risk-neutral `t0` mark-to-market in `base_currency` (from simulated/AMC valuation).
    pub t0_npv: f64,
    /// Standalone Peak EPE in `base_currency`.
    pub peak_epe: f64,
    /// Standalone Peak ENE in `base_currency`.
    pub peak_ene: f64,
    /// Standalone Peak PFE in `base_currency`.
    pub peak_pfe: f64,
    /// Standalone unilateral CVA in `base_currency`.
    pub standalone_cva: f64,
    /// Standalone DVA in `base_currency` when `own_credit` is supplied.
    pub standalone_dva: Option<f64>,
}

/// Output payload for `compute_portfolio_xva`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputePortfolioXvaOutput {
    /// Valuation / reference date.
    pub evaluation_date: NaiveDate,
    /// Reporting currency for all monetary figures.
    pub base_currency: CurrencyKind,
    /// Whether close-out netting was applied to the portfolio exposure.
    pub netting_enabled: bool,
    /// Number of simulated Monte Carlo paths executed.
    pub num_paths: usize,
    /// Number of future dates in the simulation grid (excluding `t0`).
    pub num_grid_dates: usize,
    /// Portfolio `t0` mark-to-market sum in `base_currency`.
    pub portfolio_t0_npv: f64,
    /// Portfolio Credit Valuation Adjustment (unilateral) in `base_currency`.
    pub cva: f64,
    /// Portfolio Debit Valuation Adjustment in `base_currency` (if `own_credit` provided).
    pub dva: Option<f64>,
    /// Bilateral CVA (`cva - dva`) in `base_currency` (if `own_credit` provided).
    pub bilateral_cva: Option<f64>,
    /// Maximum portfolio EPE across the horizon.
    pub peak_epe: f64,
    /// Maximum portfolio ENE across the horizon.
    pub peak_ene: f64,
    /// Maximum portfolio PFE across the horizon.
    pub peak_pfe: f64,
    /// 1-year Basel Effective / Time-weighted Expected Positive Exposure summary.
    pub basel_epe: f64,
    /// 1-year Basel Effective EPE (`EEPE`) summary.
    pub basel_eepe: f64,
    /// Sum of standalone trade CVAs (unnetted baseline).
    pub sum_standalone_cva: f64,
    /// Absolute CVA reduction from close-out netting (`sum_standalone_cva - cva`).
    pub netting_benefit_cva: f64,
    /// Percentage CVA reduction from netting (`0.0` when `sum_standalone_cva == 0.0`).
    pub netting_benefit_pct: f64,
    /// Portfolio exposure time series (`t0` followed by simulation grid dates).
    pub exposure_profile: Vec<PortfolioExposurePoint>,
    /// Standalone risk & XVA metrics per trade.
    pub trade_summaries: Vec<TradeXvaSummary>,
}

// ---------------------------------------------------------------------------
// Internal Compiled Representation
// ---------------------------------------------------------------------------

struct ResolvedCurrency {
    kind: CurrencyKind,
    yts: Arc<dyn YieldTermStructure>,
    lgm_sigma: f64,
    lgm_kappa: f64,
    fx_spot: Option<f64>,
    fx_vol: f64,
}

struct ResolvedEquity {
    id: String,
    ccy_idx: usize,
    spot: f64,
    vol: f64,
    div_yield: f64,
}

struct BuiltSwap {
    swap: VanillaSwap,
    ibor: Arc<IborIndex>,
    fixing_dates: BTreeSet<Date>,
}

enum CompiledTrade {
    Swap {
        ccy_idx: usize,
        maturity: Date,
        built: BuiltSwap,
    },
    FxForward {
        ccy_idx: usize,
        sign: f64,
        notional: f64,
        strike: f64,
        maturity: Date,
    },
    FxOption {
        ccy_idx: usize,
        opt_type: rustingale::OptionType,
        pos_sign: f64,
        notional: f64,
        strike: f64,
        fx_vol: f64,
        maturity: Date,
    },
    EuropeanEq {
        eq_idx: usize,
        ccy_idx: usize,
        opt_type: rustingale::OptionType,
        pos_sign: f64,
        qty: f64,
        strike: f64,
        vol: f64,
        div_yield: f64,
        maturity: Date,
    },
    BarrierEq {
        eq_idx: usize,
        ccy_idx: usize,
        opt_type: rustingale::OptionType,
        pos_sign: f64,
        barrier_type: BarrierType,
        qty: f64,
        strike: f64,
        barrier: f64,
        rebate: f64,
        vol: f64,
        div_yield: f64,
        maturity: Date,
    },
    AsianEq {
        eq_idx: usize,
        ccy_idx: usize,
        opt_type: rustingale::OptionType,
        pos_sign: f64,
        avg_type: AverageType,
        qty: f64,
        strike: f64,
        vol: f64,
        div_yield: f64,
        fixing_dates: Vec<Date>,
        maturity: Date,
    },
    LookbackEq {
        eq_idx: usize,
        ccy_idx: usize,
        opt_type: rustingale::OptionType,
        pos_sign: f64,
        style: LookbackStyle,
        qty: f64,
        strike: Option<f64>,
        vol: f64,
        div_yield: f64,
        maturity: Date,
    },
    Bermudan {
        ccy_idx: usize,
        pos_sign: f64,
        settlement: SwaptionSettlement,
        exercise_dates: Vec<Date>,
        maturity: Date,
        built: BuiltSwap,
    },
}

// ---------------------------------------------------------------------------
// Public Entry Point & Validation
// ---------------------------------------------------------------------------

pub(crate) fn validate_finite_range(name: &str, v: f64, lo: f64, hi: f64) -> Result<(), String> {
    if !v.is_finite() || !(lo..=hi).contains(&v) {
        return Err(format!("{name} must be finite and in [{lo}, {hi}]."));
    }
    Ok(())
}

impl ComputePortfolioXvaParams {
    /// Validates portfolio market inputs, credit parameters, and trade contracts.
    pub fn validate(&self) -> Result<(), String> {
        if self.curves.is_empty() || self.curves.len() > 8 {
            return Err("curves must contain 1..=8 currencies.".into());
        }
        if self.trades.is_empty() || self.trades.len() > 50 {
            return Err("trades must contain 1..=50 trades.".into());
        }
        if !(50..=10_000).contains(&self.num_paths) {
            return Err("num_paths must be in [50, 10_000].".into());
        }
        validate_finite_range("pfe_quantile", self.pfe_quantile, 0.50, 0.999)?;
        let _ = parse_tenor(&self.grid_tenor)?;

        let mut seen_ccys = Vec::with_capacity(self.curves.len());
        let mut has_base = false;
        for c in &self.curves {
            if seen_ccys.contains(&c.currency) {
                return Err(format!("Duplicate curve for currency {:?}.", c.currency));
            }
            seen_ccys.push(c.currency);
            c.discount_curve.validate()?;
            validate_finite_range("lgm_sigma", c.lgm_sigma, 1e-4, 0.25)?;
            validate_finite_range("lgm_kappa", c.lgm_kappa, -0.10, 0.50)?;
            validate_finite_range("fx_vol", c.fx_vol, 1e-4, 2.0)?;
            if c.currency == self.base_currency {
                has_base = true;
            } else {
                let spot = c.fx_spot.ok_or_else(|| {
                    format!(
                        "Non-base currency {:?} requires fx_spot relative to {:?}.",
                        c.currency, self.base_currency
                    )
                })?;
                validate_finite_range("fx_spot", spot, 1e-4, 10_000.0)?;
            }
        }
        if !has_base {
            return Err(format!(
                "curves must include base_currency {:?}.",
                self.base_currency
            ));
        }

        let mut seen_eqs = Vec::with_capacity(self.equities.len());
        for eq in &self.equities {
            if eq.underlying_id.trim().is_empty() {
                return Err("Equity underlying_id cannot be empty.".into());
            }
            if seen_eqs.contains(&eq.underlying_id) {
                return Err(format!("Duplicate equity underlying_id '{}'.", eq.underlying_id));
            }
            if !seen_ccys.contains(&eq.currency) {
                return Err(format!(
                    "Equity '{}' currency {:?} is not in curves.",
                    eq.underlying_id, eq.currency
                ));
            }
            seen_eqs.push(eq.underlying_id.clone());
            validate_finite_range("equity.spot", eq.spot, 1e-4, 1_000_000.0)?;
            validate_finite_range("equity.volatility", eq.volatility, 1e-4, 5.0)?;
            validate_finite_range("equity.dividend_yield", eq.dividend_yield, 0.0, 0.50)?;
        }

        for corr in &self.correlations {
            validate_finite_range("correlation", corr.correlation, -1.0, 1.0)?;
        }

        validate_credit_input("counterparty_credit", &self.counterparty_credit)?;
        if let Some(own) = &self.own_credit {
            validate_credit_input("own_credit", own)?;
        }

        let mut seen_trades = Vec::with_capacity(self.trades.len());
        for tr in &self.trades {
            if tr.trade_id.trim().is_empty() {
                return Err("trade_id cannot be empty.".into());
            }
            if seen_trades.contains(&tr.trade_id) {
                return Err(format!("Duplicate trade_id '{}'.", tr.trade_id));
            }
            seen_trades.push(tr.trade_id.clone());
            validate_trade(&tr.instrument, self.evaluation_date, self.base_currency, &seen_ccys, &seen_eqs)?;
        }
        Ok(())
    }
}

fn validate_credit_input(label: &str, credit: &CreditCurveInput) -> Result<(), String> {
    match credit {
        CreditCurveInput::Cached {
            credit_curve_id,
            recovery_rate,
        } => {
            if credit_curve_id.trim().is_empty() {
                return Err(format!("{label}.credit_curve_id cannot be empty."));
            }
            validate_finite_range("recovery_rate", *recovery_rate, 0.0, 0.99)?;
        }
        CreditCurveInput::FlatHazard {
            hazard_rate_decimal,
            recovery_rate,
        } => {
            validate_finite_range("hazard_rate_decimal", *hazard_rate_decimal, 0.0, 5.0)?;
            validate_finite_range("recovery_rate", *recovery_rate, 0.0, 0.99)?;
        }
        CreditCurveInput::FlatSpread {
            spread_bps,
            recovery_rate,
        } => {
            validate_finite_range("spread_bps", *spread_bps, 0.0, 50_000.0)?;
            validate_finite_range("recovery_rate", *recovery_rate, 0.0, 0.99)?;
        }
    }
    Ok(())
}

fn validate_trade(
    inst: &PortfolioInstrument,
    eval_date: NaiveDate,
    base_ccy: CurrencyKind,
    ccys: &[CurrencyKind],
    eqs: &[String],
) -> Result<(), String> {
    let mat = inst.maturity_naive();
    if mat <= eval_date {
        return Err(format!(
            "Instrument maturity_date ({mat}) must be strictly after evaluation_date ({eval_date})."
        ));
    }
    match inst {
        PortfolioInstrument::InterestRateSwap {
            currency,
            notional,
            fixed_rate,
            start_date,
            maturity_date,
            ..
        } => {
            if !ccys.contains(currency) {
                return Err(format!("Swap currency {currency:?} is missing from curves."));
            }
            validate_finite_range("swap.notional", *notional, 1.0, 1e12)?;
            validate_finite_range("swap.fixed_rate", *fixed_rate, -0.10, 1.0)?;
            if let Some(sd) = start_date
                && sd >= maturity_date
            {
                return Err("swap.start_date must be strictly before maturity_date.".into());
            }
        }
        PortfolioInstrument::FxForward {
            foreign_currency,
            foreign_notional,
            strike,
            ..
        }
        | PortfolioInstrument::FxOption {
            foreign_currency,
            foreign_notional,
            strike,
            ..
        } => {
            if *foreign_currency == base_ccy {
                return Err("FX trade foreign_currency must differ from base_currency.".into());
            }
            if !ccys.contains(foreign_currency) {
                return Err(format!(
                    "FX trade foreign_currency {foreign_currency:?} is missing from curves."
                ));
            }
            validate_finite_range("fx.foreign_notional", *foreign_notional, 1.0, 1e12)?;
            validate_finite_range("fx.strike", *strike, 1e-4, 10_000.0)?;
        }
        PortfolioInstrument::EuropeanEquityOption {
            underlying_id,
            quantity,
            strike,
            ..
        } => {
            if !eqs.contains(underlying_id) {
                return Err(format!("Unknown equity underlying_id '{underlying_id}'."));
            }
            validate_finite_range("equity_option.quantity", *quantity, 1e-4, 1e9)?;
            validate_finite_range("equity_option.strike", *strike, 1e-4, 1_000_000.0)?;
        }
        PortfolioInstrument::BarrierEquityOption {
            underlying_id,
            quantity,
            strike,
            barrier_level,
            rebate,
            ..
        } => {
            if !eqs.contains(underlying_id) {
                return Err(format!("Unknown equity underlying_id '{underlying_id}'."));
            }
            validate_finite_range("barrier.quantity", *quantity, 1e-4, 1e9)?;
            validate_finite_range("barrier.strike", *strike, 1e-4, 1_000_000.0)?;
            validate_finite_range("barrier.barrier_level", *barrier_level, 1e-4, 1_000_000.0)?;
            validate_finite_range("barrier.rebate", *rebate, 0.0, 1_000_000.0)?;
        }
        PortfolioInstrument::AsianEquityOption {
            underlying_id,
            quantity,
            strike,
            maturity_date,
            fixing_dates,
            ..
        } => {
            if !eqs.contains(underlying_id) {
                return Err(format!("Unknown equity underlying_id '{underlying_id}'."));
            }
            validate_finite_range("asian.quantity", *quantity, 1e-4, 1e9)?;
            validate_finite_range("asian.strike", *strike, 1e-4, 1_000_000.0)?;
            for w in fixing_dates.windows(2) {
                if w[1] <= w[0] {
                    return Err("asian.fixing_dates must be strictly increasing.".into());
                }
            }
            if let Some(first) = fixing_dates.first()
                && *first <= eval_date
            {
                return Err("asian.fixing_dates must be strictly after evaluation_date.".into());
            }
            if let Some(last) = fixing_dates.last()
                && last > maturity_date
            {
                return Err("asian.fixing_dates cannot exceed maturity_date.".into());
            }
        }
        PortfolioInstrument::LookbackEquityOption {
            underlying_id,
            style,
            quantity,
            strike,
            ..
        } => {
            if !eqs.contains(underlying_id) {
                return Err(format!("Unknown equity underlying_id '{underlying_id}'."));
            }
            validate_finite_range("lookback.quantity", *quantity, 1e-4, 1e9)?;
            if matches!(style, LookbackStyle::FixedStrike) && strike.is_none() {
                return Err("Lookback FixedStrike requires `strike`.".into());
            }
            if let Some(k) = strike {
                validate_finite_range("lookback.strike", *k, 1e-4, 1_000_000.0)?;
            }
        }
        PortfolioInstrument::BermudanSwaption {
            currency,
            notional,
            fixed_rate,
            exercise_dates,
            maturity_date,
            ..
        } => {
            if !ccys.contains(currency) {
                return Err(format!(
                    "Bermudan currency {currency:?} is missing from curves."
                ));
            }
            validate_finite_range("bermudan.notional", *notional, 1.0, 1e12)?;
            validate_finite_range("bermudan.fixed_rate", *fixed_rate, -0.10, 1.0)?;
            if exercise_dates.is_empty() || exercise_dates.len() > 20 {
                return Err("bermudan.exercise_dates must have 1..=20 dates.".into());
            }
            for w in exercise_dates.windows(2) {
                if w[1] <= w[0] {
                    return Err("bermudan.exercise_dates must be strictly increasing.".into());
                }
            }
            if exercise_dates[0] <= eval_date {
                return Err("bermudan.exercise_dates must be strictly after evaluation_date.".into());
            }
            if exercise_dates[exercise_dates.len() - 1] >= *maturity_date {
                return Err("bermudan.exercise_dates must be strictly before maturity_date.".into());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core Simulation & Execution
// ---------------------------------------------------------------------------

/// Runs multi-asset Monte Carlo exposure + XVA valuation for a mixed portfolio.
pub fn run(
    params: &ComputePortfolioXvaParams,
    cache: &CurveCache,
) -> Result<ComputePortfolioXvaOutput, String> {
    params.validate()?;
    let eval_date = to_ql_date(params.evaluation_date)?;

    let (currencies, ccy_index_map) = resolve_currencies(params, cache)?;
    let (equities, eq_index_map) = resolve_equities(params, &ccy_index_map)?;

    let (cp_curve, cp_recovery) = resolve_credit_curve(&params.counterparty_credit, eval_date, cache)?;
    let own_credit = match &params.own_credit {
        Some(spec) => Some(resolve_credit_curve(spec, eval_date, cache)?),
        None => None,
    };

    let cam = build_cross_asset_model(eval_date, &currencies, &equities, &params.correlations)?;

    let t0_sim_curves = build_t0_sim_curves(&cam, eval_date, &currencies)?;
    let dyn_handles = build_dynamic_curve_handles(&currencies, &t0_sim_curves)?;
    let dyn_curves = &dyn_handles.curves;
    let ibor_indexes = &dyn_handles.ibors;
    let path_fixings = &dyn_handles.fixings;

    let (compiled_trades, mandatory_dates, max_maturity) = compile_portfolio(
        params,
        eval_date,
        &currencies,
        &ccy_index_map,
        &eq_index_map,
        ibor_indexes,
    )?;

    let date_grid = build_simulation_grid(
        eval_date,
        max_maturity,
        &params.grid_tenor,
        &mandatory_dates,
    )?;
    let tenors = CrossAssetModelScenarioGenerator::default_sim_tenors()
        .map_err(|e| format!("Failed to parse simulation tenors: {e}"))?;
    let initial_curves: Vec<Arc<dyn YieldTermStructure>> =
        currencies.iter().map(|c| Arc::clone(&c.yts)).collect();

    let mut scen_gen = CrossAssetModelScenarioGenerator::new(
        cam,
        initial_curves,
        date_grid.clone(),
        tenors,
        SequenceType::SobolBrownianBridge {
            ordering: SobolBrownianGeneratorOrdering::Steps,
            direction_integers: DirectionIntegers::JoeKuoD7,
        },
        params.seed,
        true,
    )
    .map_err(|e| format!("Scenario generator initialization failed: {e}"))?;

    let trade_ids: Vec<String> = params.trades.iter().map(|t| t.trade_id.clone()).collect();
    let grid_dates = date_grid.dates();
    let n_dates = grid_dates.len();
    let n_trades = compiled_trades.len();
    let n_paths = params.num_paths;

    let mut cube = NpvCube::new(eval_date, grid_dates.to_vec(), trade_ids, n_paths)
        .map_err(|e| format!("NpvCube allocation failed: {e}"))?;

    // Track underlying swap values & LGM states for any Bermudan swaptions across (date, path).
    let bermudan_trade_indices: Vec<usize> = compiled_trades
        .iter()
        .enumerate()
        .filter_map(|(idx, tr)| matches!(tr, CompiledTrade::Bermudan { .. }).then_some(idx))
        .collect();
    let n_berm = bermudan_trade_indices.len();
    let mut berm_swap_vals = vec![vec![vec![0.0_f64; n_paths]; n_dates]; n_berm];
    let mut berm_x_states = vec![vec![vec![0.0_f64; n_paths]; n_dates]; n_berm];
    let mut berm_pos_map = vec![None; n_trades];
    for (b_i, &t_i) in bermudan_trade_indices.iter().enumerate() {
        berm_pos_map[t_i] = Some(b_i);
    }

    // Seed any spot / pre-evaluation-date IBOR fixings (e.g. T-2B on spot-starting swaps).
    seed_initial_swap_fixings(&compiled_trades, eval_date)?;

    // Populate non-Bermudan t0 NPVs from dynamic t0 curves.
    for (t_idx, tr) in compiled_trades.iter().enumerate() {
        if !matches!(tr, CompiledTrade::Bermudan { .. }) {
            let npv0 = evaluate_trade_t0(tr, eval_date, &currencies, &equities, dyn_curves)?;
            cube.set_t0(t_idx, npv0)
                .map_err(|e| format!("Failed to store t0 NPV: {e}"))?;
        }
    }

    // Forward Monte Carlo simulation loop.
    let dc_sim = DayCounter::new(rustingale::time::daycounters::Actual365Fixed::new());
    let mut eq_state_trackers: Vec<PathTracker> = compiled_trades
        .iter()
        .map(|tr| init_path_tracker(tr, &equities))
        .collect();

    for path_idx in 0..n_paths {
        for (pf, ibor) in path_fixings.iter().zip(ibor_indexes.iter()) {
            pf.clear_history(&ibor.name());
        }
        for (c_idx, dyn_c) in dyn_curves.iter().enumerate() {
            dyn_c
                .update(Arc::clone(&t0_sim_curves[c_idx]))
                .map_err(|e| format!("Failed to reset dynamic curve: {e}"))?;
        }
        seed_initial_swap_fixings(&compiled_trades, eval_date)?;
        reset_path_trackers(&mut eq_state_trackers, &compiled_trades, &equities);

        let path = scen_gen
            .next_path()
            .map_err(|e| format!("Scenario path generation failed at path {path_idx}: {e}"))?;
        let mut prev_date = eval_date;

        for (date_idx, step) in path.steps.iter().enumerate() {
            let sim_curves = scen_gen
                .build_discount_curves(step)
                .map_err(|e| format!("Simulated curve construction failed: {e}"))?;

            // Push path-local projected IBOR fixings accrued in [prev_date, step.date).
            for tr in &compiled_trades {
                match tr {
                    CompiledTrade::Swap { built, .. }
                    | CompiledTrade::Bermudan { built, .. } => {
                        apply_projected_fixings(
                            &built.ibor,
                            &built.fixing_dates,
                            prev_date,
                            step.date,
                        )
                        .map_err(|e| format!("Projected fixing failed: {e}"))?;
                    }
                    _ => {}
                }
            }

            let sim_arcs: Vec<Arc<dyn YieldTermStructure>> = sim_curves
                .iter()
                .map(|c| Arc::new(c.clone()) as Arc<dyn YieldTermStructure>)
                .collect();
            for (c_idx, dyn_c) in dyn_curves.iter().enumerate() {
                dyn_c
                    .update(Arc::clone(&sim_arcs[c_idx]))
                    .map_err(|e| format!("Dynamic curve update failed: {e}"))?;
            }

            for (t_idx, tr) in compiled_trades.iter().enumerate() {
                if let Some(b_i) = berm_pos_map[t_idx] {
                    if let CompiledTrade::Bermudan {
                        ccy_idx,
                        maturity,
                        built,
                        ..
                    } = tr
                    {
                        berm_x_states[b_i][date_idx][path_idx] = step.ir_states[*ccy_idx];
                        if step.date < *maturity {
                            let fx = if *ccy_idx == 0 {
                                1.0
                            } else {
                                step.fx_spots[*ccy_idx - 1]
                            };
                            let raw_swap = DiscountingSwapEngine::new(
                                Arc::clone(&dyn_curves[*ccy_idx].as_trait()),
                                step.date,
                            )
                            .with_include_settlement_date_flows(false)
                            .calculate(&built.swap)
                            .map_err(|e| format!("Bermudan underlying swap failed: {e}"))?
                            .value;
                            berm_swap_vals[b_i][date_idx][path_idx] =
                                raw_swap * fx / step.numeraire;
                        }
                    }
                } else {
                    let pv_base = evaluate_trade_step(
                        tr,
                        &mut eq_state_trackers[t_idx],
                        step,
                        &sim_arcs,
                        dyn_curves,
                        &dc_sim,
                    )?;
                    cube.set(t_idx, date_idx, path_idx, pv_base / step.numeraire)
                        .map_err(|e| format!("NpvCube write failed: {e}"))?;
                }
            }
            prev_date = step.date;
        }
    }

    // Solve Longstaff-Schwartz backward AMC for each Bermudan swaption and populate cube.
    for (b_i, &t_idx) in bermudan_trade_indices.iter().enumerate() {
        if let CompiledTrade::Bermudan {
            pos_sign,
            settlement,
            exercise_dates,
            ..
        } = &compiled_trades[t_idx]
        {
            let t0_npv = solve_bermudan_lsmc(
                t_idx,
                *pos_sign,
                *settlement,
                exercise_dates,
                grid_dates,
                &berm_swap_vals[b_i],
                &berm_x_states[b_i],
                &mut cube,
            )?;
            cube.set_t0(t_idx, t0_npv)
                .map_err(|e| format!("Bermudan t0 write failed: {e}"))?;
        }
    }

    // Compute per-trade and portfolio XVA analytics.
    let base_curve = currencies[0].yts.as_ref();
    let calc = ExposureCalculator::new(params.pfe_quantile, false)
        .map_err(|e| format!("ExposureCalculator error: {e}"))?;

    let portfolio_profile = calc
        .compute_netting_set_exposure(
            &cube,
            "NETTING_SET",
            max_maturity,
            base_curve,
            params.netting_enabled,
        )
        .map_err(|e| format!("Portfolio exposure aggregation failed: {e}"))?;

    let port_xva = compute_cva_dva(
        &portfolio_profile,
        cp_curve.as_ref(),
        cp_recovery,
        own_credit.as_ref().map(|(c, _)| c.as_ref()),
        own_credit.as_ref().map(|(_, r)| *r),
    )
    .map_err(|e| format!("Portfolio CVA/DVA calculation failed: {e}"))?;

    let mut trade_summaries = Vec::with_capacity(n_trades);
    let mut sum_standalone_cva = 0.0;
    let mut portfolio_t0_npv = 0.0;
    for (t_idx, tr) in compiled_trades.iter().enumerate() {
        let t0 = cube
            .get_t0(t_idx)
            .map_err(|e| format!("NpvCube t0 read failed: {e}"))?;
        portfolio_t0_npv += t0;
        let mat = match tr {
            CompiledTrade::Swap { maturity, .. }
            | CompiledTrade::FxForward { maturity, .. }
            | CompiledTrade::FxOption { maturity, .. }
            | CompiledTrade::EuropeanEq { maturity, .. }
            | CompiledTrade::BarrierEq { maturity, .. }
            | CompiledTrade::AsianEq { maturity, .. }
            | CompiledTrade::LookbackEq { maturity, .. }
            | CompiledTrade::Bermudan { maturity, .. } => *maturity,
        };
        let t_prof = calc
            .compute_trade_exposure(&cube, t_idx, mat, base_curve)
            .map_err(|e| format!("Trade exposure failed: {e}"))?;
        let t_xva = compute_cva_dva(
            &t_prof,
            cp_curve.as_ref(),
            cp_recovery,
            own_credit.as_ref().map(|(c, _)| c.as_ref()),
            own_credit.as_ref().map(|(_, r)| *r),
        )
        .map_err(|e| format!("Trade CVA/DVA failed: {e}"))?;
        sum_standalone_cva += t_xva.cva;

        ensure_finite(&[
            ("t0_npv", t0),
            ("peak_epe", t_xva.peak_epe),
            ("peak_ene", t_xva.peak_ene),
            ("peak_pfe", t_xva.peak_pfe),
            ("standalone_cva", t_xva.cva),
        ])?;
        if let Some(dva) = t_xva.dva {
            ensure_finite(&[("standalone_dva", dva)])?;
        }
        trade_summaries.push(TradeXvaSummary {
            trade_id: params.trades[t_idx].trade_id.clone(),
            instrument_type: params.trades[t_idx].instrument.label().into(),
            t0_npv: t0,
            peak_epe: t_xva.peak_epe,
            peak_ene: t_xva.peak_ene,
            peak_pfe: t_xva.peak_pfe,
            standalone_cva: t_xva.cva,
            standalone_dva: t_xva.dva,
        });
    }

    let netting_benefit_cva = sum_standalone_cva - port_xva.cva;
    let netting_benefit_pct = if sum_standalone_cva > 1e-12 {
        (netting_benefit_cva / sum_standalone_cva) * 100.0
    } else {
        0.0
    };

    let mut exposure_profile = Vec::with_capacity(portfolio_profile.rows.len());
    for row in &portfolio_profile.rows {
        ensure_finite(&[
            ("time", row.time),
            ("epe", row.epe),
            ("ene", row.ene),
            ("pfe", row.pfe),
            ("basel_ee", row.basel_ee),
            ("basel_eee", row.basel_eee),
        ])?;
        exposure_profile.push(PortfolioExposurePoint {
            date: from_ql_date(row.date)?,
            time: row.time,
            epe: row.epe,
            ene: row.ene,
            pfe: row.pfe,
            basel_ee: row.basel_ee,
            basel_eee: row.basel_eee,
        });
    }

    ensure_finite(&[
        ("portfolio_t0_npv", portfolio_t0_npv),
        ("cva", port_xva.cva),
        ("peak_epe", port_xva.peak_epe),
        ("peak_ene", port_xva.peak_ene),
        ("peak_pfe", port_xva.peak_pfe),
        ("basel_epe", portfolio_profile.basel_epe),
        ("basel_eepe", portfolio_profile.basel_eepe),
        ("sum_standalone_cva", sum_standalone_cva),
        ("netting_benefit_cva", netting_benefit_cva),
        ("netting_benefit_pct", netting_benefit_pct),
    ])?;
    if let (Some(dva), Some(bcva)) = (port_xva.dva, port_xva.bilateral_cva) {
        ensure_finite(&[("dva", dva), ("bilateral_cva", bcva)])?;
    }

    Ok(ComputePortfolioXvaOutput {
        evaluation_date: params.evaluation_date,
        base_currency: params.base_currency,
        netting_enabled: params.netting_enabled,
        num_paths: n_paths,
        num_grid_dates: n_dates,
        portfolio_t0_npv,
        cva: port_xva.cva,
        dva: port_xva.dva,
        bilateral_cva: port_xva.bilateral_cva,
        peak_epe: port_xva.peak_epe,
        peak_ene: port_xva.peak_ene,
        peak_pfe: port_xva.peak_pfe,
        basel_epe: portfolio_profile.basel_epe,
        basel_eepe: portfolio_profile.basel_eepe,
        sum_standalone_cva,
        netting_benefit_cva,
        netting_benefit_pct,
        exposure_profile,
        trade_summaries,
    })
}

// ---------------------------------------------------------------------------
// Market & Model Builders
// ---------------------------------------------------------------------------

struct DynCurveHandle {
    inner: Arc<DynamicYieldTermStructure>,
    as_trait: Arc<dyn YieldTermStructure>,
}

impl DynCurveHandle {
    fn update(&self, new_curve: Arc<dyn YieldTermStructure>) -> Result<(), rustingale::QlError> {
        self.inner.update(new_curve)
    }

    fn as_trait(&self) -> Arc<dyn YieldTermStructure> {
        Arc::clone(&self.as_trait)
    }
}

fn resolve_currencies(
    params: &ComputePortfolioXvaParams,
    cache: &CurveCache,
) -> Result<(Vec<ResolvedCurrency>, HashMap<CurrencyKind, usize>), String> {
    // Place `base_currency` at index 0 to establish the domestic bank-account numeraire.
    let mut ordered = Vec::with_capacity(params.curves.len());
    if let Some(base) = params.curves.iter().find(|c| c.currency == params.base_currency) {
        ordered.push(base);
    }
    for c in &params.curves {
        if c.currency != params.base_currency {
            ordered.push(c);
        }
    }

    let mut resolved = Vec::with_capacity(ordered.len());
    let mut map = HashMap::with_capacity(ordered.len());
    for (idx, c) in ordered.into_iter().enumerate() {
        let (yts, _ref_date) = c.discount_curve.resolve(cache)?;
        map.insert(c.currency, idx);
        resolved.push(ResolvedCurrency {
            kind: c.currency,
            yts,
            lgm_sigma: c.lgm_sigma,
            lgm_kappa: c.lgm_kappa,
            fx_spot: c.fx_spot,
            fx_vol: c.fx_vol,
        });
    }
    Ok((resolved, map))
}

fn resolve_equities(
    params: &ComputePortfolioXvaParams,
    ccy_map: &HashMap<CurrencyKind, usize>,
) -> Result<(Vec<ResolvedEquity>, HashMap<String, usize>), String> {
    let mut resolved = Vec::with_capacity(params.equities.len());
    let mut map = HashMap::with_capacity(params.equities.len());
    for (idx, eq) in params.equities.iter().enumerate() {
        let &ccy_idx = ccy_map
            .get(&eq.currency)
            .ok_or_else(|| format!("Currency {:?} not found.", eq.currency))?;
        map.insert(eq.underlying_id.clone(), idx);
        resolved.push(ResolvedEquity {
            id: eq.underlying_id.clone(),
            ccy_idx,
            spot: eq.spot,
            vol: eq.volatility,
            div_yield: eq.dividend_yield,
        });
    }
    Ok((resolved, map))
}

fn resolve_credit_curve(
    spec: &CreditCurveInput,
    eval_date: Date,
    cache: &CurveCache,
) -> Result<(Arc<dyn DefaultProbabilityTermStructure>, f64), String> {
    let dc = DayCountKind::Actual365Fixed.into_day_counter();
    match spec {
        CreditCurveInput::Cached {
            credit_curve_id,
            recovery_rate,
        } => {
            let curve = cache.get_credit_curve(credit_curve_id).ok_or_else(|| {
                format!("Credit curve '{credit_curve_id}' was not found or expired.")
            })?;
            Ok((curve, *recovery_rate))
        }
        CreditCurveInput::FlatHazard {
            hazard_rate_decimal,
            recovery_rate,
        } => {
            let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(*hazard_rate_decimal));
            let mut curve = FlatHazardRate::with_quote(eval_date, quote, dc);
            curve.enable_extrapolation();
            Ok((Arc::new(curve), *recovery_rate))
        }
        CreditCurveInput::FlatSpread {
            spread_bps,
            recovery_rate,
        } => {
            let lambda = (*spread_bps / 10_000.0) / (1.0 - *recovery_rate);
            let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(lambda));
            let mut curve = FlatHazardRate::with_quote(eval_date, quote, dc);
            curve.enable_extrapolation();
            Ok((Arc::new(curve), *recovery_rate))
        }
    }
}

fn build_cross_asset_model(
    eval_date: Date,
    currencies: &[ResolvedCurrency],
    equities: &[ResolvedEquity],
    corr_specs: &[FactorCorrelationSpec],
) -> Result<Arc<CrossAssetModel>, String> {
    let mut params = Vec::with_capacity(currencies.len() * 2 - 1 + equities.len());
    let mut factor_lookup: HashMap<(FactorKind, String), usize> = HashMap::new();

    // 1. IR LGM1F parametrizations
    for (idx, c) in currencies.iter().enumerate() {
        let code = format!("{:?}", c.kind);
        factor_lookup.insert((FactorKind::Ir, code), idx);
        let p = IrLgm1fConstantParametrization::new(
            c.kind.into_ql_currency(),
            Arc::clone(&c.yts),
            c.lgm_sigma,
            c.lgm_kappa,
            None,
        )
        .map_err(|e| format!("IR LGM parametrization failed for {:?}: {e}", c.kind))?;
        params.push(CamParametrization::IrLgm1f(Box::new(p)));
    }

    // 2. FX BS parametrizations (for non-base currencies)
    let base_fx_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let mut fx_quotes: Vec<Arc<dyn Quote>> = Vec::with_capacity(currencies.len());
    fx_quotes.push(Arc::clone(&base_fx_quote));
    let mut next_factor = currencies.len();
    for c in currencies.iter().skip(1) {
        let spot = c.fx_spot.ok_or("Missing FX spot for non-base currency")?;
        let fx_q: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
        fx_quotes.push(Arc::clone(&fx_q));
        let code = format!("{:?}", c.kind);
        factor_lookup.insert((FactorKind::Fx, code), next_factor);
        next_factor += 1;
        let p = FxBsPiecewiseConstantParametrization::new(
            c.kind.into_ql_currency(),
            fx_q,
            vec![],
            &[c.fx_vol],
            None,
        )
        .map_err(|e| format!("FX BS parametrization failed for {:?}: {e}", c.kind))?;
        params.push(CamParametrization::FxBs(Box::new(p)));
    }

    // 3. EQ BS parametrizations
    let dc_a365 = DayCountKind::Actual365Fixed.into_day_counter();
    for eq in equities {
        factor_lookup.insert((FactorKind::Eq, eq.id.clone()), next_factor);
        next_factor += 1;
        let eq_spot_q: Arc<dyn Quote> = Arc::new(SimpleQuote::new(eq.spot));
        let div_curve: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(eval_date, eq.div_yield, dc_a365.clone())
                .map_err(|e| format!("Equity dividend curve failed: {e}"))?,
        );
        let p = EqBsPiecewiseConstantParametrization::new(
            currencies[eq.ccy_idx].kind.into_ql_currency(),
            eq.id.clone(),
            eq_spot_q,
            Arc::clone(&fx_quotes[eq.ccy_idx]),
            vec![],
            &[eq.vol],
            Arc::clone(&currencies[eq.ccy_idx].yts),
            div_curve,
            None,
        )
        .map_err(|e| format!("EQ BS parametrization failed for '{}': {e}", eq.id))?;
        params.push(CamParametrization::EqBs(Box::new(p)));
    }

    let corr = if corr_specs.is_empty() {
        None
    } else {
        let mut mat = Matrix::identity(next_factor);
        for spec in corr_specs {
            let key_a = (spec.factor_a.kind, spec.factor_a.id.to_ascii_uppercase());
            let key_b = (spec.factor_b.kind, spec.factor_b.id.to_ascii_uppercase());
            let idx_a = factor_lookup
                .get(&(spec.factor_a.kind, spec.factor_a.id.clone()))
                .or_else(|| factor_lookup.get(&key_a))
                .ok_or_else(|| {
                    format!(
                        "Correlation references unknown factor ({:?}, '{}').",
                        spec.factor_a.kind, spec.factor_a.id
                    )
                })?;
            let idx_b = factor_lookup
                .get(&(spec.factor_b.kind, spec.factor_b.id.clone()))
                .or_else(|| factor_lookup.get(&key_b))
                .ok_or_else(|| {
                    format!(
                        "Correlation references unknown factor ({:?}, '{}').",
                        spec.factor_b.kind, spec.factor_b.id
                    )
                })?;
            if idx_a != idx_b {
                mat[(*idx_a, *idx_b)] = spec.correlation;
                mat[(*idx_b, *idx_a)] = spec.correlation;
            }
        }
        Some(mat)
    };

    let cam = CrossAssetModel::new(
        params,
        corr,
        SalvagingAlgorithm::Spectral,
        IrMeasure::Lgm,
        Discretization::Exact,
        None,
        true,
    )
    .map_err(|e| format!("CrossAssetModel construction failed: {e}"))?;
    Ok(Arc::new(cam))
}

fn build_t0_sim_curves(
    cam: &CrossAssetModel,
    eval_date: Date,
    currencies: &[ResolvedCurrency],
) -> Result<Vec<Arc<dyn YieldTermStructure>>, String> {
    let null_cal = Calendar::new(NullCalendar::new());
    let dc_isda = DayCountKind::ActualActualISDA.into_day_counter();
    let tenors = CrossAssetModelScenarioGenerator::default_sim_tenors()
        .map_err(|e| format!("Default sim tenors failed: {e}"))?;
    let mut out = Vec::with_capacity(currencies.len());
    for (idx, c) in currencies.iter().enumerate() {
        let param = cam
            .ir_lgm1f(idx)
            .map_err(|e| format!("Missing LGM1F param for ccy {idx}: {e}"))?;
        let sim_c = build_lgm_simulated_discount_curve(
            eval_date,
            0.0,
            0.0,
            param,
            c.yts.as_ref(),
            &tenors,
            &null_cal,
            &dc_isda,
            true,
        )
        .map_err(|e| format!("Failed t0 sim curve build: {e}"))?;
        out.push(Arc::new(sim_c) as Arc<dyn YieldTermStructure>);
    }
    Ok(out)
}

struct DynCurrencyHandles {
    curves: Vec<DynCurveHandle>,
    ibors: Vec<Arc<IborIndex>>,
    fixings: Vec<FixingHistory>,
}

fn build_dynamic_curve_handles(
    currencies: &[ResolvedCurrency],
    t0_sim_curves: &[Arc<dyn YieldTermStructure>],
) -> Result<DynCurrencyHandles, String> {
    let mut curves = Vec::with_capacity(currencies.len());
    let mut ibors = Vec::with_capacity(currencies.len());
    let mut fixings = Vec::with_capacity(currencies.len());
    let tenor_6m = Period::new(6, TimeUnit::Months);

    for (idx, c) in currencies.iter().enumerate() {
        let inner = Arc::new(DynamicYieldTermStructure::new(
            Arc::clone(&t0_sim_curves[idx]),
            true,
        ));
        let as_trait: Arc<dyn YieldTermStructure> = Arc::clone(&inner) as Arc<dyn YieldTermStructure>;
        let fh = FixingHistory::new();
        let raw_ibor = c
            .kind
            .default_ibor_index(tenor_6m, Some(Arc::clone(&as_trait)))?;
        let ibor = Arc::new(raw_ibor.with_fixing_history(fh.clone()));
        curves.push(DynCurveHandle { inner, as_trait });
        ibors.push(ibor);
        fixings.push(fh);
    }
    Ok(DynCurrencyHandles {
        curves,
        ibors,
        fixings,
    })
}

struct SwapBuildSpec<'a> {
    ccy: CurrencyKind,
    swap_side: SwapDirection,
    notional: f64,
    fixed_rate: f64,
    start_date: Date,
    maturity_date: Date,
    fixed_freq: FrequencyKind,
    float_freq: FrequencyKind,
    fixed_dc: DayCountKind,
    float_dc: DayCountKind,
    ibor: &'a Arc<IborIndex>,
}

fn build_built_swap(spec: &SwapBuildSpec<'_>) -> Result<BuiltSwap, String> {
    let cal = spec.ccy.default_calendar();
    let fixed_sched = Schedule::new(
        spec.start_date,
        spec.maturity_date,
        Period::from_frequency(spec.fixed_freq.into_ql()).map_err(|e| e.to_string())?,
        cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Invalid fixed schedule: {e}"))?;

    let float_sched = Schedule::new(
        spec.start_date,
        spec.maturity_date,
        Period::from_frequency(spec.float_freq.into_ql()).map_err(|e| e.to_string())?,
        cal,
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Invalid floating schedule: {e}"))?;

    let mut fixing_dates = BTreeSet::new();
    for w in float_sched.dates().windows(2) {
        if let Ok(fd) = spec.ibor.fixing_date(w[0]) {
            fixing_dates.insert(fd);
        }
    }

    let swap = VanillaSwap::new(VanillaSwapTerms {
        swap_type: spec.swap_side.into_ql(),
        nominal: spec.notional,
        fixed_schedule: fixed_sched,
        fixed_rate: spec.fixed_rate,
        fixed_day_count: spec.fixed_dc.into_day_counter(),
        floating_schedule: float_sched,
        ibor_index: Arc::clone(spec.ibor),
        spread: 0.0,
        floating_day_count: spec.float_dc.into_day_counter(),
        payment_convention: Some(BusinessDayConvention::ModifiedFollowing),
        use_indexed_coupons: None,
    })
    .map_err(|e| format!("Invalid VanillaSwap: {e}"))?;

    Ok(BuiltSwap {
        swap,
        ibor: Arc::clone(spec.ibor),
        fixing_dates,
    })
}

fn compile_portfolio(
    params: &ComputePortfolioXvaParams,
    eval_date: Date,
    currencies: &[ResolvedCurrency],
    ccy_map: &HashMap<CurrencyKind, usize>,
    eq_map: &HashMap<String, usize>,
    ibors: &[Arc<IborIndex>],
) -> Result<(Vec<CompiledTrade>, BTreeSet<Date>, Date), String> {
    let mut compiled = Vec::with_capacity(params.trades.len());
    let mut mandatory = BTreeSet::new();
    let mut max_mat = eval_date;

    for pt in &params.trades {
        let mat = to_ql_date(pt.instrument.maturity_naive())?;
        if mat > max_mat {
            max_mat = mat;
        }
        mandatory.insert(mat);

        match &pt.instrument {
            PortfolioInstrument::InterestRateSwap {
                currency,
                side,
                notional,
                fixed_rate,
                start_date,
                fixed_frequency,
                float_frequency,
                fixed_day_count,
                float_day_count,
                ..
            } => {
                let ccy_idx = ccy_map[currency];
                let start = match start_date {
                    Some(d) => to_ql_date(*d)?,
                    None => eval_date,
                };
                let built = build_built_swap(&SwapBuildSpec {
                    ccy: *currency,
                    swap_side: *side,
                    notional: *notional,
                    fixed_rate: *fixed_rate,
                    start_date: start,
                    maturity_date: mat,
                    fixed_freq: *fixed_frequency,
                    float_freq: *float_frequency,
                    fixed_dc: *fixed_day_count,
                    float_dc: *float_day_count,
                    ibor: &ibors[ccy_idx],
                })?;
                compiled.push(CompiledTrade::Swap {
                    ccy_idx,
                    maturity: mat,
                    built,
                });
            }
            PortfolioInstrument::FxForward {
                foreign_currency,
                side,
                foreign_notional,
                strike,
                ..
            } => {
                let ccy_idx = ccy_map[foreign_currency];
                compiled.push(CompiledTrade::FxForward {
                    ccy_idx,
                    sign: side.sign(),
                    notional: *foreign_notional,
                    strike: *strike,
                    maturity: mat,
                });
            }
            PortfolioInstrument::FxOption {
                foreign_currency,
                option_type,
                position,
                foreign_notional,
                strike,
                ..
            } => {
                let ccy_idx = ccy_map[foreign_currency];
                compiled.push(CompiledTrade::FxOption {
                    ccy_idx,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    notional: *foreign_notional,
                    strike: *strike,
                    fx_vol: currencies[ccy_idx].fx_vol,
                    maturity: mat,
                });
            }
            PortfolioInstrument::EuropeanEquityOption {
                underlying_id,
                option_type,
                position,
                quantity,
                strike,
                ..
            } => {
                let eq_idx = eq_map[underlying_id];
                compiled.push(CompiledTrade::EuropeanEq {
                    eq_idx,
                    ccy_idx: params_eq_ccy(eq_idx, ccy_map, &params.equities),
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    qty: *quantity,
                    strike: *strike,
                    vol: params.equities[eq_idx].volatility,
                    div_yield: params.equities[eq_idx].dividend_yield,
                    maturity: mat,
                });
            }
            PortfolioInstrument::BarrierEquityOption {
                underlying_id,
                option_type,
                position,
                barrier_type,
                quantity,
                strike,
                barrier_level,
                rebate,
                ..
            } => {
                let eq_idx = eq_map[underlying_id];
                let bt = match barrier_type {
                    BarrierKind::DownIn => BarrierType::DownIn,
                    BarrierKind::UpIn => BarrierType::UpIn,
                    BarrierKind::DownOut => BarrierType::DownOut,
                    BarrierKind::UpOut => BarrierType::UpOut,
                };
                compiled.push(CompiledTrade::BarrierEq {
                    eq_idx,
                    ccy_idx: params_eq_ccy(eq_idx, ccy_map, &params.equities),
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    barrier_type: bt,
                    qty: *quantity,
                    strike: *strike,
                    barrier: *barrier_level,
                    rebate: *rebate,
                    vol: params.equities[eq_idx].volatility,
                    div_yield: params.equities[eq_idx].dividend_yield,
                    maturity: mat,
                });
            }
            PortfolioInstrument::AsianEquityOption {
                underlying_id,
                option_type,
                position,
                average_type,
                quantity,
                strike,
                fixing_dates,
                ..
            } => {
                let eq_idx = eq_map[underlying_id];
                let avg_type = match average_type {
                    AsianAverageKind::Arithmetic => AverageType::Arithmetic,
                    AsianAverageKind::Geometric => AverageType::Geometric,
                };
                let ql_fixings = if fixing_dates.is_empty() {
                    generate_default_fixings(eval_date, mat, &params.grid_tenor)?
                } else {
                    fixing_dates
                        .iter()
                        .map(|d| to_ql_date(*d))
                        .collect::<Result<Vec<_>, _>>()?
                };
                for &fd in &ql_fixings {
                    mandatory.insert(fd);
                }
                compiled.push(CompiledTrade::AsianEq {
                    eq_idx,
                    ccy_idx: params_eq_ccy(eq_idx, ccy_map, &params.equities),
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    avg_type,
                    qty: *quantity,
                    strike: *strike,
                    vol: params.equities[eq_idx].volatility,
                    div_yield: params.equities[eq_idx].dividend_yield,
                    fixing_dates: ql_fixings,
                    maturity: mat,
                });
            }
            PortfolioInstrument::LookbackEquityOption {
                underlying_id,
                option_type,
                position,
                style,
                quantity,
                strike,
                ..
            } => {
                let eq_idx = eq_map[underlying_id];
                compiled.push(CompiledTrade::LookbackEq {
                    eq_idx,
                    ccy_idx: params_eq_ccy(eq_idx, ccy_map, &params.equities),
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    style: *style,
                    qty: *quantity,
                    strike: *strike,
                    vol: params.equities[eq_idx].volatility,
                    div_yield: params.equities[eq_idx].dividend_yield,
                    maturity: mat,
                });
            }
            PortfolioInstrument::BermudanSwaption {
                currency,
                swap_side,
                position,
                notional,
                fixed_rate,
                exercise_dates,
                settlement,
                fixed_frequency,
                float_frequency,
                fixed_day_count,
                float_day_count,
                ..
            } => {
                let ccy_idx = ccy_map[currency];
                let ql_ex_dates = exercise_dates
                    .iter()
                    .map(|d| to_ql_date(*d))
                    .collect::<Result<Vec<_>, _>>()?;
                for &d in &ql_ex_dates {
                    mandatory.insert(d);
                }
                let start = ql_ex_dates[0];
                let built = build_built_swap(&SwapBuildSpec {
                    ccy: *currency,
                    swap_side: *swap_side,
                    notional: *notional,
                    fixed_rate: *fixed_rate,
                    start_date: start,
                    maturity_date: mat,
                    fixed_freq: *fixed_frequency,
                    float_freq: *float_frequency,
                    fixed_dc: *fixed_day_count,
                    float_dc: *float_day_count,
                    ibor: &ibors[ccy_idx],
                })?;
                compiled.push(CompiledTrade::Bermudan {
                    ccy_idx,
                    pos_sign: position.sign(),
                    settlement: *settlement,
                    exercise_dates: ql_ex_dates,
                    maturity: mat,
                    built,
                });
            }
        }
    }
    Ok((compiled, mandatory, max_mat))
}

fn params_eq_ccy(
    eq_idx: usize,
    ccy_map: &HashMap<CurrencyKind, usize>,
    equities: &[EquityMarketSpec],
) -> usize {
    ccy_map[&equities[eq_idx].currency]
}

fn generate_default_fixings(
    eval_date: Date,
    maturity: Date,
    grid_tenor: &str,
) -> Result<Vec<Date>, String> {
    let step = parse_tenor(grid_tenor)?;
    let cal = Calendar::new(NullCalendar::new());
    let mut dates = Vec::new();
    let mut k = 1_i32;
    loop {
        let next = cal
            .advance(
                eval_date,
                k * step.length(),
                step.units(),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .map_err(|e| format!("Failed generating fixing date: {e}"))?;
        if next >= maturity || dates.len() >= 119 {
            dates.push(maturity);
            break;
        }
        dates.push(next);
        k += 1;
    }
    Ok(dates)
}

fn build_simulation_grid(
    eval_date: Date,
    max_maturity: Date,
    grid_tenor: &str,
    mandatory_dates: &BTreeSet<Date>,
) -> Result<DateGrid, String> {
    let step = parse_tenor(grid_tenor)?;
    let cal = Calendar::new(NullCalendar::new());
    let mut all_dates: BTreeSet<Date> = BTreeSet::new();
    let mut k = 1_i32;
    loop {
        let d = cal
            .advance(
                eval_date,
                k * step.length(),
                step.units(),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .map_err(|e| format!("Failed advancing simulation grid: {e}"))?;
        if d >= max_maturity {
            all_dates.insert(max_maturity);
            break;
        }
        all_dates.insert(d);
        k += 1;
    }
    for &d in mandatory_dates {
        if d > eval_date && d <= max_maturity {
            all_dates.insert(d);
        }
    }
    let vec_dates: Vec<Date> = all_dates.into_iter().collect();
    DateGrid::from_dates(
        eval_date,
        vec_dates,
        cal,
        DayCountKind::ActualActualISDA.into_day_counter(),
    )
    .map_err(|e| format!("DateGrid construction failed: {e}"))
}

// ---------------------------------------------------------------------------
// Path-Dependent State & Pricing Evaluators
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum PathTracker {
    None,
    Barrier {
        hit: bool,
    },
    Asian {
        past_count: usize,
        running_acc: f64,
        next_idx: usize,
    },
    Lookback {
        s_min: f64,
        s_max: f64,
    },
}

pub(crate) fn is_barrier_hit(bt: BarrierType, spot: f64, barrier: f64) -> bool {
    match bt {
        BarrierType::DownIn | BarrierType::DownOut => spot <= barrier,
        BarrierType::UpIn | BarrierType::UpOut => spot >= barrier,
    }
}

fn init_path_tracker(tr: &CompiledTrade, equities: &[ResolvedEquity]) -> PathTracker {
    match tr {
        CompiledTrade::BarrierEq {
            eq_idx,
            barrier_type,
            barrier,
            ..
        } => PathTracker::Barrier {
            hit: is_barrier_hit(*barrier_type, equities[*eq_idx].spot, *barrier),
        },
        CompiledTrade::AsianEq { avg_type, .. } => PathTracker::Asian {
            past_count: 0,
            running_acc: avg_type.empty_accumulator(),
            next_idx: 0,
        },
        CompiledTrade::LookbackEq { eq_idx, .. } => {
            let s0 = equities[*eq_idx].spot;
            PathTracker::Lookback {
                s_min: s0,
                s_max: s0,
            }
        }
        _ => PathTracker::None,
    }
}

fn seed_initial_swap_fixings(trades: &[CompiledTrade], eval_date: Date) -> Result<(), String> {
    for tr in trades {
        let (CompiledTrade::Swap { built, .. } | CompiledTrade::Bermudan { built, .. }) = tr
        else {
            continue;
        };
        let mut spot_d = eval_date;
        for _ in 0..10 {
            if built.ibor.is_valid_fixing_date(spot_d) {
                break;
            }
            spot_d = spot_d
                .checked_add_days(1)
                .map_err(|e| format!("Date overflow seeding initial fixing: {e}"))?;
        }
        let spot_rate = built
            .ibor
            .forecast_fixing(spot_d)
            .map_err(|e| format!("Initial IBOR fixing forecast failed: {e}"))?;
        let name = built.ibor.name();
        for &fd in built.fixing_dates.range(..=eval_date) {
            built
                .ibor
                .fixing_history()
                .add_fixing(&name, fd, spot_rate, |_| true, true)
                .map_err(|e| format!("Failed recording initial fixing: {e}"))?;
        }
    }
    Ok(())
}

fn reset_path_trackers(
    trackers: &mut [PathTracker],
    trades: &[CompiledTrade],
    equities: &[ResolvedEquity],
) {
    for (trk, tr) in trackers.iter_mut().zip(trades.iter()) {
        *trk = init_path_tracker(tr, equities);
    }
}

fn black76_option_price(
    fwd: f64,
    strike: f64,
    df: f64,
    vol: f64,
    tau: f64,
    opt_type: rustingale::OptionType,
) -> f64 {
    let theta = match opt_type {
        rustingale::OptionType::Call => 1.0,
        rustingale::OptionType::Put => -1.0,
    };
    if tau <= 1e-12 || vol <= 1e-12 {
        return df * (theta * (fwd - strike)).max(0.0);
    }
    let sd = vol * tau.sqrt();
    let d1 = (fwd / strike).ln() / sd + 0.5 * sd;
    let d2 = d1 - sd;
    let n = CumulativeNormalDistribution::standard();
    df * (theta * (fwd * n.value(theta * d1) - strike * n.value(theta * d2)))
}

pub(crate) fn black_bsm_price(
    spot: f64,
    strike: f64,
    df_ccy: f64,
    div_yield: f64,
    vol: f64,
    tau: f64,
    opt_type: rustingale::OptionType,
) -> f64 {
    let fwd = spot * (-div_yield * tau).exp() / df_ccy.max(1e-12);
    black76_option_price(fwd, strike, df_ccy, vol, tau, opt_type)
}

pub(crate) fn garman_kohlhagen_price(
    fx_spot: f64,
    strike: f64,
    df_dom: f64,
    df_for: f64,
    vol: f64,
    tau: f64,
    opt_type: rustingale::OptionType,
) -> f64 {
    let fwd = fx_spot * df_for / df_dom.max(1e-12);
    black76_option_price(fwd, strike, df_dom, vol, tau, opt_type)
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs transient simulated BSM process from path market slice"
)]
pub(crate) fn make_sim_bsm_process(
    sim_date: Date,
    spot: f64,
    df_ccy: f64,
    maturity: Date,
    div_yield: f64,
    vol: f64,
    dc: &DayCounter,
    nudge_carry: bool,
) -> Result<Arc<rustingale::models::processes::GeneralizedBlackScholesProcess>, String> {
    let tau = dc.year_fraction(sim_date, maturity).max(1e-8);
    let mut r_sim = -df_ccy.max(1e-12).ln() / tau;
    if nudge_carry && (r_sim - div_yield).abs() < 1e-5 {
        r_sim = if r_sim >= div_yield {
            div_yield + 1e-5
        } else {
            div_yield - 1e-5
        };
    }
    let spot_q: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
    let r_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(sim_date, r_sim, dc.clone())
            .map_err(|e| format!("FlatForward sim r failed: {e}"))?,
    );
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(sim_date, div_yield, dc.clone())
            .map_err(|e| format!("FlatForward sim q failed: {e}"))?,
    );
    let vol_ts = Arc::new(BlackConstantVol::new(
        sim_date,
        Calendar::new(NullCalendar::new()),
        vol,
        dc.clone(),
    ));
    Ok(Arc::new(
        BlackScholesMertonProcess::new(spot_q, q_ts, r_ts, vol_ts).into_inner(),
    ))
}

pub(crate) fn vanilla_intrinsic(spot: f64, strike: f64, opt_type: rustingale::OptionType) -> f64 {
    match opt_type {
        rustingale::OptionType::Call => (spot - strike).max(0.0),
        rustingale::OptionType::Put => (strike - spot).max(0.0),
    }
}

fn evaluate_trade_t0(
    tr: &CompiledTrade,
    eval_date: Date,
    currencies: &[ResolvedCurrency],
    equities: &[ResolvedEquity],
    dyn_curves: &[DynCurveHandle],
) -> Result<f64, String> {
    let dc = DayCountKind::Actual365Fixed.into_day_counter();
    match tr {
        CompiledTrade::Swap { ccy_idx, built, .. } => {
            let fx = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let npv = DiscountingSwapEngine::new(dyn_curves[*ccy_idx].as_trait(), eval_date)
                .with_include_settlement_date_flows(true)
                .calculate(&built.swap)
                .map_err(|e| format!("t0 swap pricing failed: {e}"))?
                .value;
            Ok(npv * fx)
        }
        CompiledTrade::FxForward {
            ccy_idx,
            sign,
            notional,
            strike,
            maturity,
        } => {
            let df_dom = currencies[0]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let df_for = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            Ok(*sign * *notional * (fx0 * df_for - *strike * df_dom))
        }
        CompiledTrade::FxOption {
            ccy_idx,
            opt_type,
            pos_sign,
            notional,
            strike,
            fx_vol,
            maturity,
        } => {
            let df_dom = currencies[0]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let df_for = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let tau = dc.year_fraction(eval_date, *maturity);
            Ok(*pos_sign * *notional * garman_kohlhagen_price(fx0, *strike, df_dom, df_for, *fx_vol, tau, *opt_type))
        }
        CompiledTrade::EuropeanEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            qty,
            strike,
            vol,
            div_yield,
            maturity,
        } => {
            let df_ccy = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let s0 = equities[*eq_idx].spot;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let tau = dc.year_fraction(eval_date, *maturity);
            Ok(*pos_sign * *qty * fx0 * black_bsm_price(s0, *strike, df_ccy, *div_yield, *vol, tau, *opt_type))
        }
        CompiledTrade::BarrierEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            barrier_type,
            qty,
            strike,
            barrier,
            rebate,
            vol,
            div_yield,
            maturity,
        } => {
            let s0 = equities[*eq_idx].spot;
            let df_ccy = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let tau = dc.year_fraction(eval_date, *maturity);
            let unit_val = if is_barrier_hit(*barrier_type, s0, *barrier) {
                match barrier_type {
                    BarrierType::DownOut | BarrierType::UpOut => *rebate * df_ccy,
                    BarrierType::DownIn | BarrierType::UpIn => {
                        black_bsm_price(s0, *strike, df_ccy, *div_yield, *vol, tau, *opt_type)
                    }
                }
            } else {
                let proc =
                    make_sim_bsm_process(eval_date, s0, df_ccy, *maturity, *div_yield, *vol, &dc, false)?;
                let opt = BarrierOption::new(
                    *barrier_type,
                    *barrier,
                    *rebate,
                    PlainVanillaPayoff::new(*opt_type, *strike),
                    Exercise::european(*maturity),
                );
                AnalyticBarrierEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("t0 AnalyticBarrierEngine failed: {e}"))?
                    .value
            };
            Ok(*pos_sign * *qty * fx0 * unit_val)
        }
        CompiledTrade::AsianEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            avg_type,
            qty,
            strike,
            vol,
            div_yield,
            fixing_dates,
            maturity,
        } => {
            let s0 = equities[*eq_idx].spot;
            let df_ccy = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let proc =
                make_sim_bsm_process(eval_date, s0, df_ccy, *maturity, *div_yield, *vol, &dc, false)?;
            let opt = DiscreteAveragingAsianOption::seasoned(
                *avg_type,
                avg_type.empty_accumulator(),
                0,
                fixing_dates.clone(),
                PlainVanillaPayoff::new(*opt_type, *strike),
                Exercise::european(*maturity),
            )
            .map_err(|e| format!("t0 Asian construction failed: {e}"))?;
            let unit_val = match avg_type {
                AverageType::Arithmetic => TurnbullWakemanAsianEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("t0 TurnbullWakemanAsianEngine failed: {e}"))?
                    .value,
                AverageType::Geometric => {
                    AnalyticDiscreteGeometricAveragePriceAsianEngine::new(proc)
                        .calculate(&opt)
                        .map_err(|e| format!("t0 GeometricAsianEngine failed: {e}"))?
                        .value
                }
            };
            Ok(*pos_sign * *qty * fx0 * unit_val)
        }
        CompiledTrade::LookbackEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            style,
            qty,
            strike,
            vol,
            div_yield,
            maturity,
        } => {
            let s0 = equities[*eq_idx].spot;
            let df_ccy = currencies[*ccy_idx]
                .yts
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let fx0 = currencies[*ccy_idx].fx_spot.unwrap_or(1.0);
            let proc =
                make_sim_bsm_process(eval_date, s0, df_ccy, *maturity, *div_yield, *vol, &dc, true)?;
            let ex = Exercise::european(*maturity);
            let unit_val = match style {
                LookbackStyle::FixedStrike => {
                    let k = strike.ok_or("Missing FixedStrike lookback strike")?;
                    let opt = ContinuousFixedLookbackOption::new(
                        s0,
                        PlainVanillaPayoff::new(*opt_type, k),
                        ex,
                    )
                    .map_err(|e| format!("t0 FixedLookback failed: {e}"))?;
                    AnalyticContinuousFixedLookbackEngine::new(proc)
                        .calculate(&opt)
                        .map_err(|e| format!("t0 FixedLookbackEngine failed: {e}"))?
                        .value
                }
                LookbackStyle::FloatingStrike => {
                    let opt = ContinuousFloatingLookbackOption::new(s0, *opt_type, ex)
                        .map_err(|e| format!("t0 FloatingLookback failed: {e}"))?;
                    AnalyticContinuousFloatingLookbackEngine::new(proc)
                        .calculate(&opt)
                        .map_err(|e| format!("t0 FloatingLookbackEngine failed: {e}"))?
                        .value
                }
            };
            Ok(*pos_sign * *qty * fx0 * unit_val)
        }
        CompiledTrade::Bermudan { .. } => Ok(0.0),
    }
}

fn evaluate_trade_step(
    tr: &CompiledTrade,
    tracker: &mut PathTracker,
    step: &rustingale::ore::simulation::ScenarioStep,
    sim_curves: &[Arc<dyn YieldTermStructure>],
    dyn_curves: &[DynCurveHandle],
    dc: &DayCounter,
) -> Result<f64, String> {
    let sim_date = step.date;
    let fx_for = |ccy_idx: usize| -> f64 {
        if ccy_idx == 0 {
            1.0
        } else {
            step.fx_spots[ccy_idx - 1]
        }
    };

    match tr {
        CompiledTrade::Swap {
            ccy_idx,
            maturity,
            built,
        } => {
            if sim_date >= *maturity {
                return Ok(0.0);
            }
            let npv = DiscountingSwapEngine::new(dyn_curves[*ccy_idx].as_trait(), sim_date)
                .with_include_settlement_date_flows(true)
                .calculate(&built.swap)
                .map_err(|e| format!("Simulated swap pricing failed: {e}"))?
                .value;
            Ok(npv * fx_for(*ccy_idx))
        }
        CompiledTrade::FxForward {
            ccy_idx,
            sign,
            notional,
            strike,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let fx = fx_for(*ccy_idx);
            if sim_date == *maturity {
                return Ok(*sign * *notional * (fx - *strike));
            }
            let df_dom = sim_curves[0]
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let df_for = sim_curves[*ccy_idx]
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            Ok(*sign * *notional * (fx * df_for - *strike * df_dom))
        }
        CompiledTrade::FxOption {
            ccy_idx,
            opt_type,
            pos_sign,
            notional,
            strike,
            fx_vol,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let fx = fx_for(*ccy_idx);
            if sim_date == *maturity {
                return Ok(*pos_sign * *notional * vanilla_intrinsic(fx, *strike, *opt_type));
            }
            let df_dom = sim_curves[0]
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let df_for = sim_curves[*ccy_idx]
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let tau = dc.year_fraction(sim_date, *maturity);
            Ok(*pos_sign
                * *notional
                * garman_kohlhagen_price(fx, *strike, df_dom, df_for, *fx_vol, tau, *opt_type))
        }
        CompiledTrade::EuropeanEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            qty,
            strike,
            vol,
            div_yield,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let s = step.eq_spots[*eq_idx];
            let fx = fx_for(*ccy_idx);
            if sim_date == *maturity {
                return Ok(*pos_sign * *qty * fx * vanilla_intrinsic(s, *strike, *opt_type));
            }
            let df_ccy = sim_curves[*ccy_idx]
                .discount(*maturity, true)
                .map_err(|e| e.to_string())?;
            let tau = dc.year_fraction(sim_date, *maturity);
            Ok(*pos_sign * *qty * fx * black_bsm_price(s, *strike, df_ccy, *div_yield, *vol, tau, *opt_type))
        }
        CompiledTrade::BarrierEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            barrier_type,
            qty,
            strike,
            barrier,
            rebate,
            vol,
            div_yield,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let s = step.eq_spots[*eq_idx];
            let fx = fx_for(*ccy_idx);
            let PathTracker::Barrier { hit } = tracker else {
                return Err("Internal barrier tracker mismatch".into());
            };
            if is_barrier_hit(*barrier_type, s, *barrier) {
                *hit = true;
            }
            let unit_val = if sim_date == *maturity {
                match barrier_type {
                    BarrierType::DownOut | BarrierType::UpOut => {
                        if *hit {
                            *rebate
                        } else {
                            vanilla_intrinsic(s, *strike, *opt_type)
                        }
                    }
                    BarrierType::DownIn | BarrierType::UpIn => {
                        if *hit {
                            vanilla_intrinsic(s, *strike, *opt_type)
                        } else {
                            *rebate
                        }
                    }
                }
            } else {
                let df_ccy = sim_curves[*ccy_idx]
                    .discount(*maturity, true)
                    .map_err(|e| e.to_string())?;
                if *hit {
                    match barrier_type {
                        BarrierType::DownOut | BarrierType::UpOut => *rebate * df_ccy,
                        BarrierType::DownIn | BarrierType::UpIn => {
                            let tau = dc.year_fraction(sim_date, *maturity);
                            black_bsm_price(s, *strike, df_ccy, *div_yield, *vol, tau, *opt_type)
                        }
                    }
                } else {
                    let proc =
                        make_sim_bsm_process(sim_date, s, df_ccy, *maturity, *div_yield, *vol, dc, false)?;
                    let opt = BarrierOption::new(
                        *barrier_type,
                        *barrier,
                        *rebate,
                        PlainVanillaPayoff::new(*opt_type, *strike),
                        Exercise::european(*maturity),
                    );
                    AnalyticBarrierEngine::new(proc)
                        .calculate(&opt)
                        .map_err(|e| format!("AnalyticBarrierEngine sim failed: {e}"))?
                        .value
                }
            };
            Ok(*pos_sign * *qty * fx * unit_val)
        }
        CompiledTrade::AsianEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            avg_type,
            qty,
            strike,
            vol,
            div_yield,
            fixing_dates,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let s = step.eq_spots[*eq_idx];
            let fx = fx_for(*ccy_idx);
            let PathTracker::Asian {
                past_count,
                running_acc,
                next_idx,
            } = tracker
            else {
                return Err("Internal Asian tracker mismatch".into());
            };
            while *next_idx < fixing_dates.len() && fixing_dates[*next_idx] <= sim_date {
                match avg_type {
                    AverageType::Arithmetic => *running_acc += s,
                    AverageType::Geometric => *running_acc *= s,
                }
                *past_count += 1;
                *next_idx += 1;
            }
            let unit_val = if sim_date == *maturity || *next_idx == fixing_dates.len() {
                let avg = if *past_count == 0 {
                    s
                } else {
                    match avg_type {
                        AverageType::Arithmetic => *running_acc / (*past_count as f64),
                        AverageType::Geometric => running_acc.powf(1.0 / (*past_count as f64)),
                    }
                };
                let intrinsic = vanilla_intrinsic(avg, *strike, *opt_type);
                if sim_date == *maturity {
                    intrinsic
                } else {
                    let df_ccy = sim_curves[*ccy_idx]
                        .discount(*maturity, true)
                        .map_err(|e| e.to_string())?;
                    intrinsic * df_ccy
                }
            } else {
                let df_ccy = sim_curves[*ccy_idx]
                    .discount(*maturity, true)
                    .map_err(|e| e.to_string())?;
                let proc =
                    make_sim_bsm_process(sim_date, s, df_ccy, *maturity, *div_yield, *vol, dc, false)?;
                let future_fixings = fixing_dates[*next_idx..].to_vec();
                let opt = DiscreteAveragingAsianOption::seasoned(
                    *avg_type,
                    *running_acc,
                    *past_count,
                    future_fixings,
                    PlainVanillaPayoff::new(*opt_type, *strike),
                    Exercise::european(*maturity),
                )
                .map_err(|e| format!("Simulated Asian build failed: {e}"))?;
                match avg_type {
                    AverageType::Arithmetic => TurnbullWakemanAsianEngine::new(proc)
                        .calculate(&opt)
                        .map_err(|e| format!("TurnbullWakemanAsianEngine sim failed: {e}"))?
                        .value,
                    AverageType::Geometric => {
                        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(proc)
                            .calculate(&opt)
                            .map_err(|e| format!("GeometricAsianEngine sim failed: {e}"))?
                            .value
                    }
                }
            };
            Ok(*pos_sign * *qty * fx * unit_val)
        }
        CompiledTrade::LookbackEq {
            eq_idx,
            ccy_idx,
            opt_type,
            pos_sign,
            style,
            qty,
            strike,
            vol,
            div_yield,
            maturity,
        } => {
            if sim_date > *maturity {
                return Ok(0.0);
            }
            let s = step.eq_spots[*eq_idx];
            let fx = fx_for(*ccy_idx);
            let PathTracker::Lookback { s_min, s_max } = tracker else {
                return Err("Internal Lookback tracker mismatch".into());
            };
            *s_min = s_min.min(s);
            *s_max = s_max.max(s);
            let unit_val = if sim_date == *maturity {
                match (style, opt_type) {
                    (LookbackStyle::FixedStrike, rustingale::OptionType::Call) => {
                        (*s_max - strike.unwrap_or(0.0)).max(0.0)
                    }
                    (LookbackStyle::FixedStrike, rustingale::OptionType::Put) => {
                        (strike.unwrap_or(0.0) - *s_min).max(0.0)
                    }
                    (LookbackStyle::FloatingStrike, rustingale::OptionType::Call) => {
                        (s - *s_min).max(0.0)
                    }
                    (LookbackStyle::FloatingStrike, rustingale::OptionType::Put) => {
                        (*s_max - s).max(0.0)
                    }
                }
            } else {
                let df_ccy = sim_curves[*ccy_idx]
                    .discount(*maturity, true)
                    .map_err(|e| e.to_string())?;
                let proc =
                    make_sim_bsm_process(sim_date, s, df_ccy, *maturity, *div_yield, *vol, dc, true)?;
                let ex = Exercise::european(*maturity);
                match style {
                    LookbackStyle::FixedStrike => {
                        let minmax = match opt_type {
                            rustingale::OptionType::Call => *s_max,
                            rustingale::OptionType::Put => *s_min,
                        };
                        let k = strike.ok_or("Missing FixedStrike lookback strike")?;
                        let opt = ContinuousFixedLookbackOption::new(
                            minmax,
                            PlainVanillaPayoff::new(*opt_type, k),
                            ex,
                        )
                        .map_err(|e| format!("Simulated FixedLookback failed: {e}"))?;
                        AnalyticContinuousFixedLookbackEngine::new(proc)
                            .calculate(&opt)
                            .map_err(|e| format!("FixedLookbackEngine sim failed: {e}"))?
                            .value
                    }
                    LookbackStyle::FloatingStrike => {
                        let minmax = match opt_type {
                            rustingale::OptionType::Call => *s_min,
                            rustingale::OptionType::Put => *s_max,
                        };
                        let opt = ContinuousFloatingLookbackOption::new(minmax, *opt_type, ex)
                            .map_err(|e| format!("Simulated FloatingLookback failed: {e}"))?;
                        AnalyticContinuousFloatingLookbackEngine::new(proc)
                            .calculate(&opt)
                            .map_err(|e| format!("FloatingLookbackEngine sim failed: {e}"))?
                            .value
                    }
                }
            };
            Ok(*pos_sign * *qty * fx * unit_val)
        }
        CompiledTrade::Bermudan { .. } => Err("Bermudan evaluated via AMC pass".into()),
    }
}

// ---------------------------------------------------------------------------
// Longstaff-Schwartz American Monte Carlo for Bermudan Swaptions
// ---------------------------------------------------------------------------

#[expect(clippy::too_many_arguments, reason = "two-pass Longstaff-Schwartz AMC solver writing directly to NpvCube")]
fn solve_bermudan_lsmc(
    trade_idx: usize,
    pos_sign: f64,
    settlement: SwaptionSettlement,
    exercise_dates: &[Date],
    grid_dates: &[Date],
    swap_deflated: &[Vec<f64>],
    x_states: &[Vec<f64>],
    cube: &mut NpvCube,
) -> Result<f64, String> {
    let n_dates = grid_dates.len();
    let n_paths = swap_deflated
        .first()
        .map_or(0, Vec::len);
    if n_paths == 0 || exercise_dates.is_empty() {
        return Ok(0.0);
    }

    let mut ex_indices = Vec::with_capacity(exercise_dates.len());
    for &ed in exercise_dates {
        let idx = grid_dates
            .iter()
            .position(|&d| d == ed)
            .ok_or("Exercise date missing from simulation DateGrid")?;
        ex_indices.push(idx);
    }

    // Backward LSMC induction across exercise dates (in deflated numeraire units).
    let mut future_cf = vec![0.0_f64; n_paths];
    let mut exercised_at: Vec<Option<usize>> = vec![None; n_paths];

    for &ex_idx in ex_indices.iter().rev() {
        let mut xs_itm = Vec::new();
        let mut ys_itm = Vec::new();
        for s in 0..n_paths {
            let imm = swap_deflated[ex_idx][s].max(0.0);
            if imm > 0.0 {
                xs_itm.push(x_states[ex_idx][s]);
                ys_itm.push(future_cf[s]);
            }
        }
        let beta = ols_cubic(&xs_itm, &ys_itm);
        for s in 0..n_paths {
            let imm = swap_deflated[ex_idx][s].max(0.0);
            if imm > 0.0 {
                let cont = eval_cubic(&beta, x_states[ex_idx][s]).max(0.0);
                if imm >= cont {
                    future_cf[s] = imm;
                    exercised_at[s] = Some(ex_idx);
                }
            }
        }
    }

    let t0_deflated = future_cf.iter().sum::<f64>() / (n_paths as f64);

    // Populate cube at every simulation date `j`.
    let last_ex_idx = ex_indices[ex_indices.len() - 1];
    for (date_idx, &_) in grid_dates.iter().enumerate() {
        if date_idx <= last_ex_idx {
            // Regress continuation payoff for paths not yet exercised strictly before `date_idx`.
            let mut xs_alive = Vec::new();
            let mut ys_alive = Vec::new();
            for s in 0..n_paths {
                let not_yet_exercised = exercised_at[s].is_none_or(|ex| ex >= date_idx);
                if not_yet_exercised {
                    xs_alive.push(x_states[date_idx][s]);
                    ys_alive.push(future_cf[s]);
                }
            }
            let beta = ols_cubic(&xs_alive, &ys_alive);
            for s in 0..n_paths {
                let val_deflated = match exercised_at[s] {
                    Some(ex) if ex < date_idx => match settlement {
                        SwaptionSettlement::Physical => swap_deflated[date_idx][s],
                        SwaptionSettlement::Cash => 0.0,
                    },
                    Some(ex) if ex == date_idx => match settlement {
                        SwaptionSettlement::Physical => swap_deflated[date_idx][s],
                        SwaptionSettlement::Cash => swap_deflated[date_idx][s].max(0.0),
                    },
                    _ => eval_cubic(&beta, x_states[date_idx][s]).max(0.0),
                };
                cube.set(trade_idx, date_idx, s, pos_sign * val_deflated)
                    .map_err(|e| format!("Failed writing Bermudan cube entry: {e}"))?;
            }
        } else {
            // Past last exercise date: only physically settled exercised paths hold underlying swap MTM.
            for s in 0..n_paths {
                let val_deflated = match (exercised_at[s], settlement) {
                    (Some(_), SwaptionSettlement::Physical) => swap_deflated[date_idx][s],
                    _ => 0.0,
                };
                cube.set(trade_idx, date_idx, s, pos_sign * val_deflated)
                    .map_err(|e| format!("Failed writing post-exercise Bermudan entry: {e}"))?;
            }
        }
    }

    let _ = n_dates;
    Ok(pos_sign * t0_deflated)
}

fn eval_cubic(beta: &[f64; NUM_BASIS], x: f64) -> f64 {
    let x2 = x * x;
    beta[0] + beta[1] * x + beta[2] * x2 + beta[3] * x2 * x
}

fn ols_cubic(xs: &[f64], ys: &[f64]) -> [f64; NUM_BASIS] {
    if xs.is_empty() {
        return [0.0; NUM_BASIS];
    }
    if xs.len() < NUM_BASIS {
        let mean = ys.iter().sum::<f64>() / (ys.len() as f64);
        return [mean, 0.0, 0.0, 0.0];
    }
    let mut xtx = [[0.0_f64; NUM_BASIS]; NUM_BASIS];
    let mut xty = [0.0_f64; NUM_BASIS];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let x2 = x * x;
        let phi = [1.0, x, x2, x2 * x];
        for i in 0..NUM_BASIS {
            xty[i] += phi[i] * y;
            for j in 0..NUM_BASIS {
                xtx[i][j] += phi[i] * phi[j];
            }
        }
    }
    for (i, row) in xtx.iter_mut().enumerate() {
        row[i] += 1e-10;
    }
    solve_4x4(xtx, xty).unwrap_or_else(|| {
        let mean = ys.iter().sum::<f64>() / (ys.len() as f64);
        [mean, 0.0, 0.0, 0.0]
    })
}

fn solve_4x4(mut a: [[f64; NUM_BASIS]; NUM_BASIS], mut b: [f64; NUM_BASIS]) -> Option<[f64; NUM_BASIS]> {
    for col in 0..NUM_BASIS {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                pivot_row = r;
            }
        }
        if best < 1e-15 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..NUM_BASIS {
            let factor = a[r][col] / diag;
            b[r] -= factor * b[col];
            for c in col..NUM_BASIS {
                a[r][c] -= factor * a[col][c];
            }
        }
    }
    let mut x = [0.0_f64; NUM_BASIS];
    for i in (0..NUM_BASIS).rev() {
        let mut sum = b[i];
        for j in (i + 1)..NUM_BASIS {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}
