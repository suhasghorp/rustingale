//! `compute_historical_var` tool implementing ORE Historical Simulation VaR (`HistSimVar`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::cashflows::{FixedRateLeg, IborLeg, Leg};
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::{
    AnalyticBarrierEngine, AnalyticContinuousFixedLookbackEngine,
    AnalyticContinuousFloatingLookbackEngine, AnalyticDiscreteGeometricAveragePriceAsianEngine,
    TurnbullWakemanAsianEngine,
};
use rustingale::indexes::{FixingHistory, IborIndex, Index, InterestRateIndex};
use rustingale::instruments::{
    AverageType, BarrierOption, BarrierType, ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption, DiscreteAveragingAsianOption, PricingEngine,
};
use rustingale::math::interpolations::{Extrapolator, LogLinear};
use rustingale::ore::market_risk::{
    HistoricalScenarioGenerator, HistoricalScenarioLoader, HistoricalSimulationVarCalculator,
    MarketScenario, ReturnConfiguration, RiskClass, RiskFactorKey, RiskFactorKeyType,
};
use rustingale::ore::simulation::DynamicYieldTermStructure;
use rustingale::termstructures::InterpolatedDiscountCurve;
use rustingale::time::calendars::{JointCalendar, JointCalendarRule, NullCalendar};
use rustingale::{
    BusinessDayConvention, Calendar, Compounding, Date, DateGenerationRule, DayCounter, Exercise,
    OptionType, Period, Schedule, TimeUnit, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::market_store::{MarketDataset, MarketDate};
use crate::resources::{self, DatedResource};
use crate::tools::common::{CalendarKind, CurrencyKind, DayCountKind, FrequencyKind, OptionKind};
use crate::tools::exotic_option::{AsianAverageKind, BarrierKind, LookbackStyle};
use crate::tools::xva_portfolio::{
    FxSide, PositionSide, SwapDirection, black_bsm_price, garman_kohlhagen_price, is_barrier_hit,
    make_sim_bsm_process, validate_finite_range, vanilla_intrinsic,
};
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

// ---------------------------------------------------------------------------
// Input Schema Types
// ---------------------------------------------------------------------------

/// Single historical market snapshot date for inline VaR scenarios.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistoricalMarketSnapshot {
    /// Market date (`YYYY-MM-DD`).
    pub date: NaiveDate,
    /// Zero/discount factor curve pillars per currency matching `pillar_tenors`.
    pub discount_factors: BTreeMap<CurrencyKind, Vec<f64>>,
    /// FX spot rates quoted in `base_currency` per 1 unit of foreign currency.
    #[serde(default)]
    pub fx_spots: BTreeMap<CurrencyKind, f64>,
    /// Equity spot prices keyed by `underlying_id`.
    #[serde(default)]
    pub equity_spots: BTreeMap<String, f64>,
    /// Annualized equity volatilities keyed by `underlying_id`.
    #[serde(default)]
    pub equity_vols: BTreeMap<String, f64>,
    /// Annualized FX volatilities keyed by foreign currency.
    #[serde(default)]
    pub fx_vols: BTreeMap<CurrencyKind, f64>,
}

/// Source of historical market scenarios for `compute_historical_var`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum HistoricalScenarioInput {
    /// Load a simulated historical scenario resource on the server. For today's or a past day's market use
    /// `"latest/historical-scenarios"` or `"<YYYY-MM-DD>/historical-scenarios"` with the same `evaluation_date`
    /// (equity id `SPX`); the fixed example set is `"historical-scenarios/multi-asset-sim"`.
    EmbeddedResource {
        /// Resource suffix or full `rustingale://market-data/...` URI.
        #[serde(default = "default_embedded_resource_id")]
        resource_id: String,
    },
    /// Inline historical time series supplied directly by the caller.
    Inline {
        /// Ordered curve pillar tenors matching each vector in `discount_factors` (e.g., `["3M","1Y","5Y","10Y"]`).
        #[schemars(length(min = 1, max = 30))]
        pillar_tenors: Vec<String>,
        /// Chronological daily snapshots (`2..=1500` dates).
        #[schemars(length(min = 2, max = 1500))]
        snapshots: Vec<HistoricalMarketSnapshot>,
    },
}

fn default_embedded_resource_id() -> String {
    "historical-scenarios/multi-asset-sim".into()
}

#[derive(Debug, Deserialize)]
struct ResourceScenarioFile {
    pillar_tenors: Vec<String>,
    snapshots: Vec<HistoricalMarketSnapshot>,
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

const fn default_true() -> bool {
    true
}

/// Discriminated union of linear and non-linear trades supported by `compute_historical_var`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "instrument_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum HistVarInstrument {
    /// Single-currency fixed-vs-floating interest rate swap.
    InterestRateSwap {
        /// Swap currency.
        currency: CurrencyKind,
        /// `payer` or `receiver`.
        side: SwapDirection,
        /// Swap notional in `currency`.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        notional: f64,
        /// Fixed coupon rate as decimal.
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        fixed_rate: f64,
        /// Effective date (`evaluation_date` if omitted).
        #[serde(default)]
        start_date: Option<NaiveDate>,
        /// Swap maturity date.
        maturity_date: NaiveDate,
        /// Fixed leg frequency (default `Semiannual`).
        #[serde(default = "default_fixed_freq")]
        fixed_frequency: FrequencyKind,
        /// Floating leg frequency (default `Quarterly`).
        #[serde(default = "default_float_freq")]
        float_frequency: FrequencyKind,
        /// Fixed leg day-count convention (default `Thirty360`).
        #[serde(default = "default_fixed_dc")]
        fixed_day_count: DayCountKind,
        /// Floating leg day-count convention (default `Actual360`).
        #[serde(default = "default_float_dc")]
        float_day_count: DayCountKind,
    },
    /// Cross-currency swap with two legs (fixed or floating) and optional notional exchange.
    CrossCurrencySwap {
        /// Currency of the pay leg.
        pay_currency: CurrencyKind,
        /// Pay leg notional in `pay_currency`.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        pay_notional: f64,
        /// Fixed coupon rate for the pay leg (`null` => floating IBOR leg).
        #[serde(default)]
        pay_fixed_rate: Option<f64>,
        /// Spread added to floating pay leg (default `0.0`).
        #[serde(default)]
        pay_spread: f64,
        /// Pay leg frequency (default `Semiannual`).
        #[serde(default = "default_fixed_freq")]
        pay_frequency: FrequencyKind,
        /// Pay leg day count (default `Actual360`).
        #[serde(default = "default_float_dc")]
        pay_day_count: DayCountKind,
        /// Currency of the receive leg.
        receive_currency: CurrencyKind,
        /// Receive leg notional in `receive_currency`.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        receive_notional: f64,
        /// Fixed coupon rate for the receive leg (`null` => floating IBOR leg).
        #[serde(default)]
        receive_fixed_rate: Option<f64>,
        /// Spread added to floating receive leg (default `0.0`).
        #[serde(default)]
        receive_spread: f64,
        /// Receive leg frequency (default `Quarterly`).
        #[serde(default = "default_float_freq")]
        receive_frequency: FrequencyKind,
        /// Receive leg day count (default `Actual360`).
        #[serde(default = "default_float_dc")]
        receive_day_count: DayCountKind,
        /// Effective date (`evaluation_date` if omitted).
        #[serde(default)]
        start_date: Option<NaiveDate>,
        /// Final maturity / exchange date.
        maturity_date: NaiveDate,
        /// Include final notional exchanges at `maturity_date` (default `true`).
        #[serde(default = "default_true")]
        notional_exchange: bool,
    },
    /// FX forward exchanging `foreign_notional` against `base_currency`.
    FxForward {
        /// Non-base foreign currency.
        foreign_currency: CurrencyKind,
        /// `buy_foreign` or `sell_foreign`.
        side: FxSide,
        /// Foreign currency notional.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        foreign_notional: f64,
        /// Contracted forward FX rate (`base_currency` per unit `foreign_currency`).
        #[schemars(extend("minimum" = 1e-4, "maximum" = 10_000.0))]
        strike: f64,
        /// Settlement date.
        maturity_date: NaiveDate,
    },
    /// European FX option priced under Garman-Kohlhagen.
    FxOption {
        /// Non-base foreign currency.
        foreign_currency: CurrencyKind,
        /// `call` or `put`.
        option_type: OptionKind,
        /// `long` or `short`.
        #[serde(default)]
        position: PositionSide,
        /// Foreign currency notional.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        foreign_notional: f64,
        /// Strike FX rate (`base_currency` per unit `foreign_currency`).
        #[schemars(extend("minimum" = 1e-4, "maximum" = 10_000.0))]
        strike: f64,
        /// Optional constant FX volatility override (uses scenario/default FX vol if omitted).
        #[serde(default)]
        fx_vol: Option<f64>,
        /// Expiry date.
        maturity_date: NaiveDate,
    },
    /// Fixed-rate corporate/sovereign bond with optional constant credit spread (`SecuritySpread`).
    FixedRateBond {
        /// Bond currency.
        currency: CurrencyKind,
        /// Face principal amount.
        #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
        face_amount: f64,
        /// Annual coupon rate as decimal (e.g., 0.045 for 4.5%).
        #[schemars(extend("minimum" = 0.0, "maximum" = 1.0))]
        coupon_rate: f64,
        /// Coupon payment frequency (default `Semiannual`).
        #[serde(default = "default_fixed_freq")]
        coupon_frequency: FrequencyKind,
        /// Coupon day-count convention (default `Thirty360`).
        #[serde(default = "default_fixed_dc")]
        day_count: DayCountKind,
        /// Issue date (`evaluation_date` if omitted).
        #[serde(default)]
        issue_date: Option<NaiveDate>,
        /// Maturity date.
        maturity_date: NaiveDate,
        /// Continuous credit spread over discount curve (decimal, default `0.0`).
        #[serde(default)]
        #[schemars(extend("minimum" = 0.0, "maximum" = 0.50))]
        credit_spread: f64,
    },
    /// European vanilla equity option.
    EuropeanEquityOption {
        /// Underlying identifier matching scenario `equity_spots` / `equity_vols`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Equity quote currency.
        currency: CurrencyKind,
        /// `call` or `put`.
        option_type: OptionKind,
        /// `long` or `short`.
        #[serde(default)]
        position: PositionSide,
        /// Share/contract quantity.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Expiry date.
        maturity_date: NaiveDate,
    },
    /// Path-dependent single-barrier European equity option (`AnalyticBarrierEngine`).
    BarrierEquityOption {
        /// Underlying identifier matching scenario `equity_spots` / `equity_vols`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Equity quote currency.
        currency: CurrencyKind,
        /// `call` or `put`.
        option_type: OptionKind,
        /// `long` or `short`.
        #[serde(default)]
        position: PositionSide,
        /// Barrier direction and knock-in/knock-out style.
        barrier_type: BarrierKind,
        /// Share/contract quantity.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Barrier trigger level.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        barrier_level: f64,
        /// Rebate paid on knock-out (or expiry if knock-in not hit). Default `0.0`.
        #[serde(default)]
        #[schemars(extend("minimum" = 0.0, "maximum" = 1_000_000.0))]
        rebate: f64,
        /// Expiry date.
        maturity_date: NaiveDate,
    },
    /// Discrete-averaging Asian equity option (`TurnbullWakemanAsianEngine` / geometric analytic).
    AsianEquityOption {
        /// Underlying identifier matching scenario `equity_spots` / `equity_vols`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Equity quote currency.
        currency: CurrencyKind,
        /// `call` or `put`.
        option_type: OptionKind,
        /// `long` or `short`.
        #[serde(default)]
        position: PositionSide,
        /// `arithmetic` or `geometric` averaging.
        average_type: AsianAverageKind,
        /// Share/contract quantity.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Option strike.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Expiry date.
        maturity_date: NaiveDate,
        /// Optional future fixing dates (generated quarterly up to `maturity_date` if omitted).
        #[serde(default)]
        #[schemars(length(max = 120))]
        fixing_dates: Vec<NaiveDate>,
    },
    /// Continuous lookback equity option (`AnalyticContinuous*LookbackEngine`).
    LookbackEquityOption {
        /// Underlying identifier matching scenario `equity_spots` / `equity_vols`.
        #[schemars(length(min = 1, max = 32))]
        underlying_id: String,
        /// Equity quote currency.
        currency: CurrencyKind,
        /// `call` or `put`.
        option_type: OptionKind,
        /// `long` or `short`.
        #[serde(default)]
        position: PositionSide,
        /// `fixed_strike` or `floating_strike`.
        style: LookbackStyle,
        /// Share/contract quantity.
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000_000.0))]
        quantity: f64,
        /// Fixed strike (required when `style == fixed_strike`).
        #[serde(default)]
        #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
        strike: Option<f64>,
        /// Expiry date.
        maturity_date: NaiveDate,
    },
}

impl HistVarInstrument {
    const fn label(&self) -> &'static str {
        match self {
            Self::InterestRateSwap { .. } => "interest_rate_swap",
            Self::CrossCurrencySwap { .. } => "cross_currency_swap",
            Self::FxForward { .. } => "fx_forward",
            Self::FxOption { .. } => "fx_option",
            Self::FixedRateBond { .. } => "fixed_rate_bond",
            Self::EuropeanEquityOption { .. } => "european_equity_option",
            Self::BarrierEquityOption { .. } => "barrier_equity_option",
            Self::AsianEquityOption { .. } => "asian_equity_option",
            Self::LookbackEquityOption { .. } => "lookback_equity_option",
        }
    }

    const fn maturity_naive(&self) -> NaiveDate {
        match *self {
            Self::InterestRateSwap { maturity_date, .. }
            | Self::CrossCurrencySwap { maturity_date, .. }
            | Self::FxForward { maturity_date, .. }
            | Self::FxOption { maturity_date, .. }
            | Self::FixedRateBond { maturity_date, .. }
            | Self::EuropeanEquityOption { maturity_date, .. }
            | Self::BarrierEquityOption { maturity_date, .. }
            | Self::AsianEquityOption { maturity_date, .. }
            | Self::LookbackEquityOption { maturity_date, .. } => maturity_date,
        }
    }
}

/// Named trade entry in a Historical Simulation VaR portfolio.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistVarTrade {
    /// Unique trade identifier.
    #[schemars(length(min = 1, max = 64))]
    pub trade_id: String,
    /// Instrument contract definition.
    pub instrument: HistVarInstrument,
}

const fn default_base_ccy() -> CurrencyKind {
    CurrencyKind::USD
}

const fn default_mpor_days() -> usize {
    10
}

const fn default_cal() -> CalendarKind {
    CalendarKind::UnitedStates
}

fn default_quantiles() -> Vec<f64> {
    vec![0.01, 0.05, 0.95, 0.99]
}

/// Input parameters for `compute_historical_var`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "JSON MCP configuration flags match ORE historicalSimulationVar XML booleans"
)]
pub struct ComputeHistoricalVarParams {
    /// Portfolio valuation / base market date (`YYYY-MM-DD`).
    pub evaluation_date: NaiveDate,
    /// Reporting currency for P&L and VaR numbers (default `USD`).
    #[serde(default = "default_base_ccy")]
    pub base_currency: CurrencyKind,
    /// Historical market scenario time series (`embedded_resource` or `inline`).
    pub scenarios: HistoricalScenarioInput,
    /// Holding period (Margin Period of Risk) in business days (default `10`).
    #[serde(default = "default_mpor_days")]
    #[schemars(extend("minimum" = 1, "maximum" = 60))]
    pub mpor_days: usize,
    /// Use overlapping daily rolling MPOR windows (`true`, default) or disjoint contiguous windows (`false`).
    #[serde(default = "default_true")]
    pub overlapping: bool,
    /// Business-day calendar used for MPOR stepping (`UnitedStates`, default).
    #[serde(default = "default_cal")]
    pub mpor_calendar: CalendarKind,
    /// Tail probabilities in `(0, 1)` to report (default `[0.01, 0.05, 0.95, 0.99]`).
    #[serde(default = "default_quantiles")]
    #[schemars(length(min = 1, max = 16))]
    pub quantiles: Vec<f64>,
    /// Compute Expected Shortfall alongside VaR quantiles (default `true`).
    #[serde(default = "default_true")]
    pub include_expected_shortfall: bool,
    /// Dirty P&L theta toggle: advance valuation date forward by `mpor_days` (default `false` => Clean P&L).
    #[serde(default)]
    pub include_theta: bool,
    /// Dirty P&L cashflow toggle: add intermediate coupons/settlements settling inside `(t0, t1]` (default `false`).
    #[serde(default)]
    pub include_period_cashflows: bool,
    /// Compute standalone VaR/ES by asset class (`InterestRate`, `FX`, `Equity`) (default `true`).
    #[serde(default = "default_true")]
    pub include_risk_class_breakdown: bool,
    /// Compute single-factor-at-a-time P&L attribution on the worst portfolio loss window (default `true`).
    #[serde(default = "default_true")]
    pub include_risk_factor_breakdown: bool,
    /// Optional fallback FX volatilities (`currency -> decimal vol`, defaults to `0.12` if omitted).
    #[serde(default)]
    pub fx_vols: BTreeMap<CurrencyKind, f64>,
    /// Optional continuous dividend yields keyed by equity `underlying_id` (default `0.0`).
    #[serde(default)]
    pub equity_dividend_yields: BTreeMap<String, f64>,
    /// Optional trade filter (`1..=50` trades).
    #[schemars(length(min = 1, max = 50))]
    pub trades: Vec<HistVarTrade>,
}

// ---------------------------------------------------------------------------
// Output Schema Types
// ---------------------------------------------------------------------------

/// Empirical quantile & Expected Shortfall metric in both accounting P&L and positive loss conventions.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantileMetric {
    /// Tail cumulative probability `p` in `(0, 1)` (e.g., `0.01` for 99% left-tail VaR).
    pub probability: f64,
    /// P&L quantile at `probability` (negative for losses).
    pub pnl_quantile: f64,
    /// Value-at-Risk loss (`-pnl_quantile` for left tail `p <= 0.5`).
    pub var_loss: f64,
    /// Expected Shortfall P&L (`null` when `include_expected_shortfall` is `false`).
    pub expected_shortfall_pnl: Option<f64>,
    /// Positive Expected Shortfall loss (`null` when `include_expected_shortfall` is `false`).
    pub expected_shortfall_loss: Option<f64>,
}

/// Summary statistics of the simulated historical P&L distribution.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VarDistributionStats {
    /// Mean window P&L in `base_currency`.
    pub mean: f64,
    /// Median window P&L in `base_currency`.
    pub median: f64,
    /// Sample standard deviation across window P&Ls.
    pub std_dev: f64,
    /// Worst (minimum) P&L across all windows.
    pub worst_pnl: f64,
    /// Best (maximum) P&L across all windows.
    pub best_pnl: f64,
    /// Start date (`d1`) of the worst portfolio window.
    pub worst_window_start: NaiveDate,
    /// End date (`d2`) of the worst portfolio window.
    pub worst_window_end: NaiveDate,
}

/// Standalone Historical VaR & ES metrics when shocking only one asset-class group.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RiskClassVarRow {
    /// Risk class label (`"All"`, `"InterestRate"`, `"FX"`, `"Equity"`, `"Credit"`).
    pub risk_class: String,
    /// 95% VaR quoted as positive loss.
    pub var_95: f64,
    /// 99% VaR quoted as positive loss.
    pub var_99: f64,
    /// 99% Expected Shortfall quoted as positive loss (`null` when disabled).
    pub es_99: Option<f64>,
}

/// Standalone VaR & worst-window P&L for one trade.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistVarTradeSummary {
    /// Trade identifier.
    pub trade_id: String,
    /// Discriminant instrument label.
    pub instrument_type: String,
    /// Base `t0` NPV in `base_currency` under the discretized scenario grid.
    pub base_npv: f64,
    /// Standalone 95% VaR (positive loss).
    pub standalone_var_95: f64,
    /// Standalone 99% VaR (positive loss).
    pub standalone_var_99: f64,
    /// Standalone 99% Expected Shortfall (positive loss, if enabled).
    pub standalone_es_99: Option<f64>,
    /// Trade P&L on the portfolio's worst loss window.
    pub worst_window_pnl: f64,
}

/// Single-factor P&L attribution entry on the worst historical window.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RiskFactorAttributionRow {
    /// Canonical ORE factor key (e.g., `"FXSpot/EUR/0"`, `"DiscountCurve/USD/3"`).
    pub risk_factor: String,
    /// Asset class of this factor.
    pub risk_class: String,
    /// Portfolio P&L when only this factor shifts (`Base + Shock(factor)`).
    pub pnl: f64,
    /// Percentage share relative to the joint worst-window P&L.
    pub pct_of_worst_pnl: f64,
}

/// Output payload for `compute_historical_var`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputeHistoricalVarOutput {
    /// Portfolio valuation date (`YYYY-MM-DD`).
    pub evaluation_date: NaiveDate,
    /// Reporting currency.
    pub base_currency: CurrencyKind,
    /// Holding period in business days.
    pub mpor_days: usize,
    /// Overlapping window mode (`true`) vs disjoint (`false`).
    pub overlapping: bool,
    /// Total number of historical MPOR windows revalued.
    pub num_windows: usize,
    /// `"clean"` (`include_theta == false && !include_period_cashflows`) or `"dirty"`.
    pub pnl_mode: String,
    /// Base portfolio NPV under the discretized scenario grid.
    pub base_portfolio_npv: f64,
    /// Headline 95% portfolio VaR (positive loss).
    pub var_95: f64,
    /// Headline 99% portfolio VaR (positive loss).
    pub var_99: f64,
    /// Headline 95% Expected Shortfall (positive loss, if enabled).
    pub es_95: Option<f64>,
    /// Headline 99% Expected Shortfall (positive loss, if enabled).
    pub es_99: Option<f64>,
    /// Detailed quantiles & ES metrics for every requested probability.
    pub quantile_metrics: Vec<QuantileMetric>,
    /// Distribution summary statistics and worst-window dates.
    pub distribution_stats: VarDistributionStats,
    /// Standalone asset-class VaR rows (if requested).
    pub risk_class_breakdown: Vec<RiskClassVarRow>,
    /// Standalone trade-level VaR summaries.
    pub trade_summaries: Vec<HistVarTradeSummary>,
    /// Single-factor attributions on the worst window (sorted by `|pnl|` descending).
    pub worst_window_factor_attribution: Vec<RiskFactorAttributionRow>,
}

// ---------------------------------------------------------------------------
// Validation & Scenario Extraction
// ---------------------------------------------------------------------------

impl ComputeHistoricalVarParams {
    /// Validates parameters, historical scenario series, and trade contracts.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=60).contains(&self.mpor_days) {
            return Err("mpor_days must be in [1, 60].".into());
        }
        if self.quantiles.is_empty() || self.quantiles.len() > 16 {
            return Err("quantiles must contain 1..=16 probabilities.".into());
        }
        for &q in &self.quantiles {
            validate_finite_range("quantile", q, 1e-4, 0.9999)?;
        }
        if self.trades.is_empty() || self.trades.len() > 50 {
            return Err("trades must contain 1..=50 trades.".into());
        }
        if let HistoricalScenarioInput::Inline {
            pillar_tenors,
            snapshots,
        } = &self.scenarios
        {
            validate_inline_scenarios(pillar_tenors, snapshots)?;
        }
        let mut seen_ids = BTreeSet::new();
        for tr in &self.trades {
            if tr.trade_id.trim().is_empty() {
                return Err("trade_id cannot be empty.".into());
            }
            if !seen_ids.insert(tr.trade_id.as_str()) {
                return Err(format!("Duplicate trade_id '{}'.", tr.trade_id));
            }
            validate_histvar_trade(&tr.instrument, self.evaluation_date, self.base_currency)?;
        }
        Ok(())
    }
}

fn validate_inline_scenarios(
    pillar_tenors: &[String],
    snapshots: &[HistoricalMarketSnapshot],
) -> Result<(), String> {
    if pillar_tenors.is_empty() || pillar_tenors.len() > 30 {
        return Err("pillar_tenors must contain 1..=30 tenors.".into());
    }
    for t in pillar_tenors {
        let _ = parse_tenor(t)?;
    }
    if snapshots.len() < 2 || snapshots.len() > 1500 {
        return Err("snapshots must contain 2..=1500 chronological dates.".into());
    }
    for w in snapshots.windows(2) {
        if w[1].date <= w[0].date {
            return Err("Historical snapshot dates must be strictly increasing.".into());
        }
    }
    Ok(())
}

fn validate_histvar_trade(
    inst: &HistVarInstrument,
    eval_date: NaiveDate,
    base_ccy: CurrencyKind,
) -> Result<(), String> {
    let mat = inst.maturity_naive();
    if mat <= eval_date {
        return Err(format!(
            "Instrument maturity_date ({mat}) must be strictly after evaluation_date ({eval_date})."
        ));
    }
    match inst {
        HistVarInstrument::InterestRateSwap {
            notional,
            fixed_rate,
            start_date,
            maturity_date,
            ..
        } => {
            validate_finite_range("swap.notional", *notional, 1.0, 1e12)?;
            validate_finite_range("swap.fixed_rate", *fixed_rate, -0.10, 1.0)?;
            if let Some(sd) = start_date
                && sd >= maturity_date
            {
                return Err("swap.start_date must be strictly before maturity_date.".into());
            }
        }
        HistVarInstrument::CrossCurrencySwap {
            pay_notional,
            pay_fixed_rate,
            pay_spread,
            receive_notional,
            receive_fixed_rate,
            receive_spread,
            start_date,
            maturity_date,
            ..
        } => {
            validate_finite_range("xccy.pay_notional", *pay_notional, 1.0, 1e12)?;
            validate_finite_range("xccy.receive_notional", *receive_notional, 1.0, 1e12)?;
            validate_finite_range("xccy.pay_spread", *pay_spread, -0.10, 0.25)?;
            validate_finite_range("xccy.receive_spread", *receive_spread, -0.10, 0.25)?;
            if let Some(r) = pay_fixed_rate {
                validate_finite_range("xccy.pay_fixed_rate", *r, -0.10, 1.0)?;
            }
            if let Some(r) = receive_fixed_rate {
                validate_finite_range("xccy.receive_fixed_rate", *r, -0.10, 1.0)?;
            }
            if let Some(sd) = start_date
                && sd >= maturity_date
            {
                return Err("xccy.start_date must be strictly before maturity_date.".into());
            }
        }
        HistVarInstrument::FxForward {
            foreign_currency,
            foreign_notional,
            strike,
            ..
        } => {
            if *foreign_currency == base_ccy {
                return Err("fx_forward foreign_currency must differ from base_currency.".into());
            }
            validate_finite_range("fx.foreign_notional", *foreign_notional, 1.0, 1e12)?;
            validate_finite_range("fx.strike", *strike, 1e-4, 10_000.0)?;
        }
        HistVarInstrument::FxOption {
            foreign_currency,
            foreign_notional,
            strike,
            fx_vol,
            ..
        } => {
            if *foreign_currency == base_ccy {
                return Err("fx_option foreign_currency must differ from base_currency.".into());
            }
            validate_finite_range("fx_opt.foreign_notional", *foreign_notional, 1.0, 1e12)?;
            validate_finite_range("fx_opt.strike", *strike, 1e-4, 10_000.0)?;
            if let Some(v) = fx_vol {
                validate_finite_range("fx_opt.fx_vol", *v, 1e-4, 2.0)?;
            }
        }
        HistVarInstrument::FixedRateBond {
            face_amount,
            coupon_rate,
            issue_date,
            maturity_date,
            credit_spread,
            ..
        } => {
            validate_finite_range("bond.face_amount", *face_amount, 1.0, 1e12)?;
            validate_finite_range("bond.coupon_rate", *coupon_rate, 0.0, 1.0)?;
            validate_finite_range("bond.credit_spread", *credit_spread, 0.0, 0.50)?;
            if let Some(id) = issue_date
                && id >= maturity_date
            {
                return Err("bond.issue_date must be strictly before maturity_date.".into());
            }
        }
        HistVarInstrument::EuropeanEquityOption {
            underlying_id,
            quantity,
            strike,
            ..
        } => {
            if underlying_id.trim().is_empty() {
                return Err("underlying_id cannot be empty.".into());
            }
            validate_finite_range("eq.quantity", *quantity, 1e-4, 1e9)?;
            validate_finite_range("eq.strike", *strike, 1e-4, 1_000_000.0)?;
        }
        HistVarInstrument::BarrierEquityOption {
            underlying_id,
            quantity,
            strike,
            barrier_level,
            rebate,
            ..
        } => {
            if underlying_id.trim().is_empty() {
                return Err("underlying_id cannot be empty.".into());
            }
            validate_finite_range("barrier.quantity", *quantity, 1e-4, 1e9)?;
            validate_finite_range("barrier.strike", *strike, 1e-4, 1_000_000.0)?;
            validate_finite_range("barrier.barrier_level", *barrier_level, 1e-4, 1_000_000.0)?;
            validate_finite_range("barrier.rebate", *rebate, 0.0, 1_000_000.0)?;
        }
        HistVarInstrument::AsianEquityOption {
            underlying_id,
            quantity,
            strike,
            maturity_date,
            fixing_dates,
            ..
        } => {
            if underlying_id.trim().is_empty() {
                return Err("underlying_id cannot be empty.".into());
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
        HistVarInstrument::LookbackEquityOption {
            underlying_id,
            style,
            quantity,
            strike,
            ..
        } => {
            if underlying_id.trim().is_empty() {
                return Err("underlying_id cannot be empty.".into());
            }
            validate_finite_range("lookback.quantity", *quantity, 1e-4, 1e9)?;
            if matches!(style, LookbackStyle::FixedStrike) && strike.is_none() {
                return Err("Lookback FixedStrike requires `strike`.".into());
            }
            if let Some(k) = strike {
                validate_finite_range("lookback.strike", *k, 1e-4, 1_000_000.0)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Compiled Portfolio Representation & Execution
// ---------------------------------------------------------------------------

struct LegComponent {
    currency: CurrencyKind,
    sign: f64,
    leg: Leg,
    exch_date: Option<Date>,
    exch_amount: f64,
    credit_spread: f64,
    ibor: Option<(Arc<IborIndex>, BTreeSet<Date>)>,
}

enum CompiledHistTrade {
    MultiLeg {
        legs: Vec<LegComponent>,
        maturity: Date,
    },
    FxForward {
        foreign_currency: CurrencyKind,
        sign: f64,
        notional: f64,
        strike: f64,
        maturity: Date,
    },
    FxOption {
        foreign_currency: CurrencyKind,
        opt_type: OptionType,
        pos_sign: f64,
        notional: f64,
        strike: f64,
        fx_vol_override: Option<f64>,
        maturity: Date,
    },
    EuropeanEq {
        underlying_id: String,
        currency: CurrencyKind,
        opt_type: OptionType,
        pos_sign: f64,
        qty: f64,
        strike: f64,
        maturity: Date,
    },
    BarrierEq {
        underlying_id: String,
        currency: CurrencyKind,
        opt_type: OptionType,
        pos_sign: f64,
        barrier_type: BarrierType,
        qty: f64,
        strike: f64,
        barrier: f64,
        rebate: f64,
        maturity: Date,
    },
    AsianEq {
        underlying_id: String,
        currency: CurrencyKind,
        opt_type: OptionType,
        pos_sign: f64,
        avg_type: AverageType,
        qty: f64,
        strike: f64,
        fixing_dates: Vec<Date>,
        maturity: Date,
    },
    LookbackEq {
        underlying_id: String,
        currency: CurrencyKind,
        opt_type: OptionType,
        pos_sign: f64,
        style: LookbackStyle,
        qty: f64,
        strike: Option<f64>,
        maturity: Date,
    },
}

struct MarketHandles {
    base_currency: CurrencyKind,
    tenors: Vec<Period>,
    dyn_curves: BTreeMap<CurrencyKind, (Arc<DynamicYieldTermStructure>, Arc<dyn YieldTermStructure>)>,
    ibors: BTreeMap<CurrencyKind, (Arc<IborIndex>, FixingHistory)>,
    joint_spot_cals: BTreeMap<CurrencyKind, Calendar>,
}

/// Executes full historical simulation VaR & attribution over a multi-asset portfolio.
pub fn run(params: &ComputeHistoricalVarParams) -> Result<ComputeHistoricalVarOutput, String> {
    params.validate()?;
    let eval_date = to_ql_date(params.evaluation_date)?;

    let (tenors, loader, raw_currencies) = load_scenario_table(params)?;
    let last_snapshot = loader
        .scenarios()
        .last()
        .ok_or("No historical scenarios loaded")?
        .clone();
    let mut base_scen = loader.get(eval_date).map_or(last_snapshot, Clone::clone);
    base_scen.date = eval_date;
    base_scen.label = format!("Base ({})", params.evaluation_date);

    let scen_gen = HistoricalScenarioGenerator::new(
        loader,
        base_scen.clone(),
        ReturnConfiguration::default(),
        params.mpor_calendar.into_calendar(),
        params.mpor_days as i32,
        params.overlapping,
        None,
        None,
    )
    .map_err(|e| format!("HistoricalScenarioGenerator failed: {e}"))?;

    let handles = build_market_handles(
        params.base_currency,
        eval_date,
        &tenors,
        &raw_currencies,
        &base_scen,
    )?;
    let compiled = compile_trades(params, eval_date, &handles)?;

    let include_theta = params.include_theta;
    let include_cf = params.include_period_cashflows;
    let pnl_mode = if include_theta || include_cf {
        "dirty".to_string()
    } else {
        "clean".to_string()
    };

    // Evaluate unshocked base portfolio and per-trade base NPVs.
    let (base_trade_npvs, base_port_npv) =
        evaluate_scenario_book(&base_scen, eval_date, include_cf, params, &handles, &compiled)?;

    // Run full revaluation across all MPOR windows.
    let windows = scen_gen
        .generate_all(include_theta)
        .map_err(|e| format!("Failed generating historical scenarios: {e}"))?;
    let n_windows = windows.len();
    let n_trades = compiled.len();
    let mut trade_pnl_vecs = vec![Vec::with_capacity(n_windows); n_trades];
    let mut port_pnls = Vec::with_capacity(n_windows);

    for w in &windows {
        let (t_npvs, port_v) =
            evaluate_scenario_book(&w.scenario, eval_date, include_cf, params, &handles, &compiled)?;
        for t_idx in 0..n_trades {
            trade_pnl_vecs[t_idx].push(t_npvs[t_idx] - base_trade_npvs[t_idx]);
        }
        port_pnls.push(port_v - base_port_npv);
    }

    let port_calc = HistoricalSimulationVarCalculator::new(port_pnls.clone())
        .map_err(|e| format!("VarCalculator error: {e}"))?;
    let summary = port_calc
        .summary(&params.quantiles)
        .map_err(|e| format!("Var summary failed: {e}"))?;
    let worst_idx = summary.worst_window_idx;

    let var_95 = port_calc
        .var_loss(0.95)
        .map_err(|e| format!("var_95 failed: {e}"))?;
    let var_99 = port_calc
        .var_loss(0.99)
        .map_err(|e| format!("var_99 failed: {e}"))?;
    let (es_95, es_99) = if params.include_expected_shortfall {
        (
            Some(
                port_calc
                    .expected_shortfall_loss(0.95)
                    .map_err(|e| format!("es_95 failed: {e}"))?,
            ),
            Some(
                port_calc
                    .expected_shortfall_loss(0.99)
                    .map_err(|e| format!("es_99 failed: {e}"))?,
            ),
        )
    } else {
        (None, None)
    };

    let mut quantile_metrics = Vec::with_capacity(params.quantiles.len());
    for (idx, &p) in params.quantiles.iter().enumerate() {
        let q_pnl = summary.quantiles[idx].1;
        let es_pnl = if params.include_expected_shortfall {
            Some(summary.expected_shortfalls[idx].1)
        } else {
            None
        };
        let var_loss = if p <= 0.5 { -q_pnl } else { q_pnl };
        let es_loss = es_pnl.map(|v| if p <= 0.5 { -v } else { v });
        ensure_finite(&[("q_pnl", q_pnl), ("var_loss", var_loss)])?;
        if let (Some(ep), Some(el)) = (es_pnl, es_loss) {
            ensure_finite(&[("es_pnl", ep), ("es_loss", el)])?;
        }
        quantile_metrics.push(QuantileMetric {
            probability: p,
            pnl_quantile: q_pnl,
            var_loss,
            expected_shortfall_pnl: es_pnl,
            expected_shortfall_loss: es_loss,
        });
    }

    // Standalone Risk-Class Breakdown
    let mut risk_class_breakdown = Vec::new();
    if params.include_risk_class_breakdown {
        risk_class_breakdown.push(RiskClassVarRow {
            risk_class: "All".into(),
            var_95,
            var_99,
            es_99,
        });
        let present_classes: BTreeSet<RiskClass> =
            base_scen.values.keys().map(RiskFactorKey::risk_class).collect();
        for rc in present_classes {
            let rc_windows = scen_gen
                .generate_filtered(include_theta, |k| k.risk_class() == rc)
                .map_err(|e| format!("Risk-class filtering failed: {e}"))?;
            let mut rc_pnls = Vec::with_capacity(rc_windows.len());
            for rw in &rc_windows {
                let (_, pv) = evaluate_scenario_book(
                    &rw.scenario,
                    eval_date,
                    include_cf,
                    params,
                    &handles,
                    &compiled,
                )?;
                rc_pnls.push(pv - base_port_npv);
            }
            let rc_calc = HistoricalSimulationVarCalculator::new(rc_pnls)
                .map_err(|e| format!("Risk-class VarCalculator error: {e}"))?;
            let rc_v95 = rc_calc.var_loss(0.95).map_err(|e| e.to_string())?;
            let rc_v99 = rc_calc.var_loss(0.99).map_err(|e| e.to_string())?;
            let rc_e99 = if params.include_expected_shortfall {
                Some(
                    rc_calc
                        .expected_shortfall_loss(0.99)
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            ensure_finite(&[("rc_var_95", rc_v95), ("rc_var_99", rc_v99)])?;
            if let Some(ev) = rc_e99 {
                ensure_finite(&[("rc_es_99", ev)])?;
            }
            risk_class_breakdown.push(RiskClassVarRow {
                risk_class: rc.to_string(),
                var_95: rc_v95,
                var_99: rc_v99,
                es_99: rc_e99,
            });
        }
    }

    // Per-trade summaries
    let mut trade_summaries = Vec::with_capacity(n_trades);
    for (t_idx, trade) in params.trades.iter().enumerate() {
        let tc = HistoricalSimulationVarCalculator::new(trade_pnl_vecs[t_idx].clone())
            .map_err(|e| format!("Trade VarCalculator failed: {e}"))?;
        let sv95 = tc.var_loss(0.95).map_err(|e| e.to_string())?;
        let sv99 = tc.var_loss(0.99).map_err(|e| e.to_string())?;
        let ses99 = if params.include_expected_shortfall {
            Some(tc.expected_shortfall_loss(0.99).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let w_pnl = trade_pnl_vecs[t_idx][worst_idx];
        ensure_finite(&[
            ("base_npv", base_trade_npvs[t_idx]),
            ("sv95", sv95),
            ("sv99", sv99),
            ("w_pnl", w_pnl),
        ])?;
        if let Some(ev) = ses99 {
            ensure_finite(&[("ses99", ev)])?;
        }
        trade_summaries.push(HistVarTradeSummary {
            trade_id: trade.trade_id.clone(),
            instrument_type: trade.instrument.label().into(),
            base_npv: base_trade_npvs[t_idx],
            standalone_var_95: sv95,
            standalone_var_99: sv99,
            standalone_es_99: ses99,
            worst_window_pnl: w_pnl,
        });
    }

    // Single-factor attribution on worst portfolio loss window
    let mut worst_window_factor_attribution = Vec::new();
    if params.include_risk_factor_breakdown {
        let denom = if summary.worst_pnl.abs() > 1e-12 {
            summary.worst_pnl
        } else {
            1.0
        };
        for key in base_scen.values.keys() {
            let f_scen = scen_gen
                .generate_single_factor_shock(worst_idx, key, include_theta)
                .map_err(|e| format!("Factor shock generation failed: {e}"))?;
            let (_, f_port) = evaluate_scenario_book(
                &f_scen,
                eval_date,
                include_cf,
                params,
                &handles,
                &compiled,
            )?;
            let f_pnl = f_port - base_port_npv;
            if f_pnl.abs() > 1e-9 {
                let pct = if summary.worst_pnl.abs() > 1e-12 {
                    (f_pnl / denom) * 100.0
                } else {
                    0.0
                };
                ensure_finite(&[("factor_pnl", f_pnl), ("pct", pct)])?;
                worst_window_factor_attribution.push(RiskFactorAttributionRow {
                    risk_factor: key.to_string(),
                    risk_class: key.risk_class().to_string(),
                    pnl: f_pnl,
                    pct_of_worst_pnl: pct,
                });
            }
        }
        worst_window_factor_attribution.sort_by(|a, b| b.pnl.abs().total_cmp(&a.pnl.abs()));
    }

    let (worst_w_start, worst_w_end) = scen_gen.windows()[worst_idx];
    ensure_finite(&[
        ("base_portfolio_npv", base_port_npv),
        ("var_95", var_95),
        ("var_99", var_99),
        ("mean", summary.mean),
        ("median", summary.median),
        ("std_dev", summary.std_dev),
        ("worst_pnl", summary.worst_pnl),
        ("best_pnl", summary.best_pnl),
    ])?;
    if let (Some(e95), Some(e99)) = (es_95, es_99) {
        ensure_finite(&[("es_95", e95), ("es_99", e99)])?;
    }

    Ok(ComputeHistoricalVarOutput {
        evaluation_date: params.evaluation_date,
        base_currency: params.base_currency,
        mpor_days: params.mpor_days,
        overlapping: params.overlapping,
        num_windows: n_windows,
        pnl_mode,
        base_portfolio_npv: base_port_npv,
        var_95,
        var_99,
        es_95,
        es_99,
        quantile_metrics,
        distribution_stats: VarDistributionStats {
            mean: summary.mean,
            median: summary.median,
            std_dev: summary.std_dev,
            worst_pnl: summary.worst_pnl,
            best_pnl: summary.best_pnl,
            worst_window_start: from_ql_date(worst_w_start)?,
            worst_window_end: from_ql_date(worst_w_end)?,
        },
        risk_class_breakdown,
        trade_summaries,
        worst_window_factor_attribution,
    })
}

// ---------------------------------------------------------------------------
// Scenario Loading, Market Handles, Compilation, and Pricing Helpers
// ---------------------------------------------------------------------------

/// Loads a generated history, which must end on the valuation date: a later history would let the
/// VaR see market moves that had not happened yet.
fn load_dated_history(
    uri: &str,
    evaluation_date: NaiveDate,
) -> Result<ResourceScenarioFile, String> {
    let resource = DatedResource::parse(uri)
        .filter(|resource| resource.dataset() == MarketDataset::HistoricalScenarios)
        .ok_or_else(|| format!("Unknown historical scenario resource '{uri}'."))?;
    let history = resource.snapshot()?;
    let last_day = history.date.get();
    let valuation_day = MarketDate::resolve(Some(evaluation_date), evaluation_date)?.get();
    if valuation_day != last_day {
        return Err(format!(
            "The history in '{uri}' ends on {last_day}, but evaluation_date is {evaluation_date}. \
             Use resource_id '{evaluation_date}/{}' or evaluation_date {last_day}.",
            MarketDataset::HistoricalScenarios.slug()
        ));
    }
    ResourceScenarioFile::deserialize(&*history.data)
        .map_err(|e| format!("Failed parsing generated history: {e}"))
}

fn load_scenario_table(
    params: &ComputeHistoricalVarParams,
) -> Result<(Vec<Period>, HistoricalScenarioLoader, BTreeSet<CurrencyKind>), String> {
    let (pillar_strings, snapshots): (Vec<String>, Vec<HistoricalMarketSnapshot>) =
        match &params.scenarios {
            HistoricalScenarioInput::EmbeddedResource { resource_id } => {
                let uri = if resource_id.starts_with("rustingale://") {
                    resource_id.clone()
                } else {
                    format!("rustingale://market-data/{resource_id}")
                };
                let parsed = match resources::read_resource(&uri) {
                    Some(raw) => serde_json::from_str(raw)
                        .map_err(|e| format!("Failed parsing embedded scenarios resource: {e}"))?,
                    None => load_dated_history(&uri, params.evaluation_date)?,
                };
                (parsed.pillar_tenors, parsed.snapshots)
            }
            HistoricalScenarioInput::Inline {
                pillar_tenors,
                snapshots,
            } => (pillar_tenors.clone(), snapshots.clone()),
        };

    validate_inline_scenarios(&pillar_strings, &snapshots)?;
    let tenors: Vec<Period> = pillar_strings
        .iter()
        .map(|s| parse_tenor(s))
        .collect::<Result<Vec<_>, _>>()?;
    let n_pillars = tenors.len();

    let mut currencies_seen = BTreeSet::new();
    let mut market_scenarios = Vec::with_capacity(snapshots.len());
    for snap in &snapshots {
        let ql_d = to_ql_date(snap.date)?;
        let mut ms = MarketScenario::new(ql_d, snap.date.to_string());
        for (&ccy, dfs) in &snap.discount_factors {
            if dfs.len() != n_pillars {
                return Err(format!(
                    "Snapshot {} currency {ccy:?} has {} pillars, expected {n_pillars}.",
                    snap.date,
                    dfs.len()
                ));
            }
            currencies_seen.insert(ccy);
            let code = currency_code(ccy);
            for (idx, &df) in dfs.iter().enumerate() {
                validate_finite_range("discount_factor", df, 1e-6, 5.0)?;
                ms.insert(
                    RiskFactorKey::new(RiskFactorKeyType::DiscountCurve, code, idx),
                    df,
                );
            }
        }
        for (&ccy, &fx) in &snap.fx_spots {
            validate_finite_range("fx_spot", fx, 1e-6, 100_000.0)?;
            ms.insert(
                RiskFactorKey::new(RiskFactorKeyType::FxSpot, currency_code(ccy), 0),
                fx,
            );
        }
        for (eq_id, &spot) in &snap.equity_spots {
            validate_finite_range("equity_spot", spot, 1e-6, 10_000_000.0)?;
            ms.insert(
                RiskFactorKey::new(RiskFactorKeyType::EquitySpot, eq_id, 0),
                spot,
            );
        }
        for (eq_id, &vol) in &snap.equity_vols {
            validate_finite_range("equity_vol", vol, 1e-5, 5.0)?;
            ms.insert(
                RiskFactorKey::new(RiskFactorKeyType::EquityVolatility, eq_id, 0),
                vol,
            );
        }
        for (&ccy, &vol) in &snap.fx_vols {
            validate_finite_range("fx_vol", vol, 1e-5, 5.0)?;
            ms.insert(
                RiskFactorKey::new(RiskFactorKeyType::FxVolatility, currency_code(ccy), 0),
                vol,
            );
        }
        market_scenarios.push(ms);
    }

    if !currencies_seen.contains(&params.base_currency) {
        return Err(format!(
            "Historical scenarios must include discount_factors for base_currency {:?}.",
            params.base_currency
        ));
    }
    let loader = HistoricalScenarioLoader::from_scenarios(market_scenarios)
        .map_err(|e| format!("Failed creating HistoricalScenarioLoader: {e}"))?;
    Ok((tenors, loader, currencies_seen))
}

const fn currency_code(c: CurrencyKind) -> &'static str {
    match c {
        CurrencyKind::USD => "USD",
        CurrencyKind::EUR => "EUR",
        CurrencyKind::GBP => "GBP",
        CurrencyKind::JPY => "JPY",
    }
}

fn build_curve_from_scen(
    val_date: Date,
    scen: &MarketScenario,
    ccy: CurrencyKind,
    tenors: &[Period],
) -> Result<Arc<dyn YieldTermStructure>, String> {
    let null_cal = Calendar::new(NullCalendar::new());
    let dc = DayCountKind::Actual365Fixed.into_day_counter();
    let code = currency_code(ccy);
    let mut dates = Vec::with_capacity(tenors.len() + 1);
    let mut dfs = Vec::with_capacity(tenors.len() + 1);
    dates.push(val_date);
    dfs.push(1.0);
    for (idx, p) in tenors.iter().enumerate() {
        let d = null_cal
            .advance(
                val_date,
                p.length(),
                p.units(),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .map_err(|e| format!("Curve pillar advance failed: {e}"))?;
        let df = scen
            .get(&RiskFactorKey::new(
                RiskFactorKeyType::DiscountCurve,
                code,
                idx,
            ))
            .map_err(|e| e.to_string())?;
        dates.push(d);
        dfs.push(df);
    }
    let mut curve =
        InterpolatedDiscountCurve::with_interpolator(dates, dfs, dc, null_cal, &LogLinear)
            .map_err(|e| format!("InterpolatedDiscountCurve failed for {ccy:?}: {e}"))?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

fn build_market_handles(
    base_currency: CurrencyKind,
    eval_date: Date,
    tenors: &[Period],
    currencies: &BTreeSet<CurrencyKind>,
    base_scen: &MarketScenario,
) -> Result<MarketHandles, String> {
    let mut dyn_curves = BTreeMap::new();
    let mut ibors = BTreeMap::new();
    let mut joint_spot_cals = BTreeMap::new();
    let base_cal = base_currency.default_calendar();
    let tenor_6m = Period::new(6, TimeUnit::Months);

    for &ccy in currencies {
        let c0 = build_curve_from_scen(eval_date, base_scen, ccy, tenors)?;
        let dyn_c = Arc::new(DynamicYieldTermStructure::new(c0, true));
        let as_trait: Arc<dyn YieldTermStructure> =
            Arc::clone(&dyn_c) as Arc<dyn YieldTermStructure>;
        let fh = FixingHistory::new();
        let raw_ibor = ccy.default_ibor_index(tenor_6m, Some(Arc::clone(&as_trait)))?;
        let ibor = Arc::new(raw_ibor.with_fixing_history(fh.clone()));
        dyn_curves.insert(ccy, (dyn_c, as_trait));
        ibors.insert(ccy, (ibor, fh));

        let cal = ccy.default_calendar();
        let joint = Calendar::new(JointCalendar::new(
            vec![base_cal.clone(), cal],
            JointCalendarRule::JoinHolidays,
        ));
        joint_spot_cals.insert(ccy, joint);
    }

    Ok(MarketHandles {
        base_currency,
        tenors: tenors.to_vec(),
        dyn_curves,
        ibors,
        joint_spot_cals,
    })
}

type BuiltLegWithIbor = (Leg, Option<(Arc<IborIndex>, BTreeSet<Date>)>);

struct LegBuildSpec<'a> {
    currency: CurrencyKind,
    notional: f64,
    fixed_rate: Option<f64>,
    spread: f64,
    freq: FrequencyKind,
    dc: DayCountKind,
    start: Date,
    maturity: Date,
    ibor: &'a Arc<IborIndex>,
}

fn build_float_or_fixed_leg(spec: &LegBuildSpec<'_>) -> Result<BuiltLegWithIbor, String> {
    let cal = spec.currency.default_calendar();
    let period = Period::from_frequency(spec.freq.into_ql()).map_err(|e| e.to_string())?;
    let sched = Schedule::new(
        spec.start,
        spec.maturity,
        period,
        cal,
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Schedule error: {e}"))?;

    if let Some(rate) = spec.fixed_rate {
        let leg = FixedRateLeg::new(sched)
            .with_notional(spec.notional)
            .with_coupon_rate(
                rate,
                spec.dc.into_day_counter(),
                Compounding::Simple,
                spec.freq.into_ql(),
            )
            .map_err(|e| format!("FixedRateLeg rate error: {e}"))?
            .build()
            .map_err(|e| format!("FixedRateLeg build failed: {e}"))?;
        Ok((leg, None))
    } else {
        let mut fix_dates = BTreeSet::new();
        for w in sched.dates().windows(2) {
            fix_dates.insert(w[0]);
            if let Ok(fd) = spec.ibor.fixing_date(w[0]) {
                fix_dates.insert(fd);
            }
        }
        let leg = IborLeg::new(sched, Arc::clone(spec.ibor))
            .with_notionals(vec![spec.notional])
            .with_spreads(vec![spec.spread])
            .with_payment_day_counter(spec.dc.into_day_counter())
            .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
            .with_fixing_days(0)
            .build()
            .map_err(|e| format!("IborLeg build failed: {e}"))?;
        Ok((leg, Some((Arc::clone(spec.ibor), fix_dates))))
    }
}

fn compile_trades(
    params: &ComputeHistoricalVarParams,
    eval_date: Date,
    handles: &MarketHandles,
) -> Result<Vec<CompiledHistTrade>, String> {
    let mut out = Vec::with_capacity(params.trades.len());
    for pt in &params.trades {
        let mat = to_ql_date(pt.instrument.maturity_naive())?;
        match &pt.instrument {
            HistVarInstrument::InterestRateSwap {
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
                let (ibor, _) = handles.ibors.get(currency).ok_or_else(|| {
                    format!("Currency {currency:?} missing from scenarios.")
                })?;
                let start = match start_date {
                    Some(d) => to_ql_date(*d)?,
                    None => eval_date,
                };
                let (fix_leg, _) = build_float_or_fixed_leg(&LegBuildSpec {
                    currency: *currency,
                    notional: *notional,
                    fixed_rate: Some(*fixed_rate),
                    spread: 0.0,
                    freq: *fixed_frequency,
                    dc: *fixed_day_count,
                    start,
                    maturity: mat,
                    ibor,
                })?;
                let (flt_leg, ibor_meta) = build_float_or_fixed_leg(&LegBuildSpec {
                    currency: *currency,
                    notional: *notional,
                    fixed_rate: None,
                    spread: 0.0,
                    freq: *float_frequency,
                    dc: *float_day_count,
                    start,
                    maturity: mat,
                    ibor,
                })?;
                let (fix_sign, flt_sign) = match side {
                    SwapDirection::Payer => (-1.0, 1.0),
                    SwapDirection::Receiver => (1.0, -1.0),
                };
                out.push(CompiledHistTrade::MultiLeg {
                    legs: vec![
                        LegComponent {
                            currency: *currency,
                            sign: fix_sign,
                            leg: fix_leg,
                            exch_date: None,
                            exch_amount: 0.0,
                            credit_spread: 0.0,
                            ibor: None,
                        },
                        LegComponent {
                            currency: *currency,
                            sign: flt_sign,
                            leg: flt_leg,
                            exch_date: None,
                            exch_amount: 0.0,
                            credit_spread: 0.0,
                            ibor: ibor_meta,
                        },
                    ],
                    maturity: mat,
                });
            }
            HistVarInstrument::CrossCurrencySwap {
                pay_currency,
                pay_notional,
                pay_fixed_rate,
                pay_spread,
                pay_frequency,
                pay_day_count,
                receive_currency,
                receive_notional,
                receive_fixed_rate,
                receive_spread,
                receive_frequency,
                receive_day_count,
                start_date,
                notional_exchange,
                ..
            } => {
                let (pay_ibor, _) = handles.ibors.get(pay_currency).ok_or_else(|| {
                    format!("Currency {pay_currency:?} missing from scenarios.")
                })?;
                let (rec_ibor, _) = handles.ibors.get(receive_currency).ok_or_else(|| {
                    format!("Currency {receive_currency:?} missing from scenarios.")
                })?;
                let start = match start_date {
                    Some(d) => to_ql_date(*d)?,
                    None => eval_date,
                };
                let (pay_leg, pay_meta) = build_float_or_fixed_leg(&LegBuildSpec {
                    currency: *pay_currency,
                    notional: *pay_notional,
                    fixed_rate: *pay_fixed_rate,
                    spread: *pay_spread,
                    freq: *pay_frequency,
                    dc: *pay_day_count,
                    start,
                    maturity: mat,
                    ibor: pay_ibor,
                })?;
                let (rec_leg, rec_meta) = build_float_or_fixed_leg(&LegBuildSpec {
                    currency: *receive_currency,
                    notional: *receive_notional,
                    fixed_rate: *receive_fixed_rate,
                    spread: *receive_spread,
                    freq: *receive_frequency,
                    dc: *receive_day_count,
                    start,
                    maturity: mat,
                    ibor: rec_ibor,
                })?;
                let adj_mat = pay_currency
                    .default_calendar()
                    .adjust(mat, BusinessDayConvention::ModifiedFollowing);
                out.push(CompiledHistTrade::MultiLeg {
                    legs: vec![
                        LegComponent {
                            currency: *pay_currency,
                            sign: -1.0,
                            leg: pay_leg,
                            exch_date: notional_exchange.then_some(adj_mat),
                            exch_amount: if *notional_exchange { *pay_notional } else { 0.0 },
                            credit_spread: 0.0,
                            ibor: pay_meta,
                        },
                        LegComponent {
                            currency: *receive_currency,
                            sign: 1.0,
                            leg: rec_leg,
                            exch_date: notional_exchange.then_some(adj_mat),
                            exch_amount: if *notional_exchange {
                                *receive_notional
                            } else {
                                0.0
                            },
                            credit_spread: 0.0,
                            ibor: rec_meta,
                        },
                    ],
                    maturity: mat,
                });
            }
            HistVarInstrument::FxForward {
                foreign_currency,
                side,
                foreign_notional,
                strike,
                ..
            } => {
                if !handles.dyn_curves.contains_key(foreign_currency) {
                    return Err(format!(
                        "Currency {foreign_currency:?} missing from scenarios."
                    ));
                }
                out.push(CompiledHistTrade::FxForward {
                    foreign_currency: *foreign_currency,
                    sign: side.sign(),
                    notional: *foreign_notional,
                    strike: *strike,
                    maturity: mat,
                });
            }
            HistVarInstrument::FxOption {
                foreign_currency,
                option_type,
                position,
                foreign_notional,
                strike,
                fx_vol,
                ..
            } => {
                if !handles.dyn_curves.contains_key(foreign_currency) {
                    return Err(format!(
                        "Currency {foreign_currency:?} missing from scenarios."
                    ));
                }
                out.push(CompiledHistTrade::FxOption {
                    foreign_currency: *foreign_currency,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    notional: *foreign_notional,
                    strike: *strike,
                    fx_vol_override: *fx_vol,
                    maturity: mat,
                });
            }
            HistVarInstrument::FixedRateBond {
                currency,
                face_amount,
                coupon_rate,
                coupon_frequency,
                day_count,
                issue_date,
                credit_spread,
                ..
            } => {
                let (ibor, _) = handles.ibors.get(currency).ok_or_else(|| {
                    format!("Currency {currency:?} missing from scenarios.")
                })?;
                let start = match issue_date {
                    Some(d) => to_ql_date(*d)?,
                    None => eval_date,
                };
                let (bond_leg, _) = build_float_or_fixed_leg(&LegBuildSpec {
                    currency: *currency,
                    notional: *face_amount,
                    fixed_rate: Some(*coupon_rate),
                    spread: 0.0,
                    freq: *coupon_frequency,
                    dc: *day_count,
                    start,
                    maturity: mat,
                    ibor,
                })?;
                out.push(CompiledHistTrade::MultiLeg {
                    legs: vec![LegComponent {
                        currency: *currency,
                        sign: 1.0,
                        leg: bond_leg,
                        exch_date: Some(mat),
                        exch_amount: *face_amount,
                        credit_spread: *credit_spread,
                        ibor: None,
                    }],
                    maturity: mat,
                });
            }
            HistVarInstrument::EuropeanEquityOption {
                underlying_id,
                currency,
                option_type,
                position,
                quantity,
                strike,
                ..
            } => {
                out.push(CompiledHistTrade::EuropeanEq {
                    underlying_id: underlying_id.clone(),
                    currency: *currency,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    qty: *quantity,
                    strike: *strike,
                    maturity: mat,
                });
            }
            HistVarInstrument::BarrierEquityOption {
                underlying_id,
                currency,
                option_type,
                position,
                barrier_type,
                quantity,
                strike,
                barrier_level,
                rebate,
                ..
            } => {
                let bt = match barrier_type {
                    BarrierKind::DownIn => BarrierType::DownIn,
                    BarrierKind::UpIn => BarrierType::UpIn,
                    BarrierKind::DownOut => BarrierType::DownOut,
                    BarrierKind::UpOut => BarrierType::UpOut,
                };
                out.push(CompiledHistTrade::BarrierEq {
                    underlying_id: underlying_id.clone(),
                    currency: *currency,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    barrier_type: bt,
                    qty: *quantity,
                    strike: *strike,
                    barrier: *barrier_level,
                    rebate: *rebate,
                    maturity: mat,
                });
            }
            HistVarInstrument::AsianEquityOption {
                underlying_id,
                currency,
                option_type,
                position,
                average_type,
                quantity,
                strike,
                fixing_dates,
                ..
            } => {
                let avg_type = match average_type {
                    AsianAverageKind::Arithmetic => AverageType::Arithmetic,
                    AsianAverageKind::Geometric => AverageType::Geometric,
                };
                let ql_fixings = if fixing_dates.is_empty() {
                    let cal = Calendar::new(NullCalendar::new());
                    let mut dates = Vec::new();
                    let mut k = 3_i32;
                    loop {
                        let d = cal
                            .advance(
                                eval_date,
                                k,
                                TimeUnit::Months,
                                BusinessDayConvention::Unadjusted,
                                false,
                            )
                            .map_err(|e| e.to_string())?;
                        if d >= mat || dates.len() >= 119 {
                            dates.push(mat);
                            break;
                        }
                        dates.push(d);
                        k += 3;
                    }
                    dates
                } else {
                    fixing_dates
                        .iter()
                        .map(|d| to_ql_date(*d))
                        .collect::<Result<Vec<_>, _>>()?
                };
                out.push(CompiledHistTrade::AsianEq {
                    underlying_id: underlying_id.clone(),
                    currency: *currency,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    avg_type,
                    qty: *quantity,
                    strike: *strike,
                    fixing_dates: ql_fixings,
                    maturity: mat,
                });
            }
            HistVarInstrument::LookbackEquityOption {
                underlying_id,
                currency,
                option_type,
                position,
                style,
                quantity,
                strike,
                ..
            } => {
                out.push(CompiledHistTrade::LookbackEq {
                    underlying_id: underlying_id.clone(),
                    currency: *currency,
                    opt_type: option_type.into_ql(),
                    pos_sign: position.sign(),
                    style: *style,
                    qty: *quantity,
                    strike: *strike,
                    maturity: mat,
                });
            }
        }
    }
    Ok(out)
}

fn evaluate_scenario_book(
    scen: &MarketScenario,
    t0_date: Date,
    include_cf: bool,
    params: &ComputeHistoricalVarParams,
    handles: &MarketHandles,
    compiled: &[CompiledHistTrade],
) -> Result<(Vec<f64>, f64), String> {
    let val_date = scen.date;
    let dc_a365 = DayCountKind::Actual365Fixed.into_day_counter();

    let mut curves: BTreeMap<CurrencyKind, Arc<dyn YieldTermStructure>> = BTreeMap::new();
    for (&ccy, (dyn_c, _)) in &handles.dyn_curves {
        let curve = build_curve_from_scen(val_date, scen, ccy, &handles.tenors)?;
        dyn_c
            .update(Arc::clone(&curve))
            .map_err(|e| format!("Failed updating dynamic curve: {e}"))?;
        curves.insert(ccy, curve);
    }

    // Clear and seed fixings <= val_date from active scenario curves so spot-starting
    // and seasoned floating legs always resolve cleanly across Clean & Dirty dates.
    for (ccy, (ibor, fh)) in &handles.ibors {
        fh.clear_history(&ibor.name());
        let _ = ccy;
    }
    for tr in compiled {
        if let CompiledHistTrade::MultiLeg { legs, .. } = tr {
            for leg in legs {
                if let Some((ibor, fix_dates)) = &leg.ibor {
                    seed_fixings_up_to(ibor, fix_dates, val_date)?;
                }
            }
        }
    }

    let fx_to_base = |ccy: CurrencyKind| -> Result<f64, String> {
        if ccy == handles.base_currency {
            return Ok(1.0);
        }
        let code = currency_code(ccy);
        let raw_spot = scen
            .get(&RiskFactorKey::new(RiskFactorKeyType::FxSpot, code, 0))
            .map_err(|e| format!("Missing FX spot for {code}: {e}"))?;
        let joint = &handles.joint_spot_cals[&ccy];
        let spot_d = joint
            .advance(
                val_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| format!("Spot date calculation failed: {e}"))?;
        let df_dom = curves[&handles.base_currency]
            .discount(spot_d, true)
            .map_err(|e| e.to_string())?;
        let df_for = curves[&ccy].discount(spot_d, true).map_err(|e| e.to_string())?;
        Ok(raw_spot * df_dom / df_for)
    };

    let eq_vol = |eq_id: &str| -> Result<f64, String> {
        scen.get(&RiskFactorKey::new(
            RiskFactorKeyType::EquityVolatility,
            eq_id,
            0,
        ))
        .map_err(|_| format!("Missing equity volatility for '{eq_id}' in scenario."))
    };

    let eq_spot = |eq_id: &str| -> Result<f64, String> {
        scen.get(&RiskFactorKey::new(RiskFactorKeyType::EquitySpot, eq_id, 0))
            .map_err(|_| format!("Missing equity spot for '{eq_id}' in scenario."))
    };

    let fx_vol = |ccy: CurrencyKind, override_v: Option<f64>| -> f64 {
        if let Some(v) = override_v {
            return v;
        }
        if let Ok(v) = scen.get(&RiskFactorKey::new(
            RiskFactorKeyType::FxVolatility,
            currency_code(ccy),
            0,
        )) {
            return v;
        }
        params.fx_vols.get(&ccy).copied().unwrap_or(0.12)
    };

    let mut trade_npvs = Vec::with_capacity(compiled.len());
    let mut sum_port = 0.0;
    for tr in compiled {
        let npv = match tr {
            CompiledHistTrade::MultiLeg { legs, maturity } => {
                let mut total = 0.0;
                for lc in legs {
                    let fx = fx_to_base(lc.currency)?;
                    let leg_pv = eval_leg_with_spread(
                        lc,
                        val_date,
                        t0_date,
                        curves[&lc.currency].as_ref(),
                        &dc_a365,
                        include_cf,
                    )?;
                    total += lc.sign * leg_pv * fx;
                }
                let _ = maturity;
                total
            }
            CompiledHistTrade::FxForward {
                foreign_currency,
                sign,
                notional,
                strike,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let fx = fx_to_base(*foreign_currency)?;
                    if val_date == *maturity {
                        *sign * *notional * (fx - *strike)
                    } else {
                        let df_dom = curves[&handles.base_currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let df_for = curves[foreign_currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let _ = fx;
                        let raw_fx = scen
                            .get(&RiskFactorKey::new(
                                RiskFactorKeyType::FxSpot,
                                currency_code(*foreign_currency),
                                0,
                            ))
                            .map_err(|e| e.to_string())?;
                        let spot_d = handles.joint_spot_cals[foreign_currency]
                            .advance(
                                val_date,
                                2,
                                TimeUnit::Days,
                                BusinessDayConvention::Following,
                                false,
                            )
                            .map_err(|e| e.to_string())?;
                        let df_dom_sp = curves[&handles.base_currency]
                            .discount(spot_d, true)
                            .map_err(|e| e.to_string())?;
                        let df_for_sp = curves[foreign_currency]
                            .discount(spot_d, true)
                            .map_err(|e| e.to_string())?;
                        let fx_conv = raw_fx * df_dom_sp / df_for_sp;
                        *sign * *notional * (fx_conv * df_for - *strike * df_dom)
                    }
                }
            }
            CompiledHistTrade::FxOption {
                foreign_currency,
                opt_type,
                pos_sign,
                notional,
                strike,
                fx_vol_override,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let fx_conv = fx_to_base(*foreign_currency)?;
                    if val_date == *maturity {
                        *pos_sign * *notional * vanilla_intrinsic(fx_conv, *strike, *opt_type)
                    } else {
                        let df_dom = curves[&handles.base_currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let df_for = curves[foreign_currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let tau = dc_a365.year_fraction(val_date, *maturity);
                        let vol = fx_vol(*foreign_currency, *fx_vol_override);
                        *pos_sign
                            * *notional
                            * garman_kohlhagen_price(
                                fx_conv, *strike, df_dom, df_for, vol, tau, *opt_type,
                            )
                    }
                }
            }
            CompiledHistTrade::EuropeanEq {
                underlying_id,
                currency,
                opt_type,
                pos_sign,
                qty,
                strike,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let s = eq_spot(underlying_id)?;
                    let fx = fx_to_base(*currency)?;
                    if val_date == *maturity {
                        *pos_sign * *qty * fx * vanilla_intrinsic(s, *strike, *opt_type)
                    } else {
                        let vol = eq_vol(underlying_id)?;
                        let div = params
                            .equity_dividend_yields
                            .get(underlying_id)
                            .copied()
                            .unwrap_or(0.0);
                        let df = curves[currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let tau = dc_a365.year_fraction(val_date, *maturity);
                        *pos_sign
                            * *qty
                            * fx
                            * black_bsm_price(s, *strike, df, div, vol, tau, *opt_type)
                    }
                }
            }
            CompiledHistTrade::BarrierEq {
                underlying_id,
                currency,
                opt_type,
                pos_sign,
                barrier_type,
                qty,
                strike,
                barrier,
                rebate,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let s = eq_spot(underlying_id)?;
                    let fx = fx_to_base(*currency)?;
                    let vol = eq_vol(underlying_id)?;
                    let div = params
                        .equity_dividend_yields
                        .get(underlying_id)
                        .copied()
                        .unwrap_or(0.0);
                    let unit_val = if val_date == *maturity {
                        if is_barrier_hit(*barrier_type, s, *barrier) {
                            match barrier_type {
                                BarrierType::DownOut | BarrierType::UpOut => *rebate,
                                BarrierType::DownIn | BarrierType::UpIn => {
                                    vanilla_intrinsic(s, *strike, *opt_type)
                                }
                            }
                        } else {
                            match barrier_type {
                                BarrierType::DownOut | BarrierType::UpOut => {
                                    vanilla_intrinsic(s, *strike, *opt_type)
                                }
                                BarrierType::DownIn | BarrierType::UpIn => *rebate,
                            }
                        }
                    } else {
                        let df = curves[currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        if is_barrier_hit(*barrier_type, s, *barrier) {
                            match barrier_type {
                                BarrierType::DownOut | BarrierType::UpOut => *rebate * df,
                                BarrierType::DownIn | BarrierType::UpIn => {
                                    let tau = dc_a365.year_fraction(val_date, *maturity);
                                    black_bsm_price(s, *strike, df, div, vol, tau, *opt_type)
                                }
                            }
                        } else {
                            let proc = make_sim_bsm_process(
                                val_date, s, df, *maturity, div, vol, &dc_a365, false,
                            )?;
                            let opt = BarrierOption::new(
                                *barrier_type,
                                *barrier,
                                *rebate,
                                PlainVanillaPayoff::new(*opt_type, *strike),
                                Exercise::european(*maturity),
                            );
                            AnalyticBarrierEngine::new(proc)
                                .calculate(&opt)
                                .map_err(|e| format!("AnalyticBarrierEngine failed: {e}"))?
                                .value
                        }
                    };
                    *pos_sign * *qty * fx * unit_val
                }
            }
            CompiledHistTrade::AsianEq {
                underlying_id,
                currency,
                opt_type,
                pos_sign,
                avg_type,
                qty,
                strike,
                fixing_dates,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let s = eq_spot(underlying_id)?;
                    let fx = fx_to_base(*currency)?;
                    let vol = eq_vol(underlying_id)?;
                    let div = params
                        .equity_dividend_yields
                        .get(underlying_id)
                        .copied()
                        .unwrap_or(0.0);
                    let past_cnt = fixing_dates.iter().filter(|&&d| d <= val_date).count();
                    let future: Vec<Date> =
                        fixing_dates.iter().copied().filter(|&d| d > val_date).collect();
                    let unit_val = if val_date == *maturity || future.is_empty() {
                        let intr = vanilla_intrinsic(s, *strike, *opt_type);
                        if val_date == *maturity {
                            intr
                        } else {
                            let df = curves[currency]
                                .discount(*maturity, true)
                                .map_err(|e| e.to_string())?;
                            intr * df
                        }
                    } else {
                        let df = curves[currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let proc = make_sim_bsm_process(
                            val_date, s, df, *maturity, div, vol, &dc_a365, false,
                        )?;
                        let acc = match avg_type {
                            AverageType::Arithmetic => s * (past_cnt as f64),
                            AverageType::Geometric => {
                                if past_cnt == 0 {
                                    1.0
                                } else {
                                    s.powi(past_cnt as i32)
                                }
                            }
                        };
                        let opt = DiscreteAveragingAsianOption::seasoned(
                            *avg_type,
                            acc,
                            past_cnt,
                            future,
                            PlainVanillaPayoff::new(*opt_type, *strike),
                            Exercise::european(*maturity),
                        )
                        .map_err(|e| format!("Asian build failed: {e}"))?;
                        match avg_type {
                            AverageType::Arithmetic => TurnbullWakemanAsianEngine::new(proc)
                                .calculate(&opt)
                                .map_err(|e| format!("TurnbullWakemanAsianEngine failed: {e}"))?
                                .value,
                            AverageType::Geometric => {
                                AnalyticDiscreteGeometricAveragePriceAsianEngine::new(proc)
                                    .calculate(&opt)
                                    .map_err(|e| format!("GeometricAsianEngine failed: {e}"))?
                                    .value
                            }
                        }
                    };
                    *pos_sign * *qty * fx * unit_val
                }
            }
            CompiledHistTrade::LookbackEq {
                underlying_id,
                currency,
                opt_type,
                pos_sign,
                style,
                qty,
                strike,
                maturity,
            } => {
                if val_date > *maturity {
                    0.0
                } else {
                    let s = eq_spot(underlying_id)?;
                    let fx = fx_to_base(*currency)?;
                    let vol = eq_vol(underlying_id)?;
                    let div = params
                        .equity_dividend_yields
                        .get(underlying_id)
                        .copied()
                        .unwrap_or(0.0);
                    let unit_val = if val_date == *maturity {
                        match style {
                            LookbackStyle::FixedStrike => {
                                vanilla_intrinsic(s, strike.unwrap_or(0.0), *opt_type)
                            }
                            LookbackStyle::FloatingStrike => 0.0,
                        }
                    } else {
                        let df = curves[currency]
                            .discount(*maturity, true)
                            .map_err(|e| e.to_string())?;
                        let proc = make_sim_bsm_process(
                            val_date, s, df, *maturity, div, vol, &dc_a365, true,
                        )?;
                        let ex = Exercise::european(*maturity);
                        match style {
                            LookbackStyle::FixedStrike => {
                                let k = strike.ok_or("Missing FixedStrike lookback strike")?;
                                let opt = ContinuousFixedLookbackOption::new(
                                    s,
                                    PlainVanillaPayoff::new(*opt_type, k),
                                    ex,
                                )
                                .map_err(|e| format!("FixedLookback build failed: {e}"))?;
                                AnalyticContinuousFixedLookbackEngine::new(proc)
                                    .calculate(&opt)
                                    .map_err(|e| format!("FixedLookbackEngine failed: {e}"))?
                                    .value
                            }
                            LookbackStyle::FloatingStrike => {
                                let opt = ContinuousFloatingLookbackOption::new(s, *opt_type, ex)
                                    .map_err(|e| format!("FloatingLookback build failed: {e}"))?;
                                AnalyticContinuousFloatingLookbackEngine::new(proc)
                                    .calculate(&opt)
                                    .map_err(|e| format!("FloatingLookbackEngine failed: {e}"))?
                                    .value
                            }
                        }
                    };
                    *pos_sign * *qty * fx * unit_val
                }
            }
        };
        trade_npvs.push(npv);
        sum_port += npv;
    }

    Ok((trade_npvs, sum_port))
}

fn eval_leg_with_spread(
    lc: &LegComponent,
    val_date: Date,
    t0_date: Date,
    disc_curve: &dyn YieldTermStructure,
    dc_a365: &DayCounter,
    include_cf: bool,
) -> Result<f64, String> {
    let mut pv = 0.0;
    let discount_with_spread = |d: Date| -> Result<f64, String> {
        let df = disc_curve.discount(d, true).map_err(|e| e.to_string())?;
        if lc.credit_spread.abs() > 1e-12 {
            let tau = dc_a365.year_fraction(val_date, d);
            Ok(df * (-lc.credit_spread * tau).exp())
        } else {
            Ok(df)
        }
    };
    for cf in &lc.leg {
        let d = cf.date();
        if d > val_date {
            let amt = cf.amount(val_date).map_err(|e| e.to_string())?;
            pv += amt * discount_with_spread(d)?;
        } else if include_cf && d > t0_date && d <= val_date {
            let amt = cf.amount(val_date).map_err(|e| e.to_string())?;
            pv += amt;
        }
    }
    if let Some(exch_d) = lc.exch_date {
        if exch_d > val_date {
            pv += lc.exch_amount * discount_with_spread(exch_d)?;
        } else if include_cf && exch_d > t0_date && exch_d <= val_date {
            pv += lc.exch_amount;
        }
    }
    Ok(pv)
}

fn seed_fixings_up_to(
    ibor: &Arc<IborIndex>,
    fix_dates: &BTreeSet<Date>,
    val_date: Date,
) -> Result<(), String> {
    let mut spot_d = val_date;
    for _ in 0..10 {
        if ibor.is_valid_fixing_date(spot_d) {
            break;
        }
        spot_d = spot_d
            .checked_add_days(1)
            .map_err(|e| format!("Date overflow seeding fixing: {e}"))?;
    }
    let spot_rate = ibor
        .forecast_fixing(spot_d)
        .map_err(|e| format!("Spot IBOR fixing forecast failed: {e}"))?;
    let name = ibor.name();
    for &fd in fix_dates.range(..=val_date) {
        ibor.fixing_history()
            .add_fixing(&name, fd, spot_rate, |_| true, true)
            .map_err(|e| format!("Failed seeding fixing {fd}: {e}"))?;
    }
    Ok(())
}
