//! `price_interest_rate_swap` tool adapter around Rustingale's `VanillaSwap`.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::engines::DiscountingSwapEngine;
use rustingale::instruments::{PricingEngine, SwapType, VanillaSwap, VanillaSwapTerms};
use rustingale::{DateGenerationRule, Period, Schedule};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{
    BusinessDayConventionKind, CalendarKind, CurrencyKind, CurveInput, DayCountKind, FrequencyKind,
};
use crate::validation::{ensure_finite, parse_tenor, to_ql_date};

/// Fixed-vs-floating swap side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SwapSideKind {
    /// Pay fixed rate, receive floating rate
    Payer,
    /// Receive fixed rate, pay floating rate
    Receiver,
}

/// Schedule specification for a swap's fixed or floating leg.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwapScheduleSpec {
    /// Swap effective/start date (YYYY-MM-DD).
    pub effective_date: NaiveDate,
    /// Swap termination/maturity date (YYYY-MM-DD).
    pub termination_date: NaiveDate,
    /// Holiday calendar.
    #[serde(default = "default_calendar")]
    pub calendar: CalendarKind,
    /// Fixed-leg payment frequency (defaults to Annual).
    #[serde(default = "default_fixed_frequency")]
    pub fixed_frequency: FrequencyKind,
    /// Floating-leg index/payment frequency (defaults to Semiannual).
    #[serde(default = "default_floating_frequency")]
    pub floating_frequency: FrequencyKind,
    /// Business-day convention (defaults to ModifiedFollowing).
    #[serde(default = "default_convention")]
    pub convention: BusinessDayConventionKind,
    /// Fixed-leg day-count convention (defaults to Thirty360).
    #[serde(default = "default_fixed_day_count")]
    pub fixed_day_count: DayCountKind,
    /// Floating-leg day-count convention (defaults to Actual360).
    #[serde(default = "default_floating_day_count")]
    pub floating_day_count: DayCountKind,
    /// Floating IBOR index tenor (e.g., "3M", "6M"; defaults to "6M").
    #[serde(default = "default_index_tenor")]
    #[schemars(regex(pattern = r"^\d+[MY]$"))]
    pub index_tenor: String,
    /// Swap currency (defaults to USD).
    #[serde(default = "default_currency")]
    pub currency: CurrencyKind,
}

const fn default_calendar() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_fixed_frequency() -> FrequencyKind {
    FrequencyKind::Annual
}

const fn default_floating_frequency() -> FrequencyKind {
    FrequencyKind::Semiannual
}

const fn default_convention() -> BusinessDayConventionKind {
    BusinessDayConventionKind::ModifiedFollowing
}

const fn default_fixed_day_count() -> DayCountKind {
    DayCountKind::Thirty360
}

const fn default_floating_day_count() -> DayCountKind {
    DayCountKind::Actual360
}

fn default_index_tenor() -> String {
    "6M".into()
}

const fn default_currency() -> CurrencyKind {
    CurrencyKind::USD
}

/// Input parameters for `price_interest_rate_swap`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceSwapParams {
    /// Payer (pay fixed) or Receiver (receive fixed).
    #[serde(default = "default_side")]
    pub swap_type: SwapSideKind,
    /// Swap notional principal.
    #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
    pub notional: f64,
    /// Fixed leg coupon rate as decimal (e.g., 0.04 for 4.0%).
    #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
    pub fixed_rate_decimal: f64,
    /// Floating leg spread as decimal (default 0.0).
    #[serde(default)]
    #[schemars(extend("minimum" = -0.10, "maximum" = 0.50))]
    pub floating_spread_decimal: f64,
    /// Swap schedule and leg conventions.
    pub schedule: SwapScheduleSpec,
    /// Discount yield curve (`cached`, `flat`, or `bootstrapped`).
    pub discount_curve: CurveInput,
    /// Floating-rate projection curve (`cached`, `flat`, or `bootstrapped`). Defaults to `discount_curve` if omitted.
    #[serde(default)]
    pub projection_curve: Option<CurveInput>,
}

const fn default_side() -> SwapSideKind {
    SwapSideKind::Payer
}

impl PriceSwapParams {
    /// Validates notional, fixed rate, dates, and curve specs.
    pub fn validate(&self) -> Result<(), String> {
        if !self.notional.is_finite() || !(1.0..=1_000_000_000_000.0).contains(&self.notional) {
            return Err("notional must be finite and in [1.0, 1e12].".into());
        }
        if !self.fixed_rate_decimal.is_finite() || !(-0.10..=1.0).contains(&self.fixed_rate_decimal)
        {
            return Err("fixed_rate_decimal must be finite and in [-0.10, 1.0].".into());
        }
        if !self.floating_spread_decimal.is_finite()
            || !(-0.10..=0.50).contains(&self.floating_spread_decimal)
        {
            return Err("floating_spread_decimal must be finite and in [-0.10, 0.50].".into());
        }
        if self.schedule.termination_date <= self.schedule.effective_date {
            return Err("schedule.termination_date must be strictly after effective_date.".into());
        }
        let _ = parse_tenor(&self.schedule.index_tenor)?;
        self.discount_curve.validate()?;
        if let Some(proj) = &self.projection_curve {
            proj.validate()?;
        }
        Ok(())
    }
}

/// Output payload for `price_interest_rate_swap`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceSwapOutput {
    /// Net present value of the swap.
    pub npv: f64,
    /// Par fixed rate (as decimal) at which swap NPV equals zero.
    pub fair_rate_decimal: f64,
    /// Fair floating spread (as decimal) at which swap NPV equals zero.
    pub fair_spread_decimal: f64,
    /// Present value of 1 basis point on the fixed leg.
    pub fixed_leg_bps: f64,
    /// Present value of 1 basis point on the floating leg.
    pub floating_leg_bps: f64,
    /// Fixed leg NPV.
    pub fixed_leg_npv: f64,
    /// Floating leg NPV.
    pub floating_leg_npv: f64,
}

/// Prices a vanilla fixed-vs-floating interest rate swap.
pub fn run(params: &PriceSwapParams, cache: &CurveCache) -> Result<PriceSwapOutput, String> {
    params.validate()?;

    let (discount_curve, ref_date) = params.discount_curve.resolve(cache)?;
    let (projection_curve, _) = match &params.projection_curve {
        Some(p) => p.resolve(cache)?,
        None => (Arc::clone(&discount_curve), ref_date),
    };

    let start = to_ql_date(params.schedule.effective_date)?;
    let end = to_ql_date(params.schedule.termination_date)?;
    let cal = params.schedule.calendar.into_calendar();
    let conv = params.schedule.convention.into_ql();

    let fixed_schedule = Schedule::new(
        start,
        end,
        Period::from_frequency(params.schedule.fixed_frequency.into_ql())
            .map_err(|e| e.to_string())?,
        cal.clone(),
        conv,
        conv,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Failed to build fixed schedule: {e}"))?;

    let floating_schedule = Schedule::new(
        start,
        end,
        Period::from_frequency(params.schedule.floating_frequency.into_ql())
            .map_err(|e| e.to_string())?,
        cal,
        conv,
        conv,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Failed to build floating schedule: {e}"))?;

    let index_period = parse_tenor(&params.schedule.index_tenor)?;
    let ibor = params
        .schedule
        .currency
        .default_ibor_index(index_period, Some(projection_curve))?;

    let swap_type = match params.swap_type {
        SwapSideKind::Payer => SwapType::Payer,
        SwapSideKind::Receiver => SwapType::Receiver,
    };

    let swap = VanillaSwap::new(VanillaSwapTerms {
        swap_type,
        nominal: params.notional,
        fixed_schedule,
        fixed_rate: params.fixed_rate_decimal,
        fixed_day_count: params.schedule.fixed_day_count.into_day_counter(),
        floating_schedule,
        ibor_index: Arc::new(ibor),
        spread: params.floating_spread_decimal,
        floating_day_count: params.schedule.floating_day_count.into_day_counter(),
        payment_convention: Some(conv),
        use_indexed_coupons: None,
    })
    .map_err(|e| format!("Invalid VanillaSwap: {e}"))?;

    let engine = DiscountingSwapEngine::new(discount_curve, ref_date);
    let results = engine
        .calculate(&swap)
        .map_err(|e| format!("Swap pricing failed: {e}"))?;

    let fair_rate = swap
        .fair_rate(&results)
        .map_err(|e| format!("Fair rate calculation failed: {e}"))?;
    let fair_spread = swap
        .fair_spread(&results)
        .map_err(|e| format!("Fair spread calculation failed: {e}"))?;

    let fixed_leg_npv = *results.leg_npv.first().unwrap_or(&0.0);
    let floating_leg_npv = *results.leg_npv.get(1).unwrap_or(&0.0);
    let fixed_leg_bps = *results.leg_bps.first().unwrap_or(&0.0);
    let floating_leg_bps = *results.leg_bps.get(1).unwrap_or(&0.0);

    ensure_finite(&[
        ("npv", results.value),
        ("fair_rate_decimal", fair_rate),
        ("fair_spread_decimal", fair_spread),
        ("fixed_leg_bps", fixed_leg_bps),
        ("floating_leg_bps", floating_leg_bps),
        ("fixed_leg_npv", fixed_leg_npv),
        ("floating_leg_npv", floating_leg_npv),
    ])?;

    Ok(PriceSwapOutput {
        npv: results.value,
        fair_rate_decimal: fair_rate,
        fair_spread_decimal: fair_spread,
        fixed_leg_bps,
        floating_leg_bps,
        fixed_leg_npv,
        floating_leg_npv,
    })
}
