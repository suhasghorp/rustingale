//! `price_swaption` and `price_capfloor` tool adapters for European/Bermudan swaptions and caps/floors/collars.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::cashflows::IborLeg;
use rustingale::engines::capfloor::{
    BachelierCapFloorEngine, BlackCapFloorEngine, CapFloorImpliedVolatility,
    cap_floor_implied_volatility,
};
use rustingale::engines::swaption::{
    BachelierSwaptionEngine, BlackSwaptionEngine, FdHullWhiteSwaptionEngine, TreeSwaptionEngine,
};
use rustingale::instruments::{
    CapFloor, CapFloorType, PricingEngine, SwapType, Swaption, SwaptionResults, VanillaSwap,
    VanillaSwapTerms,
};
use rustingale::models::shortrate::HullWhite;
use rustingale::termstructures::volatility::VolatilityType;
use rustingale::{DateGenerationRule, Exercise, Period, Schedule};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{
    BusinessDayConventionKind, CalendarKind, CurrencyKind, CurveInput, DayCountKind, FrequencyKind,
};
use crate::tools::swap::SwapSideKind;
use crate::validation::{ensure_finite, parse_tenor, to_ql_date};

// ---------------------------------------------------------------------------
// price_swaption
// ---------------------------------------------------------------------------

/// Swaption pricing model / engine selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SwaptionModelKind {
    /// Black-76 (lognormal or shifted-lognormal) European swaption model.
    Black,
    /// Bachelier (normal) European swaption model.
    Bachelier,
    /// Hull-White 1-factor trinomial lattice tree (supports European & Bermudan).
    HullWhiteTree,
    /// Hull-White 1-factor finite-difference PDE solver (supports European & Bermudan).
    HullWhiteFd,
}

const fn default_payer() -> SwapSideKind {
    SwapSideKind::Payer
}

const fn default_usd() -> CurrencyKind {
    CurrencyKind::USD
}

const fn default_target_cal() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_mod_fol() -> BusinessDayConventionKind {
    BusinessDayConventionKind::ModifiedFollowing
}

const fn default_annual() -> FrequencyKind {
    FrequencyKind::Annual
}

const fn default_semiannual() -> FrequencyKind {
    FrequencyKind::Semiannual
}

const fn default_thirty360() -> DayCountKind {
    DayCountKind::Thirty360
}

const fn default_act360() -> DayCountKind {
    DayCountKind::Actual360
}

const fn default_act365() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

fn default_index_tenor() -> String {
    "6M".into()
}

const fn default_swaption_model() -> SwaptionModelKind {
    SwaptionModelKind::Black
}

const fn default_hw_a() -> f64 {
    0.05
}

const fn default_hw_sigma() -> f64 {
    0.01
}

const fn default_steps() -> usize {
    50
}

/// Input parameters for `price_swaption`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceSwaptionParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Strictly increasing exercise dates (1 date for European; multiple dates for Bermudan).
    #[schemars(length(min = 1, max = 60))]
    pub exercise_dates: Vec<NaiveDate>,
    /// Underlying swap effective/start date (YYYY-MM-DD).
    pub swap_start_date: NaiveDate,
    /// Underlying swap maturity date (YYYY-MM-DD).
    pub swap_maturity_date: NaiveDate,
    /// Swap notional principal.
    #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
    pub notional: f64,
    /// Underlying swap fixed coupon rate (decimal, e.g., `0.04`).
    pub fixed_rate_decimal: f64,
    /// Underlying swap side (`payer` or `receiver`, default `payer`).
    #[serde(default = "default_payer")]
    pub swap_type: SwapSideKind,
    /// Swap currency (default `USD`).
    #[serde(default = "default_usd")]
    pub currency: CurrencyKind,
    /// Holiday calendar (default `TARGET`).
    #[serde(default = "default_target_cal")]
    pub calendar: CalendarKind,
    /// Business-day convention (default `ModifiedFollowing`).
    #[serde(default = "default_mod_fol")]
    pub convention: BusinessDayConventionKind,
    /// Fixed-leg payment frequency (default `Annual`).
    #[serde(default = "default_annual")]
    pub fixed_frequency: FrequencyKind,
    /// Floating-leg payment frequency (default `Semiannual`).
    #[serde(default = "default_semiannual")]
    pub floating_frequency: FrequencyKind,
    /// Fixed-leg day count (default `Thirty360`).
    #[serde(default = "default_thirty360")]
    pub fixed_day_count: DayCountKind,
    /// Floating-leg day count (default `Actual360`).
    #[serde(default = "default_act360")]
    pub floating_day_count: DayCountKind,
    /// Floating IBOR index tenor (default `"6M"`).
    #[serde(default = "default_index_tenor")]
    #[schemars(regex(pattern = r"^\d+[MY]$"))]
    pub index_tenor: String,
    /// Discount yield curve (`cached`, `flat`, or `bootstrapped`).
    pub discount_curve: CurveInput,
    /// Optional floating projection curve (defaults to `discount_curve`).
    #[serde(default)]
    pub projection_curve: Option<CurveInput>,
    /// Pricing model (`black`, `bachelier`, `hull_white_tree`, `hull_white_fd`, default `black`).
    #[serde(default = "default_swaption_model")]
    pub model: SwaptionModelKind,
    /// Flat volatility (decimal) for `black` or `bachelier` models.
    #[serde(default)]
    pub vol_decimal: Option<f64>,
    /// Shifted-lognormal displacement for `black` (default `0.0`).
    #[serde(default)]
    pub displacement: f64,
    /// Hull-White mean reversion $a > 0$ (default `0.05`).
    #[serde(default = "default_hw_a")]
    pub hw_a: f64,
    /// Hull-White volatility $\sigma > 0$ (default `0.01`).
    #[serde(default = "default_hw_sigma")]
    pub hw_sigma: f64,
    /// Time/spatial steps for tree or FDM (`10..=200`, default `50`).
    #[serde(default = "default_steps")]
    #[schemars(range(min = 10, max = 200))]
    pub grid_steps: usize,
}

/// Output payload for `price_swaption`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceSwaptionOutput {
    /// Present value (NPV) of the swaption.
    pub npv: f64,
    /// Exercise style (`european` or `bermudan`).
    pub exercise_style: String,
    /// Pricing model used.
    pub model: String,
    /// ATM forward swap rate (populated for Black/Bachelier).
    pub atm_forward_rate: Option<f64>,
    /// Swap annuity factor (populated for Black/Bachelier).
    pub annuity: Option<f64>,
    /// Option delta w.r.t. forward swap rate, when populated.
    pub delta: Option<f64>,
    /// Option vega, when populated.
    pub vega: Option<f64>,
}

impl PriceSwaptionParams {
    /// Validates dates, rates, and model parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.exercise_dates.is_empty() || self.exercise_dates.len() > 60 {
            return Err("exercise_dates must contain 1..=60 dates.".into());
        }
        for (i, &d) in self.exercise_dates.iter().enumerate() {
            if d <= self.evaluation_date || d >= self.swap_maturity_date {
                return Err(
                    "Each exercise_date must satisfy evaluation_date < exercise_date < swap_maturity_date."
                        .into(),
                );
            }
            if i > 0 && d <= self.exercise_dates[i - 1] {
                return Err("exercise_dates must be strictly increasing.".into());
            }
        }
        if self.swap_maturity_date <= self.swap_start_date {
            return Err("swap_maturity_date must be strictly after swap_start_date.".into());
        }
        if !self.notional.is_finite() || self.notional <= 0.0 {
            return Err("notional must be finite and positive.".into());
        }
        if !self.fixed_rate_decimal.is_finite() || !self.displacement.is_finite() {
            return Err("fixed_rate_decimal and displacement must be finite.".into());
        }
        let _ = parse_tenor(&self.index_tenor)?;
        self.discount_curve.validate()?;
        if let Some(proj) = &self.projection_curve {
            proj.validate()?;
        }
        if !matches!(self.grid_steps, 10..=200) {
            return Err("grid_steps must be in 10..=200.".into());
        }
        match self.model {
            SwaptionModelKind::Black | SwaptionModelKind::Bachelier => {
                if self.exercise_dates.len() != 1 {
                    return Err(
                        "Black and Bachelier swaption engines require 1 exercise_date (European). Use `hull_white_tree` or `hull_white_fd` for Bermudan."
                            .into(),
                    );
                }
                let vol = self.vol_decimal.ok_or_else(|| {
                    "vol_decimal is required for Black and Bachelier swaption models.".to_string()
                })?;
                if !vol.is_finite() || vol <= 0.0 {
                    return Err("vol_decimal must be finite and positive.".into());
                }
            }
            SwaptionModelKind::HullWhiteTree | SwaptionModelKind::HullWhiteFd => {
                if !self.hw_a.is_finite()
                    || self.hw_a <= 0.0
                    || !self.hw_sigma.is_finite()
                    || self.hw_sigma <= 0.0
                {
                    return Err("hw_a and hw_sigma must be finite and positive.".into());
                }
            }
        }
        Ok(())
    }
}

/// Prices a European or Bermudan swaption.
pub fn run_swaption(
    params: &PriceSwaptionParams,
    cache: &CurveCache,
) -> Result<PriceSwaptionOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let (discount_curve, _) = params.discount_curve.resolve(cache)?;
    let projection_curve = match &params.projection_curve {
        Some(p) => p.resolve(cache)?.0,
        None => Arc::clone(&discount_curve),
    };

    let start = to_ql_date(params.swap_start_date)?;
    let end = to_ql_date(params.swap_maturity_date)?;
    let cal = params.calendar.into_calendar();
    let conv = params.convention.into_ql();

    let fixed_schedule = Schedule::new(
        start,
        end,
        Period::from_frequency(params.fixed_frequency.into_ql()).map_err(|e| e.to_string())?,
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
        Period::from_frequency(params.floating_frequency.into_ql()).map_err(|e| e.to_string())?,
        cal,
        conv,
        conv,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Failed to build floating schedule: {e}"))?;

    let ibor = params
        .currency
        .default_ibor_index(parse_tenor(&params.index_tenor)?, Some(projection_curve))?;

    let swap_type = match params.swap_type {
        SwapSideKind::Payer => SwapType::Payer,
        SwapSideKind::Receiver => SwapType::Receiver,
    };

    let swap = VanillaSwap::new(VanillaSwapTerms {
        swap_type,
        nominal: params.notional,
        fixed_schedule,
        fixed_rate: params.fixed_rate_decimal,
        fixed_day_count: params.fixed_day_count.into_day_counter(),
        floating_schedule,
        ibor_index: Arc::new(ibor),
        spread: 0.0,
        floating_day_count: params.floating_day_count.into_day_counter(),
        payment_convention: Some(conv),
        use_indexed_coupons: None,
    })
    .map_err(|e| format!("Invalid underlying VanillaSwap: {e}"))?;

    let (exercise, style_label) = if params.exercise_dates.len() == 1 {
        (
            Exercise::european(to_ql_date(params.exercise_dates[0])?),
            "european",
        )
    } else {
        let mut ex_dates = Vec::with_capacity(params.exercise_dates.len());
        for &d in &params.exercise_dates {
            ex_dates.push(to_ql_date(d)?);
        }
        (
            Exercise::bermudan(ex_dates, false)
                .map_err(|e| format!("Exercise::bermudan failed: {e}"))?,
            "bermudan",
        )
    };

    let swaption = Swaption::physical(swap, exercise);
    let dc = DayCountKind::Actual365Fixed.into_day_counter();

    let (results, model_label): (SwaptionResults, &str) = match params.model {
        SwaptionModelKind::Black => {
            let vol = params.vol_decimal.unwrap_or(0.0);
            let res =
                BlackSwaptionEngine::new(discount_curve, vol, dc, params.displacement, eval_date)
                    .calculate(&swaption)
                    .map_err(|e| format!("BlackSwaptionEngine failed: {e}"))?;
            (res, "black")
        }
        SwaptionModelKind::Bachelier => {
            let vol = params.vol_decimal.unwrap_or(0.0);
            let res = BachelierSwaptionEngine::new(discount_curve, vol, dc, eval_date)
                .calculate(&swaption)
                .map_err(|e| format!("BachelierSwaptionEngine failed: {e}"))?;
            (res, "bachelier")
        }
        SwaptionModelKind::HullWhiteTree => {
            let hw = Arc::new(
                HullWhite::new(discount_curve, params.hw_a, params.hw_sigma)
                    .map_err(|e| format!("HullWhite model failed: {e}"))?,
            );
            let res = TreeSwaptionEngine::new(hw, params.grid_steps, eval_date)
                .calculate(&swaption)
                .map_err(|e| format!("TreeSwaptionEngine failed: {e}"))?;
            (res, "hull_white_tree")
        }
        SwaptionModelKind::HullWhiteFd => {
            let hw = Arc::new(
                HullWhite::new(discount_curve, params.hw_a, params.hw_sigma)
                    .map_err(|e| format!("HullWhite model failed: {e}"))?,
            );
            let res = FdHullWhiteSwaptionEngine::new(hw, eval_date)
                .with_t_grid(params.grid_steps)
                .with_x_grid(params.grid_steps)
                .calculate(&swaption)
                .map_err(|e| format!("FdHullWhiteSwaptionEngine failed: {e}"))?;
            (res, "hull_white_fd")
        }
    };

    ensure_finite(&[("npv", results.value)])?;

    let is_analytic = matches!(
        params.model,
        SwaptionModelKind::Black | SwaptionModelKind::Bachelier
    );
    Ok(PriceSwaptionOutput {
        npv: results.value,
        exercise_style: style_label.to_string(),
        model: model_label.to_string(),
        atm_forward_rate: is_analytic
            .then_some(results.atm_forward)
            .filter(|v| v.is_finite()),
        annuity: is_analytic
            .then_some(results.annuity)
            .filter(|v| v.is_finite()),
        delta: is_analytic
            .then_some(results.delta)
            .filter(|v| v.is_finite()),
        vega: is_analytic
            .then_some(results.vega)
            .filter(|v| v.is_finite()),
    })
}

// ---------------------------------------------------------------------------
// price_capfloor
// ---------------------------------------------------------------------------

/// Interest-rate Cap / Floor / Collar payoff side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapFloorKind {
    /// Interest-rate Cap.
    Cap,
    /// Interest-rate Floor.
    Floor,
    /// Zero/net Collar (long Cap at `cap_rate_decimal`, short Floor at `floor_rate_decimal`).
    Collar,
}

/// Cap/floor volatility model choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapFloorModelKind {
    /// Black-76 (lognormal or shifted-lognormal).
    Black,
    /// Bachelier (normal).
    Bachelier,
}

const fn default_cf_model() -> CapFloorModelKind {
    CapFloorModelKind::Black
}

const fn default_cf_freq() -> FrequencyKind {
    FrequencyKind::Quarterly
}

fn default_cf_index_tenor() -> String {
    "3M".into()
}

/// Input parameters for `price_capfloor`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceCapFloorParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Cap/floor start date (YYYY-MM-DD).
    pub start_date: NaiveDate,
    /// Cap/floor maturity date (YYYY-MM-DD).
    pub maturity_date: NaiveDate,
    /// Notional principal.
    #[schemars(extend("minimum" = 1.0, "maximum" = 1_000_000_000_000.0))]
    pub notional: f64,
    /// Instrument kind (`cap`, `floor`, or `collar`).
    pub cap_floor_type: CapFloorKind,
    /// Cap strike rate as decimal (required for `cap` and `collar`).
    #[serde(default)]
    pub cap_rate_decimal: Option<f64>,
    /// Floor strike rate as decimal (required for `floor` and `collar`).
    #[serde(default)]
    pub floor_rate_decimal: Option<f64>,
    /// Currency (default `USD`).
    #[serde(default = "default_usd")]
    pub currency: CurrencyKind,
    /// Holiday calendar (default `TARGET`).
    #[serde(default = "default_target_cal")]
    pub calendar: CalendarKind,
    /// Coupon frequency (default `Quarterly`).
    #[serde(default = "default_cf_freq")]
    pub frequency: FrequencyKind,
    /// IBOR index tenor (default `"3M"`).
    #[serde(default = "default_cf_index_tenor")]
    #[schemars(regex(pattern = r"^\d+[MY]$"))]
    pub index_tenor: String,
    /// Floating-leg day count (default `Actual360`).
    #[serde(default = "default_act360")]
    pub day_count: DayCountKind,
    /// Discount yield curve (`cached`, `flat`, or `bootstrapped`).
    pub discount_curve: CurveInput,
    /// Optional floating projection curve (defaults to `discount_curve`).
    #[serde(default)]
    pub projection_curve: Option<CurveInput>,
    /// Pricing model (`black` or `bachelier`, default `black`).
    #[serde(default = "default_cf_model")]
    pub model: CapFloorModelKind,
    /// Flat volatility (decimal).
    pub vol_decimal: f64,
    /// Displacement shift for shifted-lognormal `black` (default `0.0`).
    #[serde(default)]
    pub displacement: f64,
    /// Optional observed market price to invert into flat implied volatility.
    #[serde(default)]
    pub target_price: Option<f64>,
}

/// Output payload for `price_capfloor`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceCapFloorOutput {
    /// Present value (NPV) of the cap, floor, or collar.
    pub npv: f64,
    /// Flat forward ATM par rate of the underlying floating leg.
    pub atm_rate: f64,
    /// Total vega across all optionlets.
    pub vega: f64,
    /// Number of caplets/floorlets in the schedule.
    pub optionlet_count: usize,
    /// Implied volatility solved from `target_price`, when `target_price` is supplied.
    pub implied_vol_decimal: Option<f64>,
}

impl PriceCapFloorParams {
    /// Validates strike requirements, dates, and curve specs.
    pub fn validate(&self) -> Result<(), String> {
        if self.maturity_date <= self.start_date {
            return Err("maturity_date must be strictly after start_date.".into());
        }
        if !self.notional.is_finite() || self.notional <= 0.0 {
            return Err("notional must be finite and positive.".into());
        }
        if !self.vol_decimal.is_finite() || self.vol_decimal <= 0.0 {
            return Err("vol_decimal must be finite and positive.".into());
        }
        if !self.displacement.is_finite() {
            return Err("displacement must be finite.".into());
        }
        let _ = parse_tenor(&self.index_tenor)?;
        self.discount_curve.validate()?;
        if let Some(proj) = &self.projection_curve {
            proj.validate()?;
        }
        match self.cap_floor_type {
            CapFloorKind::Cap => {
                if self.cap_rate_decimal.is_none_or(|v| !v.is_finite()) {
                    return Err("cap_rate_decimal is required for Cap.".into());
                }
            }
            CapFloorKind::Floor => {
                if self.floor_rate_decimal.is_none_or(|v| !v.is_finite()) {
                    return Err("floor_rate_decimal is required for Floor.".into());
                }
            }
            CapFloorKind::Collar => {
                let c = self
                    .cap_rate_decimal
                    .ok_or("cap_rate_decimal required for Collar.")?;
                let f = self
                    .floor_rate_decimal
                    .ok_or("floor_rate_decimal required for Collar.")?;
                if !c.is_finite() || !f.is_finite() || c <= f {
                    return Err(
                        "Collar requires finite cap_rate_decimal > floor_rate_decimal.".into(),
                    );
                }
            }
        }
        if let Some(tp) = self.target_price
            && !tp.is_finite()
        {
            return Err("target_price must be finite.".into());
        }
        Ok(())
    }
}

/// Prices an interest-rate Cap, Floor, or Collar and optionally solves implied volatility.
pub fn run_capfloor(
    params: &PriceCapFloorParams,
    cache: &CurveCache,
) -> Result<PriceCapFloorOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let (discount_curve, _) = params.discount_curve.resolve(cache)?;
    let projection_curve = match &params.projection_curve {
        Some(p) => p.resolve(cache)?.0,
        None => Arc::clone(&discount_curve),
    };

    let start = to_ql_date(params.start_date)?;
    let end = to_ql_date(params.maturity_date)?;
    let cal = params.calendar.into_calendar();
    let dc = params.day_count.into_day_counter();
    let conv = default_mod_fol().into_ql();

    let schedule = Schedule::new(
        start,
        end,
        Period::from_frequency(params.frequency.into_ql()).map_err(|e| e.to_string())?,
        cal,
        conv,
        conv,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("CapFloor schedule failed: {e}"))?;

    let ibor = Arc::new(
        params
            .currency
            .default_ibor_index(parse_tenor(&params.index_tenor)?, Some(projection_curve))?,
    );
    let leg = IborLeg::new(schedule, ibor)
        .with_notional(params.notional)
        .with_payment_day_counter(dc)
        .with_payment_adjustment(conv)
        .build()
        .map_err(|e| format!("IborLeg failed: {e}"))?;

    let (cf_type, cap_rates, floor_rates) = match params.cap_floor_type {
        CapFloorKind::Cap => (
            CapFloorType::Cap,
            vec![params.cap_rate_decimal.unwrap_or(0.0)],
            Vec::new(),
        ),
        CapFloorKind::Floor => (
            CapFloorType::Floor,
            Vec::new(),
            vec![params.floor_rate_decimal.unwrap_or(0.0)],
        ),
        CapFloorKind::Collar => (
            CapFloorType::Collar,
            vec![params.cap_rate_decimal.unwrap_or(0.0)],
            vec![params.floor_rate_decimal.unwrap_or(0.0)],
        ),
    };

    let cap_floor = CapFloor::new(cf_type, leg, cap_rates, floor_rates)
        .map_err(|e| format!("CapFloor failed: {e}"))?;

    let atm_rate = cap_floor
        .atm_rate(&*discount_curve, eval_date)
        .map_err(|e| format!("atm_rate failed: {e}"))?;

    let vol_dc = default_act365().into_day_counter();
    let results = match params.model {
        CapFloorModelKind::Black => BlackCapFloorEngine::new(
            Arc::clone(&discount_curve),
            params.vol_decimal,
            vol_dc,
            params.displacement,
            eval_date,
        )
        .calculate(&cap_floor)
        .map_err(|e| format!("BlackCapFloorEngine failed: {e}"))?,
        CapFloorModelKind::Bachelier => BachelierCapFloorEngine::new(
            Arc::clone(&discount_curve),
            params.vol_decimal,
            vol_dc,
            eval_date,
        )
        .calculate(&cap_floor)
        .map_err(|e| format!("BachelierCapFloorEngine failed: {e}"))?,
    };

    let implied_vol_decimal = match params.target_price {
        Some(target) => {
            let mut settings = CapFloorImpliedVolatility::new(params.vol_decimal);
            settings.vol_type = match params.model {
                CapFloorModelKind::Black => VolatilityType::ShiftedLognormal,
                CapFloorModelKind::Bachelier => VolatilityType::Normal,
            };
            settings.displacement = params.displacement;
            let iv = cap_floor_implied_volatility(
                &cap_floor,
                target,
                &discount_curve,
                settings,
                eval_date,
            )
            .map_err(|e| format!("cap_floor_implied_volatility failed: {e}"))?;
            ensure_finite(&[("implied_vol_decimal", iv)])?;
            Some(iv)
        }
        None => None,
    };

    ensure_finite(&[
        ("npv", results.value),
        ("atm_rate", atm_rate),
        ("vega", results.vega),
    ])?;

    Ok(PriceCapFloorOutput {
        npv: results.value,
        atm_rate,
        vega: results.vega,
        optionlet_count: results.optionlets_price.len(),
        implied_vol_decimal,
    })
}
