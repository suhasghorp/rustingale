//! `price_vanilla_option` and `calculate_implied_vol` tool adapters.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::{AnalyticEuropeanEngine, QdFpAmericanEngine};
use rustingale::instruments::{PricingEngine, VanillaOption, implied_volatility};
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BlackConstantVol, Calendar, Exercise, FlatForward, Quote, SimpleQuote, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{DayCountKind, OptionKind};
use crate::validation::{ensure_finite, to_ql_date};

/// Exercise style for vanilla options and implied volatility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExerciseKind {
    /// Exercised only at expiry
    European,
    /// Exercised on any date up to and including expiry
    American,
}

/// Input parameters for `price_vanilla_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceVanillaOptionParams {
    /// Current underlying spot price.
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub spot: f64,
    /// Option strike price.
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub strike: f64,
    /// Valuation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Option expiration date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Continuously-compounded risk-free interest rate as decimal (e.g., 0.05 for 5%).
    #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
    pub rate_decimal: f64,
    /// Continuously-compounded dividend yield as decimal (e.g., 0.02 for 2%).
    #[serde(default)]
    #[schemars(extend("minimum" = 0.0, "maximum" = 1.0))]
    pub dividend_yield_decimal: f64,
    /// Black-Scholes volatility as decimal (e.g., 0.20 for 20%).
    #[schemars(extend("minimum" = 1e-4, "maximum" = 5.0))]
    pub vol_decimal: f64,
    /// Option payoff side (`call` or `put`).
    pub option_type: OptionKind,
    /// Exercise style (`european` or `american`).
    #[serde(default = "default_exercise")]
    pub exercise: ExerciseKind,
    /// Day-count convention (defaults to Actual365Fixed).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
}

const fn default_exercise() -> ExerciseKind {
    ExerciseKind::European
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

impl PriceVanillaOptionParams {
    /// Enforces schema bounds and date ordering at runtime.
    pub fn validate(&self) -> Result<(), String> {
        validate_common_option_fields(
            self.spot,
            self.strike,
            self.evaluation_date,
            self.expiry_date,
            self.rate_decimal,
            self.dividend_yield_decimal,
        )?;
        if !self.vol_decimal.is_finite() || !(1e-4..=5.0).contains(&self.vol_decimal) {
            return Err("vol_decimal must be finite and in [0.0001, 5.0].".into());
        }
        Ok(())
    }
}

/// Output payload for `price_vanilla_option`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceVanillaOptionOutput {
    /// Net present value.
    pub npv: f64,
    /// Sensitivity to underlying spot (`dV/dS`). `null` if engine does not compute it.
    pub delta: Option<f64>,
    /// Second derivative with respect to spot (`d^2V/dS^2`). `null` if not provided.
    pub gamma: Option<f64>,
    /// Sensitivity to volatility (`dV/d(sigma)`). `null` if not provided.
    pub vega: Option<f64>,
    /// Sensitivity to time (`-dV/dt`, annualized). `null` if not provided.
    pub theta: Option<f64>,
    /// Sensitivity to risk-free rate (`dV/dr`). `null` if not provided.
    pub rho: Option<f64>,
    /// Engine name used for valuation.
    pub engine_used: String,
}

/// Input parameters for `calculate_implied_vol`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalculateImpliedVolParams {
    /// Observed market option price to invert.
    #[schemars(extend("minimum" = 1e-8, "maximum" = 1_000_000.0))]
    pub market_price: f64,
    /// Current underlying spot price.
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub spot: f64,
    /// Option strike price.
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub strike: f64,
    /// Valuation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Option expiration date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Continuously-compounded risk-free interest rate as decimal.
    #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
    pub rate_decimal: f64,
    /// Continuously-compounded dividend yield as decimal.
    #[serde(default)]
    #[schemars(extend("minimum" = 0.0, "maximum" = 1.0))]
    pub dividend_yield_decimal: f64,
    /// Option payoff side (`call` or `put`).
    pub option_type: OptionKind,
    /// Exercise style (`european` or `american`).
    #[serde(default = "default_exercise")]
    pub exercise: ExerciseKind,
    /// Day-count convention (defaults to Actual365Fixed).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
}

impl CalculateImpliedVolParams {
    /// Validates option inputs and observed market price.
    pub fn validate(&self) -> Result<(), String> {
        validate_common_option_fields(
            self.spot,
            self.strike,
            self.evaluation_date,
            self.expiry_date,
            self.rate_decimal,
            self.dividend_yield_decimal,
        )?;
        if !self.market_price.is_finite() || !(1e-8..=1_000_000.0).contains(&self.market_price) {
            return Err("market_price must be finite and in [1e-8, 1_000_000].".into());
        }
        Ok(())
    }
}

/// Output payload for `calculate_implied_vol`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalculateImpliedVolOutput {
    /// Black-Scholes implied volatility as decimal (e.g., 0.20 for 20%).
    pub implied_vol_decimal: f64,
    /// Pricing engine used inside Brent root-finding.
    pub model_used: String,
}

fn validate_common_option_fields(
    spot: f64,
    strike: f64,
    evaluation_date: NaiveDate,
    expiry_date: NaiveDate,
    rate_decimal: f64,
    dividend_yield_decimal: f64,
) -> Result<(), String> {
    if !spot.is_finite() || !(1e-6..=1_000_000.0).contains(&spot) {
        return Err("spot must be finite and in [1e-6, 1_000_000].".into());
    }
    if !strike.is_finite() || !(1e-6..=1_000_000.0).contains(&strike) {
        return Err("strike must be finite and in [1e-6, 1_000_000].".into());
    }
    if expiry_date <= evaluation_date {
        return Err("expiry_date must be strictly after evaluation_date.".into());
    }
    if !rate_decimal.is_finite() || !(-0.20..=1.0).contains(&rate_decimal) {
        return Err("rate_decimal must be finite and in [-0.20, 1.0].".into());
    }
    if !dividend_yield_decimal.is_finite() || !(0.0..=1.0).contains(&dividend_yield_decimal) {
        return Err("dividend_yield_decimal must be finite and in [0.0, 1.0].".into());
    }
    Ok(())
}

fn build_bsm_process(
    eval_date: rustingale::Date,
    spot: f64,
    rate_decimal: f64,
    dividend_yield_decimal: f64,
    vol_decimal: f64,
    day_count: DayCountKind,
) -> Result<Arc<rustingale::models::processes::GeneralizedBlackScholesProcess>, String> {
    let dc = day_count.into_day_counter();
    let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, rate_decimal, dc.clone()).map_err(|e| e.to_string())?);
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, dividend_yield_decimal, dc.clone())
            .map_err(|e| e.to_string())?,
    );
    let vol_ts = Arc::new(BlackConstantVol::new(
        eval_date,
        Calendar::new(NullCalendar::new()),
        vol_decimal,
        dc,
    ));
    let process = BlackScholesMertonProcess::new(spot_quote, q_ts, r_ts, vol_ts).into_inner();
    Ok(Arc::new(process))
}

fn check_opt_finite(name: &str, value: Option<f64>) -> Result<Option<f64>, String> {
    if let Some(v) = value {
        ensure_finite(&[(name, v)])?;
    }
    Ok(value)
}

/// Prices a European or American vanilla option.
pub fn run_price(params: &PriceVanillaOptionParams) -> Result<PriceVanillaOptionOutput, String> {
    params.validate()?;
    let eval_date = to_ql_date(params.evaluation_date)?;
    let expiry = to_ql_date(params.expiry_date)?;
    let process = build_bsm_process(
        eval_date,
        params.spot,
        params.rate_decimal,
        params.dividend_yield_decimal,
        params.vol_decimal,
        params.day_count,
    )?;

    let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), params.strike);
    let (results, engine_used) = match params.exercise {
        ExerciseKind::European => {
            let option = VanillaOption::new(payoff, Exercise::european(expiry));
            let res = AnalyticEuropeanEngine::new(process)
                .calculate(&option)
                .map_err(|e| format!("AnalyticEuropeanEngine failed: {e}"))?;
            (res, "AnalyticEuropeanEngine".to_string())
        }
        ExerciseKind::American => {
            let exercise = Exercise::american(eval_date, expiry, false)
                .map_err(|e| format!("Invalid American exercise: {e}"))?;
            let option = VanillaOption::new(payoff, exercise);
            let engine = QdFpAmericanEngine::new(process)
                .map_err(|e| format!("QdFpAmericanEngine init failed: {e}"))?;
            let res = engine
                .calculate(&option)
                .map_err(|e| format!("QdFpAmericanEngine failed: {e}"))?;
            (res, "QdFpAmericanEngine".to_string())
        }
    };

    ensure_finite(&[("npv", results.value)])?;

    Ok(PriceVanillaOptionOutput {
        npv: results.value,
        delta: check_opt_finite("delta", results.delta)?,
        gamma: check_opt_finite("gamma", results.gamma)?,
        vega: check_opt_finite("vega", results.vega)?,
        theta: check_opt_finite("theta", results.theta)?,
        rho: check_opt_finite("rho", results.rho)?,
        engine_used,
    })
}

/// Solves Black-Scholes implied volatility for a European or American option.
pub fn run_implied_vol(
    params: &CalculateImpliedVolParams,
) -> Result<CalculateImpliedVolOutput, String> {
    params.validate()?;
    let eval_date = to_ql_date(params.evaluation_date)?;
    let expiry = to_ql_date(params.expiry_date)?;
    let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), params.strike);

    let option = match params.exercise {
        ExerciseKind::European => VanillaOption::new(payoff, Exercise::european(expiry)),
        ExerciseKind::American => {
            let exercise = Exercise::american(eval_date, expiry, false)
                .map_err(|e| format!("Invalid American exercise: {e}"))?;
            VanillaOption::new(payoff, exercise)
        }
    };

    let model_used = match params.exercise {
        ExerciseKind::European => "BlackScholes (AnalyticEuropeanEngine)",
        ExerciseKind::American => "BlackScholes (QdFpAmericanEngine)",
    };

    let iv = implied_volatility(params.market_price, 1e-6, 100, 1e-4, 4.0, |vol| {
        let dc = params.day_count.into_day_counter();
        let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(params.spot));
        let r_ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
            eval_date,
            params.rate_decimal,
            dc.clone(),
        )?);
        let q_ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
            eval_date,
            params.dividend_yield_decimal,
            dc.clone(),
        )?);
        let vol_ts = Arc::new(BlackConstantVol::new(
            eval_date,
            Calendar::new(NullCalendar::new()),
            vol,
            dc,
        ));
        let process =
            Arc::new(BlackScholesMertonProcess::new(spot_quote, q_ts, r_ts, vol_ts).into_inner());
        let res = match params.exercise {
            ExerciseKind::European => AnalyticEuropeanEngine::new(process).calculate(&option)?,
            ExerciseKind::American => QdFpAmericanEngine::new(process)?.calculate(&option)?,
        };
        Ok(res.value)
    })
    .map_err(|e| format!("Implied volatility solver failed (check arbitrage bounds): {e}"))?;

    ensure_finite(&[("implied_vol_decimal", iv)])?;

    Ok(CalculateImpliedVolOutput {
        implied_vol_decimal: iv,
        model_used: model_used.to_string(),
    })
}
