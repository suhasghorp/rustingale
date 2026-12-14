//! `price_exotic_option` tool adapter for Barrier, Asian, and Lookback options.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::{
    AnalyticBarrierEngine, AnalyticContinuousFixedLookbackEngine,
    AnalyticContinuousFloatingLookbackEngine, AnalyticDiscreteGeometricAveragePriceAsianEngine,
    FdBlackScholesAsianEngine, FdBlackScholesBarrierEngine, McAccuracy, McBarrierEngine,
    McDiscreteArithmeticAPEngine, McLookbackEngine, McTimeSteps, TurnbullWakemanAsianEngine,
};
use rustingale::instruments::{
    AverageType, BarrierOption, BarrierType, ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale::math::randomnumbers::PseudoRandom;
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BlackConstantVol, Calendar, Exercise, FlatForward, Quote, SimpleQuote, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{DayCountKind, OptionKind};
use crate::validation::{ensure_finite, to_ql_date};

/// Pricing engine selection for exotic options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExoticEngineKind {
    /// Closed-form / analytic approximation engine
    Analytic,
    /// Finite-difference Black-Scholes PDE engine
    FiniteDifference,
    /// Monte Carlo simulation engine (capped at 50,000 paths)
    MonteCarlo,
}

/// Barrier type for single-barrier options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BarrierKind {
    /// Down-and-in
    DownIn,
    /// Up-and-in
    UpIn,
    /// Down-and-out
    DownOut,
    /// Up-and-out
    UpOut,
}

impl BarrierKind {
    const fn into_ql(self) -> BarrierType {
        match self {
            Self::DownIn => BarrierType::DownIn,
            Self::UpIn => BarrierType::UpIn,
            Self::DownOut => BarrierType::DownOut,
            Self::UpOut => BarrierType::UpOut,
        }
    }
}

/// Averaging convention for Asian options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AsianAverageKind {
    /// Arithmetic average of fixings
    Arithmetic,
    /// Geometric average of fixings
    Geometric,
}

/// Lookback payoff style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LookbackStyle {
    /// Floating strike (pays spot vs realized extremum)
    FloatingStrike,
    /// Fixed strike (pays realized extremum vs fixed strike)
    FixedStrike,
}

/// Discriminated union of exotic option contract specifications.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "exotic_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExoticSpec {
    /// Single-barrier European option.
    Barrier {
        /// Option strike price.
        #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Barrier direction and knock-in/knock-out style.
        barrier_type: BarrierKind,
        /// Barrier price level.
        #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
        barrier_level: f64,
        /// Rebate paid on knock-out (or at expiry if knock-in never triggers).
        #[serde(default)]
        #[schemars(extend("minimum" = 0.0, "maximum" = 1_000_000.0))]
        rebate: f64,
    },
    /// Discrete-averaging Asian option.
    Asian {
        /// Option strike price.
        #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
        strike: f64,
        /// Arithmetic or geometric averaging.
        average_type: AsianAverageKind,
        /// Observation / fixing dates in chronological order (1 to 365 dates).
        #[schemars(length(min = 1, max = 365))]
        fixing_dates: Vec<NaiveDate>,
    },
    /// Continuous lookback option.
    Lookback {
        /// Floating-strike or fixed-strike lookback.
        style: LookbackStyle,
        /// Fixed strike (required for `fixed_strike`, ignored for `floating_strike`).
        #[serde(default)]
        #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
        strike: Option<f64>,
        /// Prior observed extremum (defaults to `spot` when omitted).
        #[serde(default)]
        #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
        observed_minmax: Option<f64>,
    },
}

/// Input parameters for `price_exotic_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceExoticOptionParams {
    /// Current underlying spot price.
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub spot: f64,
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
    /// Black-Scholes volatility as decimal.
    #[schemars(extend("minimum" = 1e-4, "maximum" = 5.0))]
    pub vol_decimal: f64,
    /// Call or Put payoff.
    pub option_type: OptionKind,
    /// Pricing engine (`analytic`, `finite_difference`, or `monte_carlo`).
    #[serde(default = "default_engine")]
    pub engine: ExoticEngineKind,
    /// Number of Monte Carlo paths (100 to 50,000; used when `engine == monte_carlo`).
    #[serde(default = "default_num_paths")]
    #[schemars(extend("minimum" = 100, "maximum" = 50_000))]
    pub num_paths: usize,
    /// Time/spatial grid steps (10 to 500; used for FDM and MC time stepping).
    #[serde(default = "default_grid_steps")]
    #[schemars(extend("minimum" = 10, "maximum" = 500))]
    pub grid_steps: usize,
    /// Deterministic RNG seed for Monte Carlo.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Day-count convention (defaults to Actual365Fixed).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Exotic contract specification (`barrier`, `asian`, or `lookback`).
    pub spec: ExoticSpec,
}

const fn default_engine() -> ExoticEngineKind {
    ExoticEngineKind::Analytic
}

const fn default_num_paths() -> usize {
    10_000
}

const fn default_grid_steps() -> usize {
    100
}

const fn default_seed() -> u64 {
    42
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

impl PriceExoticOptionParams {
    /// Validates compute caps, market parameters, and exotic contract invariants.
    pub fn validate(&self) -> Result<(), String> {
        if !self.spot.is_finite() || !(1e-6..=1_000_000.0).contains(&self.spot) {
            return Err("spot must be finite and in [1e-6, 1_000_000].".into());
        }
        if self.expiry_date <= self.evaluation_date {
            return Err("expiry_date must be strictly after evaluation_date.".into());
        }
        if !self.rate_decimal.is_finite() || !(-0.20..=1.0).contains(&self.rate_decimal) {
            return Err("rate_decimal must be finite and in [-0.20, 1.0].".into());
        }
        if !self.dividend_yield_decimal.is_finite()
            || !(0.0..=1.0).contains(&self.dividend_yield_decimal)
        {
            return Err("dividend_yield_decimal must be finite and in [0.0, 1.0].".into());
        }
        if !self.vol_decimal.is_finite() || !(1e-4..=5.0).contains(&self.vol_decimal) {
            return Err("vol_decimal must be finite and in [0.0001, 5.0].".into());
        }
        if !(100..=50_000).contains(&self.num_paths) {
            return Err("num_paths must be in [100, 50_000].".into());
        }
        if !(10..=500).contains(&self.grid_steps) {
            return Err("grid_steps must be in [10, 500].".into());
        }

        match &self.spec {
            ExoticSpec::Barrier {
                strike,
                barrier_level,
                rebate,
                ..
            } => {
                if !strike.is_finite() || !(1e-6..=1_000_000.0).contains(strike) {
                    return Err("Barrier strike must be finite and in [1e-6, 1_000_000].".into());
                }
                if !barrier_level.is_finite() || !(1e-6..=1_000_000.0).contains(barrier_level) {
                    return Err("barrier_level must be finite and in [1e-6, 1_000_000].".into());
                }
                if !rebate.is_finite() || !(0.0..=1_000_000.0).contains(rebate) {
                    return Err("rebate must be finite and in [0.0, 1_000_000].".into());
                }
            }
            ExoticSpec::Asian {
                strike,
                fixing_dates,
                ..
            } => {
                if !strike.is_finite() || !(1e-6..=1_000_000.0).contains(strike) {
                    return Err("Asian strike must be finite and in [1e-6, 1_000_000].".into());
                }
                if fixing_dates.is_empty() || fixing_dates.len() > 365 {
                    return Err("fixing_dates must contain 1..=365 dates.".into());
                }
                for pair in fixing_dates.windows(2) {
                    if pair[1] <= pair[0] {
                        return Err("fixing_dates must be strictly increasing.".into());
                    }
                }
                if fixing_dates.last() > Some(&self.expiry_date) {
                    return Err("Asian fixing_dates cannot extend past expiry_date.".into());
                }
            }
            ExoticSpec::Lookback {
                style,
                strike,
                observed_minmax,
            } => {
                if matches!(style, LookbackStyle::FixedStrike) && strike.is_none() {
                    return Err("FixedStrike lookback requires `strike`.".into());
                }
                if let Some(k) = strike
                    && (!k.is_finite() || !(1e-6..=1_000_000.0).contains(k))
                {
                    return Err("Lookback strike must be finite and in [1e-6, 1_000_000].".into());
                }
                if let Some(m) = observed_minmax
                    && (!m.is_finite() || !(1e-6..=1_000_000.0).contains(m))
                {
                    return Err("observed_minmax must be finite and in [1e-6, 1_000_000].".into());
                }
            }
        }
        Ok(())
    }
}

/// Output payload for `price_exotic_option`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceExoticOptionOutput {
    /// Net present value.
    pub npv: f64,
    /// Monte Carlo standard error (`null` for analytic/FDM engines).
    pub standard_error: Option<f64>,
    /// Spot delta when provided by the selected engine.
    pub delta: Option<f64>,
    /// Spot gamma when provided by the selected engine.
    pub gamma: Option<f64>,
    /// Time theta when provided by the selected engine.
    pub theta: Option<f64>,
    /// Rustingale engine name used.
    pub engine_used: String,
}

fn check_opt_finite(name: &str, value: Option<f64>) -> Result<Option<f64>, String> {
    if let Some(v) = value {
        ensure_finite(&[(name, v)])?;
    }
    Ok(value)
}

/// Prices a Barrier, Asian, or Lookback exotic option.
pub fn run(params: &PriceExoticOptionParams) -> Result<PriceExoticOptionOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let expiry = to_ql_date(params.expiry_date)?;
    let dc = params.day_count.into_day_counter();
    let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(params.spot));
    let r_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, params.rate_decimal, dc.clone())
            .map_err(|e| e.to_string())?,
    );
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, params.dividend_yield_decimal, dc.clone())
            .map_err(|e| e.to_string())?,
    );
    let vol_ts = Arc::new(BlackConstantVol::new(
        eval_date,
        Calendar::new(NullCalendar::new()),
        params.vol_decimal,
        dc,
    ));
    let process =
        Arc::new(BlackScholesMertonProcess::new(spot_quote, q_ts, r_ts, vol_ts).into_inner());
    let exercise = Exercise::european(expiry);

    let (results, engine_used): (OptionResults, String) = match &params.spec {
        ExoticSpec::Barrier {
            strike,
            barrier_type,
            barrier_level,
            rebate,
        } => {
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let option = BarrierOption::new(
                barrier_type.into_ql(),
                *barrier_level,
                *rebate,
                payoff,
                exercise,
            );

            match params.engine {
                ExoticEngineKind::Analytic => (
                    AnalyticBarrierEngine::new(process)
                        .calculate(&option)
                        .map_err(|e| format!("AnalyticBarrierEngine failed: {e}"))?,
                    "AnalyticBarrierEngine".into(),
                ),
                ExoticEngineKind::FiniteDifference => (
                    FdBlackScholesBarrierEngine::new(process)
                        .with_t_grid(params.grid_steps)
                        .with_x_grid(params.grid_steps)
                        .calculate(&option)
                        .map_err(|e| format!("FdBlackScholesBarrierEngine failed: {e}"))?,
                    "FdBlackScholesBarrierEngine".into(),
                ),
                ExoticEngineKind::MonteCarlo => {
                    let eng = McBarrierEngine::<PseudoRandom>::new(
                        process,
                        McTimeSteps::PerYear(params.grid_steps),
                        McAccuracy::Samples(params.num_paths),
                    )
                    .map_err(|e| format!("McBarrierEngine init failed: {e}"))?
                    .with_seed(params.seed)
                    .with_antithetic_variate(true);
                    (
                        eng.calculate(&option)
                            .map_err(|e| format!("McBarrierEngine failed: {e}"))?,
                        "McBarrierEngine".into(),
                    )
                }
            }
        }
        ExoticSpec::Asian {
            strike,
            average_type,
            fixing_dates,
        } => {
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let ql_fixings = fixing_dates
                .iter()
                .map(|d| to_ql_date(*d))
                .collect::<Result<Vec<_>, _>>()?;
            let avg = match average_type {
                AsianAverageKind::Arithmetic => AverageType::Arithmetic,
                AsianAverageKind::Geometric => AverageType::Geometric,
            };
            let option = DiscreteAveragingAsianOption::new(avg, ql_fixings, payoff, exercise);

            match (average_type, params.engine) {
                (AsianAverageKind::Geometric, ExoticEngineKind::Analytic) => (
                    AnalyticDiscreteGeometricAveragePriceAsianEngine::new(process)
                        .calculate(&option)
                        .map_err(|e| {
                            format!("AnalyticDiscreteGeometricAveragePriceAsianEngine failed: {e}")
                        })?,
                    "AnalyticDiscreteGeometricAveragePriceAsianEngine".into(),
                ),
                (AsianAverageKind::Arithmetic, ExoticEngineKind::Analytic) => (
                    TurnbullWakemanAsianEngine::new(process)
                        .calculate(&option)
                        .map_err(|e| format!("TurnbullWakemanAsianEngine failed: {e}"))?,
                    "TurnbullWakemanAsianEngine".into(),
                ),
                (_, ExoticEngineKind::FiniteDifference) => (
                    FdBlackScholesAsianEngine::new(process)
                        .with_t_grid(params.grid_steps)
                        .with_x_grid(params.grid_steps)
                        .with_a_grid(params.grid_steps.min(100))
                        .calculate(&option)
                        .map_err(|e| format!("FdBlackScholesAsianEngine failed: {e}"))?,
                    "FdBlackScholesAsianEngine".into(),
                ),
                (AsianAverageKind::Arithmetic, ExoticEngineKind::MonteCarlo) => {
                    let eng = McDiscreteArithmeticAPEngine::<PseudoRandom>::new(
                        process,
                        McAccuracy::Samples(params.num_paths),
                    )
                    .map_err(|e| format!("McDiscreteArithmeticAPEngine init failed: {e}"))?
                    .with_seed(params.seed)
                    .with_control_variate(true);
                    (
                        eng.calculate(&option)
                            .map_err(|e| format!("McDiscreteArithmeticAPEngine failed: {e}"))?,
                        "McDiscreteArithmeticAPEngine".into(),
                    )
                }
                (AsianAverageKind::Geometric, ExoticEngineKind::MonteCarlo) => {
                    let eng = rustingale::engines::McDiscreteGeometricAPEngine::<PseudoRandom>::new(
                        process,
                        McAccuracy::Samples(params.num_paths),
                    )
                    .map_err(|e| format!("McDiscreteGeometricAPEngine init failed: {e}"))?
                    .with_seed(params.seed);
                    (
                        eng.calculate(&option)
                            .map_err(|e| format!("McDiscreteGeometricAPEngine failed: {e}"))?,
                        "McDiscreteGeometricAPEngine".into(),
                    )
                }
            }
        }
        ExoticSpec::Lookback {
            style,
            strike,
            observed_minmax,
        } => {
            let minmax = observed_minmax.unwrap_or(params.spot);
            if matches!(params.engine, ExoticEngineKind::FiniteDifference) {
                return Err(
                    "FiniteDifference engine is not supported for continuous Lookback options; use `analytic` or `monte_carlo`."
                        .into(),
                );
            }
            match style {
                LookbackStyle::FloatingStrike => {
                    let option = ContinuousFloatingLookbackOption::new(
                        minmax,
                        params.option_type.into_ql(),
                        exercise,
                    )
                    .map_err(|e| format!("Invalid floating lookback option: {e}"))?;
                    match params.engine {
                        ExoticEngineKind::Analytic => (
                            AnalyticContinuousFloatingLookbackEngine::new(process)
                                .calculate(&option)
                                .map_err(|e| {
                                    format!("AnalyticContinuousFloatingLookbackEngine failed: {e}")
                                })?,
                            "AnalyticContinuousFloatingLookbackEngine".into(),
                        ),
                        ExoticEngineKind::MonteCarlo => {
                            let eng = McLookbackEngine::<PseudoRandom>::new(
                                process,
                                McTimeSteps::PerYear(params.grid_steps),
                                McAccuracy::Samples(params.num_paths),
                            )
                            .map_err(|e| format!("McLookbackEngine init failed: {e}"))?
                            .with_seed(params.seed);
                            (
                                eng.calculate(&option)
                                    .map_err(|e| format!("McLookbackEngine failed: {e}"))?,
                                "McLookbackEngine".into(),
                            )
                        }
                        ExoticEngineKind::FiniteDifference => unreachable!(),
                    }
                }
                LookbackStyle::FixedStrike => {
                    let k = strike.ok_or_else(|| {
                        "FixedStrike lookback requires `strike`.".to_string()
                    })?;
                    let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), k);
                    let option = ContinuousFixedLookbackOption::new(minmax, payoff, exercise)
                        .map_err(|e| format!("Invalid fixed lookback option: {e}"))?;
                    match params.engine {
                        ExoticEngineKind::Analytic => (
                            AnalyticContinuousFixedLookbackEngine::new(process)
                                .calculate(&option)
                                .map_err(|e| {
                                    format!("AnalyticContinuousFixedLookbackEngine failed: {e}")
                                })?,
                            "AnalyticContinuousFixedLookbackEngine".into(),
                        ),
                        ExoticEngineKind::MonteCarlo => {
                            let eng = McLookbackEngine::<PseudoRandom>::new(
                                process,
                                McTimeSteps::PerYear(params.grid_steps),
                                McAccuracy::Samples(params.num_paths),
                            )
                            .map_err(|e| format!("McLookbackEngine init failed: {e}"))?
                            .with_seed(params.seed);
                            (
                                eng.calculate(&option)
                                    .map_err(|e| format!("McLookbackEngine failed: {e}"))?,
                                "McLookbackEngine".into(),
                            )
                        }
                        ExoticEngineKind::FiniteDifference => unreachable!(),
                    }
                }
            }
        }
    };

    ensure_finite(&[("npv", results.value)])?;

    Ok(PriceExoticOptionOutput {
        npv: results.value,
        standard_error: check_opt_finite("standard_error", results.error_estimate)?,
        delta: check_opt_finite("delta", results.delta)?,
        gamma: check_opt_finite("gamma", results.gamma)?,
        theta: check_opt_finite("theta", results.theta)?,
        engine_used,
    })
}
