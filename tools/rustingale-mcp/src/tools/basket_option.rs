//! `price_basket_option` tool adapter for multi-asset basket and spread options.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::{
    ChoiBasketEngine, DengLiZhouBasketEngine, Fd2dBlackScholesVanillaEngine,
    FdndimBlackScholesVanillaEngine, McAccuracy, McAmericanBasketEngine, McEuropeanBasketEngine,
    McTimeSteps, StulzEngine,
};
use rustingale::instruments::{BasketOption, BasketPayoff, OptionResults, PricingEngine};
use rustingale::math::matrix::Matrix;
use rustingale::math::randomnumbers::PseudoRandom;
use rustingale::models::processes::GeneralizedBlackScholesProcess;
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BlackConstantVol, BlackVolTermStructure, Calendar, Exercise, FlatForward, Quote, SimpleQuote,
    YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{DayCountKind, OptionKind};
use crate::tools::vanilla_option::ExerciseKind;
use crate::validation::{ensure_finite, to_ql_date};

/// Underlying asset market specification for a basket option.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BasketAssetInput {
    /// Current spot price of the asset (> 0).
    pub spot: f64,
    /// Continuously compounded dividend yield (decimal, default `0.0`).
    #[serde(default)]
    pub dividend_yield_decimal: f64,
    /// Black implied volatility (decimal, > 0).
    pub vol_decimal: f64,
    /// Optional asset weight (used when `payoff_type == "average"`; defaults to equal weight).
    #[serde(default)]
    pub weight: Option<f64>,
}

/// Basket payoff aggregation rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BasketPayoffKind {
    /// Rainbow maximum asset price (`MaxBasketPayoff`).
    Max,
    /// Rainbow minimum asset price (`MinBasketPayoff`).
    Min,
    /// Weighted average basket price (`AverageBasketPayoff`).
    Average,
    /// Two-asset spread `S1 - S2` (`SpreadBasketPayoff`).
    Spread,
}

/// Basket pricing engine choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BasketEngineKind {
    /// Stulz (1982) closed-form 2-asset rainbow min/max engine (European 2-asset only).
    Stulz,
    /// Deng-Li-Zhou (2008) 2-asset / multi-asset spread approximation (European Spread only).
    DengLiZhou,
    /// Choi (2018) Gaussian-quadrature multi-asset weighted average / spread engine (European Average/Spread).
    Choi,
    /// Finite-difference multi-asset Black-Scholes PDE solver (2-D or n-D).
    FiniteDifference,
    /// Monte Carlo simulation (European or American Longstaff-Schwartz; capped at 50,000 paths).
    MonteCarlo,
}

/// Input parameters for `price_basket_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceBasketOptionParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Option expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Continuously compounded risk-free rate (decimal).
    pub rate_decimal: f64,
    /// Option payoff side (`call` or `put`).
    pub option_type: OptionKind,
    /// Exercise style (`european` or `american`, default `european`).
    #[serde(default = "default_european")]
    pub exercise: ExerciseKind,
    /// Basket aggregation rule (`max`, `min`, `average`, or `spread`).
    pub payoff_type: BasketPayoffKind,
    /// Option strike $K$.
    pub strike: f64,
    /// Underlying assets in the basket (2..=10).
    #[schemars(length(min = 2, max = 10))]
    pub assets: Vec<BasketAssetInput>,
    /// Symmetric positive-semidefinite correlation matrix (`assets.len() x assets.len()`).
    pub correlation_matrix: Vec<Vec<f64>>,
    /// Pricing engine choice (default `monte_carlo`).
    #[serde(default = "default_mc_engine")]
    pub engine: BasketEngineKind,
    /// Monte Carlo sample paths (`100..=50_000`, default `10_000`).
    #[serde(default = "default_mc_paths")]
    #[schemars(range(min = 100, max = 50_000))]
    pub num_paths: usize,
    /// Time steps for Monte Carlo or FDM (`2..=200`, default `24`).
    #[serde(default = "default_time_steps")]
    #[schemars(range(min = 2, max = 200))]
    pub time_steps: usize,
    /// Spatial grid points per dimension for FiniteDifference (`10..=150`, default `50`).
    #[serde(default = "default_grid_points")]
    #[schemars(range(min = 10, max = 150))]
    pub grid_points: usize,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
}

const fn default_european() -> ExerciseKind {
    ExerciseKind::European
}

const fn default_mc_engine() -> BasketEngineKind {
    BasketEngineKind::MonteCarlo
}

const fn default_mc_paths() -> usize {
    10_000
}

const fn default_time_steps() -> usize {
    24
}

const fn default_grid_points() -> usize {
    50
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

/// Output payload for `price_basket_option`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceBasketOptionOutput {
    /// Present value (NPV) of the basket option.
    pub npv: f64,
    /// Pricing engine used.
    pub engine: String,
    /// Monte Carlo standard error estimate, when applicable.
    pub error_estimate: Option<f64>,
}

impl PriceBasketOptionParams {
    /// Validates basket dimensions, correlation matrix symmetry/bounds, and engine compatibility.
    pub fn validate(&self) -> Result<(), String> {
        if self.expiry_date <= self.evaluation_date {
            return Err("expiry_date must be strictly after evaluation_date.".into());
        }
        if !self.rate_decimal.is_finite() || !self.strike.is_finite() {
            return Err("rate_decimal and strike must be finite.".into());
        }
        let n = self.assets.len();
        if !(2..=10).contains(&n) {
            return Err("assets must contain 2..=10 underlying assets.".into());
        }
        for (i, a) in self.assets.iter().enumerate() {
            if !a.spot.is_finite() || a.spot <= 0.0 {
                return Err(format!("Asset {i} spot must be finite and positive."));
            }
            if !a.dividend_yield_decimal.is_finite() {
                return Err(format!("Asset {i} dividend_yield_decimal must be finite."));
            }
            if !a.vol_decimal.is_finite() || a.vol_decimal <= 0.0 || a.vol_decimal > 5.0 {
                return Err(format!("Asset {i} vol_decimal must be in (0, 5.0]."));
            }
            if let Some(w) = a.weight
                && !w.is_finite()
            {
                return Err(format!("Asset {i} weight must be finite."));
            }
        }
        if self.correlation_matrix.len() != n {
            return Err("correlation_matrix must be assets.len() x assets.len().".into());
        }
        for (i, row) in self.correlation_matrix.iter().enumerate() {
            if row.len() != n {
                return Err(format!("correlation_matrix row {i} must have length {n}."));
            }
            for (j, &c) in row.iter().enumerate() {
                if !c.is_finite() || !(-1.0..=1.0).contains(&c) {
                    return Err("Correlation entries must be finite and in [-1.0, 1.0].".into());
                }
                if i == j && (c - 1.0).abs() > 1e-9 {
                    return Err("Correlation diagonal must be 1.0.".into());
                }
                if (c - self.correlation_matrix[j][i]).abs() > 1e-9 {
                    return Err("Correlation matrix must be symmetric.".into());
                }
            }
        }
        if self.payoff_type == BasketPayoffKind::Spread && n != 2 {
            return Err("Spread basket payoff requires exactly 2 assets.".into());
        }
        if !matches!(self.num_paths, 100..=50_000) {
            return Err("num_paths must be in 100..=50_000.".into());
        }
        if !matches!(self.time_steps, 2..=200) {
            return Err("time_steps must be in 2..=200.".into());
        }
        if !matches!(self.grid_points, 10..=150) {
            return Err("grid_points must be in 10..=150.".into());
        }

        match self.engine {
            BasketEngineKind::Stulz => {
                if self.exercise != ExerciseKind::European || n != 2 {
                    return Err("Stulz engine requires 2 assets and European exercise.".into());
                }
                if !matches!(
                    self.payoff_type,
                    BasketPayoffKind::Min | BasketPayoffKind::Max
                ) {
                    return Err("Stulz engine supports `min` and `max` payoffs only.".into());
                }
            }
            BasketEngineKind::DengLiZhou => {
                if self.exercise != ExerciseKind::European
                    || self.payoff_type != BasketPayoffKind::Spread
                {
                    return Err("DengLiZhou engine supports European `spread` payoff only.".into());
                }
            }
            BasketEngineKind::Choi => {
                if self.exercise != ExerciseKind::European
                    || !matches!(
                        self.payoff_type,
                        BasketPayoffKind::Average | BasketPayoffKind::Spread
                    )
                {
                    return Err(
                        "Choi engine supports European `average` or `spread` payoffs.".into(),
                    );
                }
            }
            BasketEngineKind::FiniteDifference if n > 4 => {
                return Err("FiniteDifference basket engine is capped at <= 4 assets.".into());
            }
            BasketEngineKind::FiniteDifference | BasketEngineKind::MonteCarlo => {}
        }
        Ok(())
    }
}

/// Prices a multi-asset basket or spread option.
pub fn run(params: &PriceBasketOptionParams) -> Result<PriceBasketOptionOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let expiry = to_ql_date(params.expiry_date)?;
    let dc = params.day_count.into_day_counter();
    let cal = Calendar::new(NullCalendar::new());

    let r_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, params.rate_decimal, dc.clone())
            .map_err(|e| e.to_string())?,
    );

    let mut processes = Vec::with_capacity(params.assets.len());
    for asset in &params.assets {
        let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(asset.spot));
        let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(eval_date, asset.dividend_yield_decimal, dc.clone())
                .map_err(|e| e.to_string())?,
        );
        let vol_ts: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
            eval_date,
            cal.clone(),
            asset.vol_decimal,
            dc.clone(),
        ));
        processes.push(Arc::new(GeneralizedBlackScholesProcess::new(
            spot_quote,
            q_ts,
            Arc::clone(&r_ts),
            vol_ts,
        )));
    }

    let n = params.assets.len();
    let mut corr = Matrix::zeros(n, n);
    for (i, row) in params.correlation_matrix.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            corr[(i, j)] = c;
        }
    }

    let base_payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), params.strike);
    let basket_payoff = match params.payoff_type {
        BasketPayoffKind::Max => BasketPayoff::max(base_payoff),
        BasketPayoffKind::Min => BasketPayoff::min(base_payoff),
        BasketPayoffKind::Spread => BasketPayoff::spread(base_payoff),
        BasketPayoffKind::Average => {
            if params.assets.iter().all(|a| a.weight.is_some()) {
                let weights: Vec<f64> = params.assets.iter().filter_map(|a| a.weight).collect();
                BasketPayoff::average(base_payoff, weights)
            } else {
                BasketPayoff::try_equally_weighted(base_payoff, n)
                    .map_err(|e| format!("BasketPayoff failed: {e}"))?
            }
        }
    };

    let exercise = match params.exercise {
        ExerciseKind::European => Exercise::european(expiry),
        ExerciseKind::American => Exercise::american(eval_date, expiry, false)
            .map_err(|e| format!("Invalid American exercise: {e}"))?,
    };
    let option = BasketOption::new(basket_payoff, exercise);

    let (results, eng_label): (OptionResults, &str) = match params.engine {
        BasketEngineKind::Stulz => (
            StulzEngine::new(
                Arc::clone(&processes[0]),
                Arc::clone(&processes[1]),
                corr[(0, 1)],
            )
            .calculate(&option)
            .map_err(|e| format!("StulzEngine failed: {e}"))?,
            "stulz",
        ),
        BasketEngineKind::DengLiZhou => (
            DengLiZhouBasketEngine::new(processes, corr)
                .map_err(|e| format!("DengLiZhouBasketEngine init failed: {e}"))?
                .calculate(&option)
                .map_err(|e| format!("DengLiZhouBasketEngine failed: {e}"))?,
            "deng_li_zhou",
        ),
        BasketEngineKind::Choi => (
            ChoiBasketEngine::new(processes, corr)
                .map_err(|e| format!("ChoiBasketEngine init failed: {e}"))?
                .calculate(&option)
                .map_err(|e| format!("ChoiBasketEngine failed: {e}"))?,
            "choi",
        ),
        BasketEngineKind::FiniteDifference => {
            if n == 2 {
                let res = Fd2dBlackScholesVanillaEngine::new(
                    Arc::clone(&processes[0]),
                    Arc::clone(&processes[1]),
                    corr[(0, 1)],
                )
                .with_grid(params.grid_points, params.grid_points)
                .with_t_grid(params.time_steps)
                .calculate(&option)
                .map_err(|e| format!("Fd2dBlackScholesVanillaEngine failed: {e}"))?;
                (res, "finite_difference_2d")
            } else {
                let res = FdndimBlackScholesVanillaEngine::new(
                    processes,
                    corr,
                    params.grid_points.min(25),
                )
                .map_err(|e| format!("FdndimBlackScholesVanillaEngine init failed: {e}"))?
                .with_t_grid(params.time_steps)
                .calculate(&option)
                .map_err(|e| format!("FdndimBlackScholesVanillaEngine failed: {e}"))?;
                (res, "finite_difference_nd")
            }
        }
        BasketEngineKind::MonteCarlo => match params.exercise {
            ExerciseKind::European => {
                let eng = McEuropeanBasketEngine::<PseudoRandom>::new(
                    processes,
                    &corr,
                    McTimeSteps::Total(params.time_steps),
                    McAccuracy::Samples(params.num_paths),
                )
                .map_err(|e| format!("McEuropeanBasketEngine init failed: {e}"))?
                .with_seed(42)
                .with_antithetic_variate(true);
                (
                    eng.calculate(&option)
                        .map_err(|e| format!("McEuropeanBasketEngine failed: {e}"))?,
                    "mc_european",
                )
            }
            ExerciseKind::American => {
                let eng = McAmericanBasketEngine::<PseudoRandom>::new(
                    processes,
                    &corr,
                    McTimeSteps::Total(params.time_steps),
                    McAccuracy::Samples(params.num_paths),
                )
                .map_err(|e| format!("McAmericanBasketEngine init failed: {e}"))?
                .with_seed(42)
                .with_antithetic_variate(true);
                (
                    eng.calculate(&option)
                        .map_err(|e| format!("McAmericanBasketEngine failed: {e}"))?,
                    "mc_american",
                )
            }
        },
    };

    ensure_finite(&[("npv", results.value)])?;

    Ok(PriceBasketOptionOutput {
        npv: results.value,
        engine: eng_label.to_string(),
        error_estimate: results.error_estimate.filter(|v| v.is_finite()),
    })
}
