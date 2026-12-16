//! `price_stochastic_vol_option` tool adapter for Heston, Bates, Rough Heston, CEV, SABR FD, and Merton Jump-Diffusion.

use std::sync::{Arc, RwLock};

use chrono::NaiveDate;
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::{
    AnalyticCevEngine, AnalyticHestonEngine, AnalyticRoughHestonEngine, BatesEngine,
    FdBatesVanillaEngine, FdCevVanillaEngine, FdHestonVanillaEngine, FdSabrVanillaEngine,
    JumpDiffusionEngine, McAccuracy, McEuropeanHestonEngine, McTimeSteps,
};
use rustingale::instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale::math::randomnumbers::PseudoRandom;
use rustingale::models::equity::{AnalyticBatesPricer, BatesModel, HestonModel, RoughHestonModel};
use rustingale::models::processes::{BatesProcess, HestonProcess, Merton76Process};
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

/// Numerical engine choice for Heston / Bates models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SvEngineKind {
    /// Semi-analytic Fourier characteristic-function integration (European only).
    Analytic,
    /// Two-dimensional finite-difference PDE solver (supports European & American).
    FiniteDifference,
    /// Monte Carlo quadratic-exponential simulation (European Heston only).
    MonteCarlo,
}

/// Numerical engine choice for CEV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CevEngineKind {
    /// Closed-form non-central chi-square analytic formula (European only).
    Analytic,
    /// 1-D finite-difference PDE solver (supports European & American).
    FiniteDifference,
}

/// Stochastic-volatility / jump model specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum StochasticVolModelSpec {
    /// Heston stochastic-volatility model (`dv = kappa*(theta - v)dt + sigma*sqrt(v)dW_v`).
    Heston {
        /// Initial instantaneous variance $v_0 > 0$ (e.g., `0.04` for 20% initial vol).
        v0: f64,
        /// Mean-reversion speed $\kappa > 0$.
        kappa: f64,
        /// Long-run variance $\theta > 0$.
        theta: f64,
        /// Volatility of variance $\sigma > 0$.
        sigma: f64,
        /// Spot-variance correlation $\rho \in [-1, 1]$.
        rho: f64,
        /// Pricing engine (default `analytic`).
        #[serde(default = "default_sv_analytic")]
        engine: SvEngineKind,
        /// Number of FDM time steps (`10..=500`, default `100`).
        #[serde(default = "default_fd_steps")]
        t_grid: usize,
        /// Number of FDM spatial spot grid points (`10..=500`, default `100`).
        #[serde(default = "default_fd_steps")]
        x_grid: usize,
        /// Number of FDM variance grid points (`10..=200`, default `50`).
        #[serde(default = "default_v_grid")]
        v_grid: usize,
        /// Monte Carlo path count (`100..=50_000`, default `10_000`).
        #[serde(default = "default_mc_paths")]
        num_paths: usize,
    },
    /// Bates stochastic-volatility + lognormal jump model.
    Bates {
        /// Initial instantaneous variance $v_0 > 0$.
        v0: f64,
        /// Mean-reversion speed $\kappa > 0$.
        kappa: f64,
        /// Long-run variance $\theta > 0$.
        theta: f64,
        /// Volatility of variance $\sigma > 0$.
        sigma: f64,
        /// Spot-variance correlation $\rho \in [-1, 1]$.
        rho: f64,
        /// Jump intensity $\lambda \ge 0$ (expected jumps per year).
        lambda: f64,
        /// Mean log jump size $\nu$.
        nu: f64,
        /// Std dev of log jump size $\delta \ge 0$.
        delta: f64,
        /// Pricing engine (`analytic` or `finite_difference`, default `analytic`).
        #[serde(default = "default_sv_analytic")]
        engine: SvEngineKind,
        /// Number of FDM time steps (`10..=500`, default `100`).
        #[serde(default = "default_fd_steps")]
        t_grid: usize,
        /// Number of FDM spatial grid points (`10..=500`, default `100`).
        #[serde(default = "default_fd_steps")]
        x_grid: usize,
        /// Number of FDM variance grid points (`10..=200`, default `50`).
        #[serde(default = "default_v_grid")]
        v_grid: usize,
    },
    /// Merton (1976) Black-Scholes + Poisson lognormal jump diffusion (European only).
    JumpDiffusion {
        /// Diffusion Black volatility (decimal).
        vol_decimal: f64,
        /// Jump arrival intensity $\lambda \ge 0$.
        jump_intensity: f64,
        /// Mean of log jump factor $\mu_J$.
        jump_mean: f64,
        /// Volatility of log jump factor $\sigma_J \ge 0$.
        jump_vol: f64,
    },
    /// Constant Elasticity of Variance (CEV) local-volatility model (`dF = alpha * F^beta dW`).
    Cev {
        /// CEV volatility scale $\alpha > 0$.
        alpha: f64,
        /// CEV elasticity exponent $\beta \in (0, 2)$.
        beta: f64,
        /// Pricing engine (default `analytic`).
        #[serde(default = "default_cev_analytic")]
        engine: CevEngineKind,
        /// Number of FDM time steps (`10..=500`, default `50`).
        #[serde(default = "default_v_grid")]
        t_grid: usize,
        /// Number of FDM spatial grid points (`20..=500`, default `200`).
        #[serde(default = "default_cev_x_grid")]
        x_grid: usize,
    },
    /// Rough Heston fractional volatility model ($H \in [0, 0.5]$, European only).
    RoughHeston {
        /// Initial instantaneous variance $v_0 > 0$.
        v0: f64,
        /// Mean-reversion speed $\kappa > 0$.
        kappa: f64,
        /// Long-run variance $\theta > 0$.
        theta: f64,
        /// Volatility of variance $\sigma > 0$.
        sigma: f64,
        /// Spot-variance correlation $\rho \in [-1, 1]$.
        rho: f64,
        /// Hurst exponent $H \in [0.0, 0.5]$ (e.g., `0.1` for rough vol).
        hurst: f64,
    },
    /// SABR 2-D Finite-Difference PDE pricing (`beta < 1.0`).
    SabrFd {
        /// Initial SABR volatility scale $\alpha > 0$.
        alpha: f64,
        /// CEV exponent $\beta \in [0, 1)$.
        beta: f64,
        /// Vol-of-vol $\nu > 0$.
        nu: f64,
        /// Spot-vol correlation $\rho \in (-1, 1)$.
        rho: f64,
        /// Number of FDM time steps (`10..=200`, default `50`).
        #[serde(default = "default_v_grid")]
        t_grid: usize,
        /// Number of FDM forward grid points (`20..=400`, default `200`).
        #[serde(default = "default_cev_x_grid")]
        f_grid: usize,
        /// Number of FDM vol grid points (`10..=200`, default `50`).
        #[serde(default = "default_v_grid")]
        x_grid: usize,
    },
}

const fn default_sv_analytic() -> SvEngineKind {
    SvEngineKind::Analytic
}

const fn default_cev_analytic() -> CevEngineKind {
    CevEngineKind::Analytic
}

const fn default_fd_steps() -> usize {
    100
}

const fn default_v_grid() -> usize {
    50
}

const fn default_cev_x_grid() -> usize {
    200
}

const fn default_mc_paths() -> usize {
    10_000
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

const fn default_european() -> ExerciseKind {
    ExerciseKind::European
}

/// Input parameters for `price_stochastic_vol_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceStochasticVolOptionParams {
    /// Current spot price $S_0 > 0$.
    pub spot: f64,
    /// Option strike $K > 0$.
    pub strike: f64,
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Option expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Continuously compounded risk-free rate (decimal).
    pub rate_decimal: f64,
    /// Continuously compounded dividend yield (decimal, default `0.0`).
    #[serde(default)]
    pub dividend_yield_decimal: f64,
    /// Option payoff side (`call` or `put`).
    pub option_type: OptionKind,
    /// Exercise style (`european` or `american`, default `european`).
    #[serde(default = "default_european")]
    pub exercise: ExerciseKind,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Stochastic-volatility or jump-diffusion model configuration.
    pub spec: StochasticVolModelSpec,
}

/// Output payload for `price_stochastic_vol_option`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceStochasticVolOptionOutput {
    /// Present value (NPV) of the option.
    pub npv: f64,
    /// Model name evaluated.
    pub model: String,
    /// Pricing engine used.
    pub engine: String,
    /// Delta, when populated by the engine.
    pub delta: Option<f64>,
    /// Gamma, when populated by the engine.
    pub gamma: Option<f64>,
    /// Theta, when populated by the engine.
    pub theta: Option<f64>,
    /// Monte Carlo error estimate, when applicable.
    pub error_estimate: Option<f64>,
}

impl PriceStochasticVolOptionParams {
    /// Validates parameters and solver grid/path caps.
    pub fn validate(&self) -> Result<(), String> {
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err("spot must be finite and positive.".into());
        }
        if !self.strike.is_finite() || self.strike <= 0.0 {
            return Err("strike must be finite and positive.".into());
        }
        if self.expiry_date <= self.evaluation_date {
            return Err("expiry_date must be strictly after evaluation_date.".into());
        }
        if !self.rate_decimal.is_finite() || !self.dividend_yield_decimal.is_finite() {
            return Err("rate_decimal and dividend_yield_decimal must be finite.".into());
        }
        match &self.spec {
            StochasticVolModelSpec::Heston {
                t_grid,
                x_grid,
                v_grid,
                num_paths,
                engine,
                ..
            } => {
                if !matches!(t_grid, 10..=500)
                    || !matches!(x_grid, 10..=500)
                    || !matches!(v_grid, 10..=200)
                {
                    return Err("Heston FDM grid must satisfy t_grid/x_grid in 10..=500, v_grid in 10..=200.".into());
                }
                if !matches!(num_paths, 100..=50_000) {
                    return Err("Heston Monte Carlo num_paths must be in 100..=50_000.".into());
                }
                if self.exercise == ExerciseKind::American
                    && *engine != SvEngineKind::FiniteDifference
                {
                    return Err(
                        "American Heston options require `finite_difference` engine.".into(),
                    );
                }
            }
            StochasticVolModelSpec::Bates {
                t_grid,
                x_grid,
                v_grid,
                engine,
                ..
            } => {
                if *engine == SvEngineKind::MonteCarlo {
                    return Err("Bates supports `analytic` or `finite_difference` engine.".into());
                }
                if !matches!(t_grid, 10..=500)
                    || !matches!(x_grid, 10..=500)
                    || !matches!(v_grid, 10..=200)
                {
                    return Err("Bates FDM grid must satisfy t_grid/x_grid in 10..=500, v_grid in 10..=200.".into());
                }
                if self.exercise == ExerciseKind::American
                    && *engine != SvEngineKind::FiniteDifference
                {
                    return Err("American Bates options require `finite_difference` engine.".into());
                }
            }
            StochasticVolModelSpec::JumpDiffusion { .. } => {
                if self.exercise == ExerciseKind::American {
                    return Err("JumpDiffusion supports European exercise only.".into());
                }
            }
            StochasticVolModelSpec::Cev {
                t_grid,
                x_grid,
                engine,
                ..
            } => {
                if !matches!(t_grid, 10..=500) || !matches!(x_grid, 20..=500) {
                    return Err(
                        "CEV FDM grid must satisfy t_grid in 10..=500, x_grid in 20..=500.".into(),
                    );
                }
                if self.exercise == ExerciseKind::American
                    && *engine != CevEngineKind::FiniteDifference
                {
                    return Err("American CEV options require `finite_difference` engine.".into());
                }
            }
            StochasticVolModelSpec::RoughHeston { hurst, .. } => {
                if self.exercise == ExerciseKind::American {
                    return Err("RoughHeston supports European exercise only.".into());
                }
                if !hurst.is_finite() || !(0.0..=0.5).contains(hurst) {
                    return Err("RoughHeston hurst must be in [0.0, 0.5].".into());
                }
            }
            StochasticVolModelSpec::SabrFd {
                beta,
                t_grid,
                f_grid,
                x_grid,
                ..
            } => {
                if !beta.is_finite() || *beta < 0.0 || *beta >= 1.0 {
                    return Err("SabrFd beta must be in [0.0, 1.0).".into());
                }
                if !matches!(t_grid, 10..=200)
                    || !matches!(f_grid, 20..=400)
                    || !matches!(x_grid, 10..=200)
                {
                    return Err(
                        "SabrFd grid must satisfy t_grid/x_grid in 10..=200, f_grid in 20..=400."
                            .into(),
                    );
                }
            }
        }
        Ok(())
    }
}

/// Prices a vanilla option under Heston, Bates, Rough Heston, CEV, SABR FD, or Merton Jump-Diffusion.
pub fn run(
    params: &PriceStochasticVolOptionParams,
) -> Result<PriceStochasticVolOptionOutput, String> {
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

    let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), params.strike);
    let exercise = match params.exercise {
        ExerciseKind::European => Exercise::european(expiry),
        ExerciseKind::American => Exercise::american(eval_date, expiry, false)
            .map_err(|e| format!("Invalid American exercise: {e}"))?,
    };
    let option = VanillaOption::new(payoff, exercise);

    let (results, model_name, engine_name): (OptionResults, String, String) = match &params.spec {
        StochasticVolModelSpec::Heston {
            v0,
            kappa,
            theta,
            sigma,
            rho,
            engine,
            t_grid,
            x_grid,
            v_grid,
            num_paths,
        } => {
            let proc = Arc::new(HestonProcess::new(
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                Arc::clone(&spot_quote),
                *v0,
                *kappa,
                *theta,
                *sigma,
                *rho,
            ));
            let model = Arc::new(RwLock::new(
                HestonModel::new(Arc::clone(&proc)).map_err(|e| format!("HestonModel: {e}"))?,
            ));
            let (res, eng_name) = match engine {
                SvEngineKind::Analytic => (
                    AnalyticHestonEngine::new(model)
                        .calculate(&option)
                        .map_err(|e| format!("AnalyticHestonEngine failed: {e}"))?,
                    "analytic",
                ),
                SvEngineKind::FiniteDifference => (
                    FdHestonVanillaEngine::new(model)
                        .with_t_grid(*t_grid)
                        .with_x_grid(*x_grid)
                        .with_v_grid(*v_grid)
                        .calculate(&option)
                        .map_err(|e| format!("FdHestonVanillaEngine failed: {e}"))?,
                    "finite_difference",
                ),
                SvEngineKind::MonteCarlo => {
                    let eng = McEuropeanHestonEngine::<PseudoRandom, HestonProcess>::new(
                        proc,
                        McTimeSteps::Total(24),
                        McAccuracy::Samples(*num_paths),
                    )
                    .map_err(|e| format!("McEuropeanHestonEngine init failed: {e}"))?
                    .with_seed(42)
                    .with_antithetic_variate(true);
                    (
                        eng.calculate(&option)
                            .map_err(|e| format!("McEuropeanHestonEngine failed: {e}"))?,
                        "monte_carlo",
                    )
                }
            };
            (res, "heston".into(), eng_name.into())
        }
        StochasticVolModelSpec::Bates {
            v0,
            kappa,
            theta,
            sigma,
            rho,
            lambda,
            nu,
            delta,
            engine,
            t_grid,
            x_grid,
            v_grid,
        } => {
            let proc = Arc::new(BatesProcess::new(
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                Arc::clone(&spot_quote),
                *v0,
                *kappa,
                *theta,
                *sigma,
                *rho,
                *lambda,
                *nu,
                *delta,
            ));
            let model = Arc::new(RwLock::new(
                BatesModel::new(proc).map_err(|e| format!("BatesModel: {e}"))?,
            ));
            let (res, eng_name) = match engine {
                SvEngineKind::Analytic => (
                    BatesEngine::new(AnalyticBatesPricer::new(model, 144))
                        .calculate(&option)
                        .map_err(|e| format!("BatesEngine failed: {e}"))?,
                    "analytic",
                ),
                SvEngineKind::FiniteDifference => (
                    FdBatesVanillaEngine::new(model)
                        .with_t_grid(*t_grid)
                        .with_x_grid(*x_grid)
                        .with_v_grid(*v_grid)
                        .calculate(&option)
                        .map_err(|e| format!("FdBatesVanillaEngine failed: {e}"))?,
                    "finite_difference",
                ),
                SvEngineKind::MonteCarlo => unreachable!(),
            };
            (res, "bates".into(), eng_name.into())
        }
        StochasticVolModelSpec::JumpDiffusion {
            vol_decimal,
            jump_intensity,
            jump_mean,
            jump_vol,
        } => {
            let vol_ts: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
                eval_date,
                Calendar::new(NullCalendar::new()),
                *vol_decimal,
                dc,
            ));
            let proc = Arc::new(Merton76Process::new(
                spot_quote,
                q_ts,
                r_ts,
                vol_ts,
                Arc::new(SimpleQuote::new(*jump_intensity)),
                Arc::new(SimpleQuote::new(*jump_mean)),
                Arc::new(SimpleQuote::new(*jump_vol)),
            ));
            let res = JumpDiffusionEngine::new(proc)
                .calculate(&option)
                .map_err(|e| format!("JumpDiffusionEngine failed: {e}"))?;
            (res, "jump_diffusion".into(), "analytic".into())
        }
        StochasticVolModelSpec::Cev {
            alpha,
            beta,
            engine,
            t_grid,
            x_grid,
        } => {
            let f0 = params.spot * q_ts.discount(expiry, true).map_err(|e| e.to_string())?
                / r_ts.discount(expiry, true).map_err(|e| e.to_string())?;
            let (res, eng_name) = match engine {
                CevEngineKind::Analytic => (
                    AnalyticCevEngine::new(f0, *alpha, *beta, r_ts)
                        .map_err(|e| format!("AnalyticCevEngine init failed: {e}"))?
                        .calculate(&option)
                        .map_err(|e| format!("AnalyticCevEngine failed: {e}"))?,
                    "analytic",
                ),
                CevEngineKind::FiniteDifference => (
                    FdCevVanillaEngine::new(f0, *alpha, *beta, r_ts)
                        .with_t_grid(*t_grid)
                        .with_x_grid(*x_grid)
                        .calculate(&option)
                        .map_err(|e| format!("FdCevVanillaEngine failed: {e}"))?,
                    "finite_difference",
                ),
            };
            (res, "cev".into(), eng_name.into())
        }
        StochasticVolModelSpec::RoughHeston {
            v0,
            kappa,
            theta,
            sigma,
            rho,
            hurst,
        } => {
            let proc = Arc::new(HestonProcess::new(
                r_ts, q_ts, spot_quote, *v0, *kappa, *theta, *sigma, *rho,
            ));
            let model = Arc::new(RwLock::new(
                RoughHestonModel::new(proc, *hurst)
                    .map_err(|e| format!("RoughHestonModel failed: {e}"))?,
            ));
            let res = AnalyticRoughHestonEngine::new(model)
                .calculate(&option)
                .map_err(|e| format!("AnalyticRoughHestonEngine failed: {e}"))?;
            (res, "rough_heston".into(), "analytic".into())
        }
        StochasticVolModelSpec::SabrFd {
            alpha,
            beta,
            nu,
            rho,
            t_grid,
            f_grid,
            x_grid,
        } => {
            let f0 = params.spot * q_ts.discount(expiry, true).map_err(|e| e.to_string())?
                / r_ts.discount(expiry, true).map_err(|e| e.to_string())?;
            let res = FdSabrVanillaEngine::new(f0, *alpha, *beta, *nu, *rho, r_ts)
                .map_err(|e| format!("FdSabrVanillaEngine init failed: {e}"))?
                .with_t_grid(*t_grid)
                .with_f_grid(*f_grid)
                .with_x_grid(*x_grid)
                .calculate(&option)
                .map_err(|e| format!("FdSabrVanillaEngine failed: {e}"))?;
            (res, "sabr_fd".into(), "finite_difference".into())
        }
    };

    ensure_finite(&[("npv", results.value)])?;

    Ok(PriceStochasticVolOptionOutput {
        npv: results.value,
        model: model_name,
        engine: engine_name,
        delta: results.delta.filter(|v| v.is_finite()),
        gamma: results.gamma.filter(|v| v.is_finite()),
        theta: results.theta.filter(|v| v.is_finite()),
        error_estimate: results.error_estimate.filter(|v| v.is_finite()),
    })
}
