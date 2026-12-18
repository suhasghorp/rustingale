//! `simulate_paths`: Monte Carlo price paths, summarised for charting, with a link to all of them.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::math::randomnumbers::{BoxMullerGaussianRng, MersenneTwisterUniformRng};
use rustingale::models::processes::{
    GeneralizedBlackScholesProcess, HestonProcess, StochasticProcess, StochasticProcess1D,
};
use rustingale::termstructures::volatility::BlackConstantVol;
use rustingale::time::calendars::NullCalendar;
use rustingale::{Calendar, Date, FlatForward, Quote, SimpleQuote, YieldTermStructure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::download::{self, PathDownload};
use crate::tools::common::DayCountKind;
use crate::validation::to_ql_date;

const MIN_PATHS: usize = 100;
const MAX_PATHS: usize = 10_000;
const MAX_STEPS: usize = 2_520;
/// Limit on `num_paths * num_steps`, which bounds both compute time and download size.
const MAX_VALUES: usize = 3_000_000;
const MAX_CHART_INTERVALS: usize = 50;
const SAMPLE_PATHS: usize = 20;
const PERCENTILES: [u8; 7] = [1, 5, 25, 50, 75, 95, 99];

/// Risk-neutral price model.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum PathModel {
    /// Geometric Brownian motion with constant volatility; suits equities and FX.
    BlackScholes {
        /// Annualised volatility as decimal (e.g., 0.20 for 20%).
        #[schemars(extend("minimum" = 1e-4, "maximum" = 3.0))]
        vol_decimal: f64,
    },
    /// Heston stochastic volatility (`dv = kappa*(theta - v)dt + sigma*sqrt(v)dW_v`).
    Heston {
        /// Initial variance (e.g., 0.04 for 20% volatility).
        #[schemars(extend("minimum" = 1e-6, "maximum" = 4.0))]
        v0: f64,
        /// Mean-reversion speed of the variance.
        #[schemars(extend("minimum" = 1e-3, "maximum" = 50.0))]
        kappa: f64,
        /// Long-run variance.
        #[schemars(extend("minimum" = 1e-6, "maximum" = 4.0))]
        theta: f64,
        /// Volatility of variance.
        #[schemars(extend("minimum" = 1e-3, "maximum" = 5.0))]
        sigma: f64,
        /// Correlation between price and variance.
        #[schemars(extend("minimum" = -0.999, "maximum" = 0.999))]
        rho: f64,
    },
}

/// Input parameters for `simulate_paths`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatePathsParams {
    /// Price model and its parameters.
    pub model: PathModel,
    /// Initial price.
    #[schemars(extend("minimum" = 1e-4, "maximum" = 1_000_000.0))]
    pub spot: f64,
    /// Continuously compounded risk-free rate as decimal.
    #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
    pub rate_decimal: f64,
    /// Continuous dividend yield (or foreign rate for FX) as decimal (default `0.0`).
    #[serde(default)]
    #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
    pub dividend_yield_decimal: f64,
    /// Simulation horizon in years (default `1.0`).
    #[serde(default = "default_horizon")]
    #[schemars(extend("minimum" = 0.01, "maximum" = 30.0))]
    pub horizon_years: f64,
    /// Equal time steps over the horizon (default `252`). `num_paths * num_steps` may not exceed 3,000,000.
    #[serde(default = "default_steps")]
    #[schemars(extend("minimum" = 1, "maximum" = 2520))]
    pub num_steps: usize,
    /// Number of paths (default `10000`).
    #[serde(default = "default_paths")]
    #[schemars(extend("minimum" = 100, "maximum" = 10000))]
    pub num_paths: usize,
    /// Random seed, at least 1 (default `42`). The same inputs and seed always give the same paths.
    #[serde(default = "default_seed")]
    #[schemars(extend("minimum" = 1))]
    pub seed: u32,
}

const fn default_horizon() -> f64 {
    1.0
}

const fn default_steps() -> usize {
    252
}

const fn default_paths() -> usize {
    MAX_PATHS
}

const fn default_seed() -> u32 {
    42
}

impl SimulatePathsParams {
    /// Checks every input against its documented range.
    pub fn validate(&self) -> Result<(), String> {
        in_range("spot", self.spot, 1e-4, 1_000_000.0)?;
        in_range("rate_decimal", self.rate_decimal, -0.20, 1.0)?;
        in_range(
            "dividend_yield_decimal",
            self.dividend_yield_decimal,
            -0.20,
            1.0,
        )?;
        in_range("horizon_years", self.horizon_years, 0.01, 30.0)?;
        match self.model {
            PathModel::BlackScholes { vol_decimal } => {
                in_range("vol_decimal", vol_decimal, 1e-4, 3.0)?;
            }
            PathModel::Heston {
                v0,
                kappa,
                theta,
                sigma,
                rho,
            } => {
                in_range("v0", v0, 1e-6, 4.0)?;
                in_range("kappa", kappa, 1e-3, 50.0)?;
                in_range("theta", theta, 1e-6, 4.0)?;
                in_range("sigma", sigma, 1e-3, 5.0)?;
                in_range("rho", rho, -0.999, 0.999)?;
            }
        }
        if !(1..=MAX_STEPS).contains(&self.num_steps) {
            return Err(format!("num_steps must be in 1..={MAX_STEPS}."));
        }
        if !(MIN_PATHS..=MAX_PATHS).contains(&self.num_paths) {
            return Err(format!("num_paths must be in {MIN_PATHS}..={MAX_PATHS}."));
        }
        if self.num_paths * self.num_steps > MAX_VALUES {
            return Err(format!(
                "num_paths * num_steps must not exceed {MAX_VALUES}; reduce one of them."
            ));
        }
        // The generator treats seed 0 as "seed from the clock", which would not be repeatable.
        if self.seed == 0 {
            return Err("seed must be at least 1.".into());
        }
        Ok(())
    }
}

fn in_range(name: &str, value: f64, min: f64, max: f64) -> Result<(), String> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(format!("{name} must be in [{min}, {max}], got {value}."))
    }
}

/// Simulated prices, one row per path with the initial price in the first column.
#[derive(Debug, Clone, PartialEq)]
pub struct PathSet {
    /// Time of each column in years.
    pub times: Vec<f64>,
    values: Vec<f32>,
}

impl PathSet {
    /// Iterates over the paths.
    pub fn paths(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.times.len())
    }

    /// Prices of all paths at one time, in ascending order.
    fn sorted_column(&self, step: usize) -> Vec<f32> {
        let mut column: Vec<f32> = self.paths().map(|path| path[step]).collect();
        column.sort_unstable_by(f32::total_cmp);
        column
    }
}

/// Simulates all paths. This is CPU-bound, so call it from a blocking thread.
pub fn simulate(params: &SimulatePathsParams) -> Result<PathSet, String> {
    params.validate()?;
    let columns = params.num_steps + 1;
    let dt = params.horizon_years / params.num_steps as f64;
    let times: Vec<f64> = (0..columns).map(|i| i as f64 * dt).collect();
    let mut gaussians =
        BoxMullerGaussianRng::new(MersenneTwisterUniformRng::new(u64::from(params.seed)));
    let mut values = Vec::with_capacity(params.num_paths * columns);
    let mut process = PriceProcess::new(params, &times[..params.num_steps], dt)?;

    for _ in 0..params.num_paths {
        process.restart();
        values.push(params.spot as f32);
        for (step, &t) in times[..params.num_steps].iter().enumerate() {
            let price = process.advance(step, t, dt, || gaussians.next().value)? as f32;
            if !price.is_finite() {
                return Err(format!(
                    "The simulation produced a non-finite price after t={t}; use less extreme inputs."
                ));
            }
            values.push(price);
        }
    }
    Ok(PathSet { times, values })
}

/// Log-price increment over one time step: `drift + std_dev * z` for a standard normal `z`.
#[derive(Debug, Clone, Copy)]
struct LogStep {
    drift: f64,
    std_dev: f64,
}

impl LogStep {
    /// Takes the step from `process`. It is the same for every price because the volatility is
    /// constant, so one lookup serves all paths.
    fn new(process: &GeneralizedBlackScholesProcess, t: f64, dt: f64) -> Self {
        let std_dev = process.std_deviation(t, 1.0, dt);
        let growth = process.expectation(t, 1.0, dt).ln();
        Self {
            drift: growth - 0.5 * std_dev * std_dev,
            std_dev,
        }
    }

    fn apply(self, price: f64, gaussian: f64) -> f64 {
        price * (self.drift + self.std_dev * gaussian).exp()
    }
}

/// A price model together with the state of the path being simulated.
enum PriceProcess {
    BlackScholes {
        steps: Vec<LogStep>,
        spot: f64,
        price: f64,
    },
    Heston {
        process: HestonProcess,
        initial: [f64; 2],
        state: [f64; 2],
    },
}

impl PriceProcess {
    /// `step_times` holds the start of each step of length `dt`.
    fn new(params: &SimulatePathsParams, step_times: &[f64], dt: f64) -> Result<Self, String> {
        let reference = curve_reference_date()?;
        let day_count = DayCountKind::Actual365Fixed.into_day_counter();
        let flat = |rate: f64| -> Result<Arc<dyn YieldTermStructure>, String> {
            FlatForward::continuous(reference, rate, day_count.clone())
                .map(|curve| Arc::new(curve) as Arc<dyn YieldTermStructure>)
                .map_err(|e| e.to_string())
        };
        let rate = flat(params.rate_decimal)?;
        let dividend = flat(params.dividend_yield_decimal)?;
        let spot = params.spot;
        let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
        Ok(match params.model {
            PathModel::BlackScholes { vol_decimal } => {
                let vol = Arc::new(BlackConstantVol::new(
                    reference,
                    Calendar::new(NullCalendar::new()),
                    vol_decimal,
                    day_count,
                ));
                let process =
                    GeneralizedBlackScholesProcess::with_constant_vol(quote, dividend, rate, vol)
                        .map_err(|e| e.to_string())?;
                Self::BlackScholes {
                    steps: step_times
                        .iter()
                        .map(|&t| LogStep::new(&process, t, dt))
                        .collect(),
                    spot,
                    price: spot,
                }
            }
            PathModel::Heston {
                v0,
                kappa,
                theta,
                sigma,
                rho,
            } => Self::Heston {
                process: HestonProcess::new(rate, dividend, quote, v0, kappa, theta, sigma, rho),
                initial: [spot, v0],
                state: [spot, v0],
            },
        })
    }

    fn restart(&mut self) {
        match self {
            Self::BlackScholes { spot, price, .. } => *price = *spot,
            Self::Heston { initial, state, .. } => *state = *initial,
        }
    }

    /// Moves the path over time step `step`, from `t` to `t + dt`, and returns the new price.
    fn advance(
        &mut self,
        step: usize,
        t: f64,
        dt: f64,
        mut gaussian: impl FnMut() -> f64,
    ) -> Result<f64, String> {
        match self {
            Self::BlackScholes { steps, price, .. } => {
                *price = steps[step].apply(*price, gaussian());
                Ok(*price)
            }
            Self::Heston { process, state, .. } => {
                let previous = *state;
                let shocks = [gaussian(), gaussian()];
                process
                    .evolve_into(t, &previous, dt, &shocks, state)
                    .map_err(|e| format!("Heston step failed: {e}"))?;
                Ok(state[0])
            }
        }
    }
}

/// Reference date of the flat curves. It does not affect results, which depend only on times.
fn curve_reference_date() -> Result<Date, String> {
    to_ql_date(NaiveDate::from_ymd_opt(2026, 1, 1).ok_or("Invalid curve reference date.")?)
}

/// Prices at one percentile for each chart time.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PercentileBand {
    /// Percentile (e.g., 5 means that 5% of paths are below this band).
    pub percentile: u8,
    /// Price at each entry of `times_years`.
    pub values: Vec<f64>,
}

/// Distribution of the price at the horizon.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TerminalStats {
    /// Average price over all paths.
    pub mean: f64,
    /// Standard deviation over all paths.
    pub std_dev: f64,
    /// Standard error of `mean`.
    pub standard_error: f64,
    /// Forward price `spot * exp((rate - dividend) * horizon)`, which `mean` estimates.
    pub forward: f64,
}

/// Output payload for `simulate_paths`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatePathsOutput {
    /// Number of paths simulated.
    pub num_paths: usize,
    /// Number of time steps simulated.
    pub num_steps: usize,
    /// Chart times in years, thinned to at most 51 points.
    pub times_years: Vec<f64>,
    /// Percentile bands at the chart times, calculated from every path.
    pub percentile_bands: Vec<PercentileBand>,
    /// The first 20 paths at the chart times, for drawing individual lines.
    pub sample_paths: Vec<Vec<f64>>,
    /// Distribution at the horizon, calculated from every path.
    pub terminal: TerminalStats,
    /// Links to every path at every step (`null` when the server has no HTTP endpoint).
    pub download: Option<PathDownload>,
}

/// Simulates the paths and summarises them for charting.
pub fn run(params: &SimulatePathsParams) -> Result<SimulatePathsOutput, String> {
    let set = simulate(params)?;
    let intervals = params.num_steps.min(MAX_CHART_INTERVALS);
    let chart_steps: Vec<usize> = (0..=intervals)
        .map(|i| i * params.num_steps / intervals)
        .collect();

    let columns: Vec<Vec<f32>> = chart_steps
        .iter()
        .map(|&step| set.sorted_column(step))
        .collect();
    let percentile_bands = PERCENTILES
        .iter()
        .map(|&percentile| PercentileBand {
            percentile,
            values: columns
                .iter()
                .map(|column| round_significant(percentile_of(column, percentile)))
                .collect(),
        })
        .collect();
    let sample_paths = set
        .paths()
        .take(SAMPLE_PATHS)
        .map(|path| {
            chart_steps
                .iter()
                .map(|&step| round_significant(f64::from(path[step])))
                .collect()
        })
        .collect();

    Ok(SimulatePathsOutput {
        num_paths: params.num_paths,
        num_steps: params.num_steps,
        times_years: chart_steps
            .iter()
            .map(|&step| round_significant(set.times[step]))
            .collect(),
        percentile_bands,
        sample_paths,
        terminal: terminal_stats(params, &set.sorted_column(params.num_steps)),
        download: download::link_for(params)?,
    })
}

fn terminal_stats(params: &SimulatePathsParams, prices: &[f32]) -> TerminalStats {
    let n = prices.len() as f64;
    let mean = prices.iter().copied().map(f64::from).sum::<f64>() / n;
    let sum_squares: f64 = prices.iter().map(|&p| (f64::from(p) - mean).powi(2)).sum();
    let std_dev = (sum_squares / (n - 1.0)).sqrt();
    let carry = params.rate_decimal - params.dividend_yield_decimal;
    TerminalStats {
        mean,
        std_dev,
        standard_error: std_dev / n.sqrt(),
        forward: params.spot * (carry * params.horizon_years).exp(),
    }
}

/// Linearly interpolated percentile of ascending `sorted` values.
fn percentile_of(sorted: &[f32], percentile: u8) -> f64 {
    let position = f64::from(percentile) / 100.0 * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let (low, high) = (f64::from(sorted[below]), f64::from(sorted[above]));
    low + (high - low) * (position - below as f64)
}

/// Rounds to 6 significant digits to keep the response small.
fn round_significant(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let scale = 10_f64.powi(5 - x.abs().log10().floor() as i32);
    (x * scale).round() / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const HESTON: PathModel = PathModel::Heston {
        v0: 0.04,
        kappa: 1.8,
        theta: 0.048,
        sigma: 0.38,
        rho: -0.7,
    };

    fn params(model: PathModel) -> SimulatePathsParams {
        SimulatePathsParams {
            model,
            spot: 100.0,
            rate_decimal: 0.045,
            dividend_yield_decimal: 0.015,
            horizon_years: 1.0,
            num_steps: 252,
            num_paths: 10_000,
            seed: 42,
        }
    }

    #[test]
    fn both_models_reproduce_the_forward() {
        for model in [PathModel::BlackScholes { vol_decimal: 0.2 }, HESTON] {
            let out = run(&params(model)).expect("simulate");
            let error = (out.terminal.mean - out.terminal.forward).abs();
            assert!(
                error < 4.0 * out.terminal.standard_error,
                "{model:?}: {:?}",
                out.terminal
            );
        }
    }

    #[test]
    fn black_scholes_percentiles_match_the_lognormal_distribution() {
        let vol = 0.2;
        let out = run(&params(PathModel::BlackScholes { vol_decimal: vol })).expect("simulate");
        // Standard normal quantiles for the 5th, 50th, and 95th percentiles.
        for (percentile, z) in [(5, -1.644_854), (50, 0.0), (95, 1.644_854)] {
            let exact = 100.0 * (0.045 - 0.015 - 0.5 * vol * vol + vol * z).exp();
            let band = out
                .percentile_bands
                .iter()
                .find(|b| b.percentile == percentile)
                .expect("band");
            let simulated = *band.values.last().expect("value");
            assert!(
                (simulated / exact - 1.0).abs() < 0.015,
                "p{percentile}: {simulated} vs {exact}"
            );
        }
    }

    #[test]
    fn precomputed_steps_match_the_library_process() {
        let reference = curve_reference_date().expect("date");
        let day_count = DayCountKind::Actual365Fixed.into_day_counter();
        let flat = |rate| {
            Arc::new(FlatForward::continuous(reference, rate, day_count.clone()).expect("curve"))
        };
        for (rate, dividend, vol, dt) in [
            (0.045, 0.015, 0.2, 1.0 / 252.0),
            (-0.01, 0.03, 0.6, 0.5),
            (0.0, 0.0, 1e-4, 1.0 / 2520.0),
        ] {
            let process = GeneralizedBlackScholesProcess::with_constant_vol(
                Arc::new(SimpleQuote::new(100.0)),
                flat(dividend),
                flat(rate),
                Arc::new(BlackConstantVol::new(
                    reference,
                    Calendar::new(NullCalendar::new()),
                    vol,
                    day_count.clone(),
                )),
            )
            .expect("process");
            for t in [0.0, 0.5, 5.0] {
                let step = LogStep::new(&process, t, dt);
                for (price, gaussian) in [(100.0, 0.0), (80.0, -2.5), (130.0, 3.0)] {
                    let expected = process.evolve(t, price, dt, gaussian);
                    let actual = step.apply(price, gaussian);
                    assert!(
                        (actual / expected - 1.0).abs() < 1e-12,
                        "t={t}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn output_is_small_and_consistent_with_the_full_set() {
        let params = params(HESTON);
        let out = run(&params).expect("simulate");
        let set = simulate(&params).expect("repeat");
        assert_eq!(out.times_years.len(), 51);
        assert_eq!(out.sample_paths.len(), SAMPLE_PATHS);
        let numbers = out.times_years.len() * (1 + PERCENTILES.len() + SAMPLE_PATHS);
        assert!(numbers < 1_500);
        assert_eq!(set.paths().len(), 10_000);
        let first = set.paths().next().expect("path");
        let last_price = round_significant(f64::from(first[252]));
        assert_eq!(out.sample_paths[0][50], last_price);
        for bands in out.percentile_bands.windows(2) {
            assert!(
                bands[0]
                    .values
                    .iter()
                    .zip(&bands[1].values)
                    .all(|(low, high)| low <= high)
            );
        }
    }

    #[test]
    fn out_of_range_inputs_are_rejected() {
        let valid = params(HESTON);
        assert_eq!(valid.validate(), Ok(()));
        for invalid in [
            SimulatePathsParams { seed: 0, ..valid },
            SimulatePathsParams {
                spot: f64::NAN,
                ..valid
            },
            SimulatePathsParams {
                num_paths: 10_001,
                ..valid
            },
            SimulatePathsParams {
                num_steps: 301,
                ..valid
            },
            SimulatePathsParams {
                model: PathModel::BlackScholes { vol_decimal: 0.0 },
                ..valid
            },
        ] {
            assert!(invalid.validate().is_err(), "{invalid:?}");
        }
    }
}
