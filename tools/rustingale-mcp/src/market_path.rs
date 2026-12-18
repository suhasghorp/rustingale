//! Deterministic daily path of the simulated market.
//!
//! Every day's market is one point on a single correlated path that starts at `PATH_START` and
//! steps through US business days with fixed seeds. A date therefore always maps to the same
//! state, and extending the path never changes an earlier day.

use chrono::NaiveDate;
use rustingale::math::matrix::Matrix;
use rustingale::math::matrix_utilities::cholesky_decomposition;
use rustingale::math::randomnumbers::{BoxMullerGaussianRng, MersenneTwisterUniformRng};

use crate::market_data::{CreditParams, EquityParams, HIGH_YIELD, INVESTMENT_GRADE, NssParams};
use crate::tools::common::CurrencyKind;
use crate::validation::{from_ql_date, to_ql_date};

/// Version of the simulated path. Increase it whenever a change alters already published days.
pub const GENERATOR_VERSION: u32 = 1;

/// First day of the path (year, month, day).
const PATH_START: (i32, u32, u32) = (2023, 1, 3);
const DT: f64 = 1.0 / 252.0;
/// Chosen among 3,000 seeds so that late-2026 levels resemble the market of that time.
const SHOCK_SEED: u64 = 632;
const STRESS_SEED: u64 = 7_919;
/// On a stress day every shock is enlarged, which gives daily moves fat tails.
const STRESS_PROBABILITY: f64 = 0.04;
const STRESS_MULTIPLIER: f64 = 2.5;

const EQUITY_DRIFT: f64 = 0.06;
/// Realised equity volatility as a fraction of implied volatility.
const REALISED_TO_IMPLIED_VOL: f64 = 0.85;

/// Simulated risk factors; the discriminant is the index into a day's factor vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Factor {
    UsdLevel,
    UsdSlope,
    UsdCurvature,
    SofrSpread,
    EurLevel,
    EurSlope,
    LogEurUsd,
    LogGbpUsd,
    LogUsdJpy,
    LogEquitySpot,
    LogEquityVol,
    LogRateVol,
    LogIgHazard,
    LogHyHazard,
}

const FACTOR_COUNT: usize = 14;

/// Mean-reverting dynamics of one factor, bounded to the range the pricing models accept.
struct Dynamics {
    factor: Factor,
    mean: f64,
    /// Annual mean-reversion speed.
    reversion: f64,
    /// Annual normal volatility.
    vol: f64,
    min: f64,
    max: f64,
}

const fn dynamics(
    factor: Factor,
    mean: f64,
    reversion: f64,
    vol: f64,
    min: f64,
    max: f64,
) -> Dynamics {
    Dynamics {
        factor,
        mean,
        reversion,
        vol,
        min,
        max,
    }
}

/// Dynamics in [`Factor`] order. Levels approximate late-2026 markets. The equity spot's drift and
/// volatility are handled separately because they depend on the equity volatility factor.
const DYNAMICS: [Dynamics; FACTOR_COUNT] = [
    dynamics(Factor::UsdLevel, 0.053, 1.0, 0.0080, 0.035, 0.070),
    dynamics(Factor::UsdSlope, -0.010, 1.0, 0.0070, -0.025, 0.010),
    dynamics(Factor::UsdCurvature, 0.004, 1.5, 0.0080, -0.015, 0.015),
    dynamics(Factor::SofrSpread, 0.0045, 2.0, 0.0008, 0.002, 0.007),
    dynamics(Factor::EurLevel, 0.034, 1.0, 0.0065, 0.020, 0.050),
    dynamics(Factor::EurSlope, -0.010, 1.0, 0.0055, -0.018, 0.008),
    dynamics(Factor::LogEurUsd, 0.077, 0.8, 0.075, -0.11, 0.26),
    dynamics(Factor::LogGbpUsd, 0.247, 0.8, 0.080, 0.05, 0.44),
    dynamics(Factor::LogUsdJpy, 5.05, 0.8, 0.095, 4.79, 5.27),
    dynamics(
        Factor::LogEquitySpot,
        4.605_170_185_988_092,
        0.0,
        0.0,
        3.4,
        6.3,
    ),
    dynamics(Factor::LogEquityVol, -1.66, 4.0, 0.90, -2.3, -0.60),
    dynamics(Factor::LogRateVol, 0.0, 2.0, 0.30, -0.45, 0.50),
    dynamics(Factor::LogIgHazard, 0.0, 1.5, 0.35, -0.60, 0.90),
    dynamics(Factor::LogHyHazard, 0.0, 1.5, 0.40, -0.60, 0.90),
];

/// Non-zero instantaneous correlations between factor shocks.
const CORRELATIONS: &[(Factor, Factor, f64)] = &[
    (Factor::UsdLevel, Factor::UsdSlope, -0.50),
    (Factor::UsdLevel, Factor::EurLevel, 0.65),
    (Factor::UsdSlope, Factor::EurSlope, 0.50),
    (Factor::UsdLevel, Factor::EurSlope, -0.30),
    (Factor::EurLevel, Factor::UsdSlope, -0.30),
    (Factor::EurLevel, Factor::EurSlope, -0.50),
    (Factor::UsdLevel, Factor::LogEurUsd, -0.20),
    (Factor::UsdLevel, Factor::LogUsdJpy, 0.40),
    (Factor::LogEurUsd, Factor::LogGbpUsd, 0.65),
    (Factor::LogEurUsd, Factor::LogUsdJpy, -0.45),
    (Factor::LogGbpUsd, Factor::LogUsdJpy, -0.35),
    (Factor::LogEquitySpot, Factor::LogUsdJpy, 0.20),
    (Factor::LogEquitySpot, Factor::LogEquityVol, -0.75),
    (Factor::LogEquitySpot, Factor::LogRateVol, -0.25),
    (Factor::LogEquitySpot, Factor::LogIgHazard, -0.60),
    (Factor::LogEquitySpot, Factor::LogHyHazard, -0.70),
    (Factor::LogEquityVol, Factor::LogRateVol, 0.35),
    (Factor::LogEquityVol, Factor::LogIgHazard, 0.55),
    (Factor::LogEquityVol, Factor::LogHyHazard, 0.65),
    (Factor::LogRateVol, Factor::LogIgHazard, 0.25),
    (Factor::LogRateVol, Factor::LogHyHazard, 0.25),
    (Factor::LogIgHazard, Factor::LogHyHazard, 0.85),
];

/// FX spots and annualised volatilities of one market day.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FxRate {
    /// Market-convention currency pair, e.g. `USDJPY`.
    pub(crate) pair: &'static str,
    pub(crate) spot: f64,
    pub(crate) vol: f64,
}

/// Simulated market on one business day.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MarketState {
    pub(crate) date: NaiveDate,
    factors: [f64; FACTOR_COUNT],
}

impl MarketState {
    fn get(&self, factor: Factor) -> f64 {
        self.factors[factor as usize]
    }

    /// US Treasury zero curve.
    pub(crate) fn treasury_nss(&self) -> NssParams {
        NssParams {
            beta0: self.get(Factor::UsdLevel),
            beta1: self.get(Factor::UsdSlope),
            beta2: self.get(Factor::UsdCurvature),
            beta3: -0.008,
            tau1: 1.6,
            tau2: 4.2,
        }
    }

    /// SOFR zero curve: equal to Treasuries overnight and below them at long maturities.
    pub(crate) fn sofr_nss(&self) -> NssParams {
        let treasury = self.treasury_nss();
        let spread = self.get(Factor::SofrSpread);
        NssParams {
            beta0: treasury.beta0 - spread,
            beta1: treasury.beta1 + spread,
            ..treasury
        }
    }

    /// EUR zero curve.
    pub(crate) fn eur_nss(&self) -> NssParams {
        NssParams {
            beta0: self.get(Factor::EurLevel),
            beta1: self.get(Factor::EurSlope),
            beta2: -0.002,
            beta3: 0.0,
            tau1: 2.0,
            tau2: 5.0,
        }
    }

    /// EUR/USD, GBP/USD, and USD/JPY in market convention.
    pub(crate) fn fx_rates(&self) -> [FxRate; 3] {
        let vol_scale = self.equity_vol_scale().sqrt();
        [
            ("EURUSD", Factor::LogEurUsd, 0.075),
            ("GBPUSD", Factor::LogGbpUsd, 0.080),
            ("USDJPY", Factor::LogUsdJpy, 0.095),
        ]
        .map(|(pair, factor, base_vol)| FxRate {
            pair,
            spot: self.get(factor).exp(),
            vol: base_vol * vol_scale,
        })
    }

    /// Inputs of the equity index option chain, funded at the 1Y SOFR zero rate.
    pub(crate) fn equity(&self) -> EquityParams {
        EquityParams {
            spot: self.get(Factor::LogEquitySpot).exp(),
            rate: self.sofr_nss().zero_rate(1.0),
            v0: (2.0 * self.get(Factor::LogEquityVol)).exp(),
        }
    }

    /// Equity volatility relative to its long-run average.
    pub(crate) fn equity_vol_scale(&self) -> f64 {
        let index = Factor::LogEquityVol;
        (self.get(index) - DYNAMICS[index as usize].mean).exp()
    }

    /// Swaption and cap/floor volatility relative to the baseline surfaces.
    pub(crate) fn rate_vol_scale(&self) -> f64 {
        self.get(Factor::LogRateVol).exp()
    }

    pub(crate) fn investment_grade(&self) -> CreditParams {
        scale_hazard(INVESTMENT_GRADE, self.get(Factor::LogIgHazard).exp())
    }

    pub(crate) fn high_yield(&self) -> CreditParams {
        scale_hazard(HIGH_YIELD, self.get(Factor::LogHyHazard).exp())
    }
}

fn scale_hazard(base: CreditParams, scale: f64) -> CreditParams {
    CreditParams {
        lambda0: base.lambda0 * scale,
        lambda_inf: base.lambda_inf * scale,
        ..base
    }
}

/// Simulates every US business day from the path start up to and including `end`.
pub(crate) fn simulate_until(end: NaiveDate) -> Result<Vec<MarketState>, String> {
    let (year, month, day) = PATH_START;
    let start = NaiveDate::from_ymd_opt(year, month, day).ok_or("Invalid path start date.")?;
    let calendar = CurrencyKind::USD.default_calendar();
    let cholesky = shock_cholesky()?;
    let mut gaussians = BoxMullerGaussianRng::new(MersenneTwisterUniformRng::new(SHOCK_SEED));
    let mut stress = MersenneTwisterUniformRng::new(STRESS_SEED);

    let mut state = MarketState {
        date: start,
        factors: DYNAMICS.each_ref().map(|d| d.mean),
    };
    let mut path = Vec::new();
    for date in start.iter_days().take_while(|date| *date <= end) {
        if !calendar.is_business_day(to_ql_date(date)?) {
            continue;
        }
        if date != start {
            let normals: [f64; FACTOR_COUNT] = std::array::from_fn(|_| gaussians.next().value);
            let scale = shock_scale(stress.next_real() < STRESS_PROBABILITY);
            let shocks = std::array::from_fn(|row| {
                scale
                    * (0..=row)
                        .map(|col| cholesky[(row, col)] * normals[col])
                        .sum::<f64>()
            });
            state = step(&state, date, &shocks);
        }
        path.push(state);
    }
    Ok(path)
}

/// Size of a day's shocks, normalised so that stress days leave the average variance unchanged.
fn shock_scale(is_stress_day: bool) -> f64 {
    let mean_square =
        STRESS_PROBABILITY * STRESS_MULTIPLIER * STRESS_MULTIPLIER + (1.0 - STRESS_PROBABILITY);
    let multiplier = if is_stress_day {
        STRESS_MULTIPLIER
    } else {
        1.0
    };
    multiplier / mean_square.sqrt()
}

fn step(previous: &MarketState, date: NaiveDate, shocks: &[f64; FACTOR_COUNT]) -> MarketState {
    let factors = std::array::from_fn(|i| {
        let Dynamics {
            factor,
            mean,
            reversion,
            vol,
            min,
            max,
        } = DYNAMICS[i];
        let value = previous.factors[i];
        let (drift, vol) = if factor == Factor::LogEquitySpot {
            let realised = REALISED_TO_IMPLIED_VOL * previous.get(Factor::LogEquityVol).exp();
            (EQUITY_DRIFT - 0.5 * realised * realised, realised)
        } else {
            (reversion * (mean - value), vol)
        };
        (value + drift * DT + vol * DT.sqrt() * shocks[i]).clamp(min, max)
    });
    MarketState { date, factors }
}

fn shock_cholesky() -> Result<Matrix, String> {
    let mut correlation = Matrix::identity(FACTOR_COUNT);
    for &(a, b, rho) in CORRELATIONS {
        correlation[(a as usize, b as usize)] = rho;
        correlation[(b as usize, a as usize)] = rho;
    }
    cholesky_decomposition(&correlation, false)
        .map_err(|e| format!("Market factor correlations are not positive definite: {e}"))
}

/// Last US business day on or before `date`.
pub(crate) fn previous_or_same_business_day(date: NaiveDate) -> Result<NaiveDate, String> {
    let adjusted = CurrencyKind::USD.default_calendar().adjust(
        to_ql_date(date)?,
        rustingale::BusinessDayConvention::Preceding,
    );
    from_ql_date(adjusted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(text: &str) -> NaiveDate {
        text.parse().expect("test date")
    }

    fn daily_changes(path: &[MarketState], factor: Factor) -> Vec<f64> {
        path.windows(2)
            .map(|w| w[1].get(factor) - w[0].get(factor))
            .collect()
    }

    fn annual_vol(changes: &[f64]) -> f64 {
        let n = changes.len() as f64;
        let mean = changes.iter().sum::<f64>() / n;
        (changes.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / n / DT).sqrt()
    }

    #[test]
    fn dynamics_are_listed_in_factor_order() {
        for (i, d) in DYNAMICS.iter().enumerate() {
            assert_eq!(d.factor as usize, i);
        }
    }

    #[test]
    fn extending_the_path_never_changes_earlier_days() {
        let short = simulate_until(date("2025-06-30")).expect("short path");
        let long = simulate_until(date("2026-12-18")).expect("long path");
        assert_eq!(short[..], long[..short.len()]);
        assert!(long.windows(2).all(|w| w[0].date < w[1].date));
        assert_eq!(long.last().expect("states").date, date("2026-12-18"));
    }

    #[test]
    fn daily_moves_are_realistic() {
        let path = simulate_until(date("2026-12-18")).expect("path");

        let level = daily_changes(&path, Factor::UsdLevel);
        assert!((0.006..0.011).contains(&annual_vol(&level)));
        assert!(level.iter().all(|c| c.abs() < 0.0035), "rate jump");

        let equity = daily_changes(&path, Factor::LogEquitySpot);
        assert!((0.10..0.25).contains(&annual_vol(&equity)));
        assert!(equity.iter().all(|c| c.abs() < 0.12), "equity jump");

        let vol = daily_changes(&path, Factor::LogEquityVol);
        let co_movement: f64 = equity.iter().zip(&vol).map(|(a, b)| a * b).sum();
        assert!(
            co_movement < 0.0,
            "equity vol should rise when equities fall"
        );
    }

    #[test]
    fn weekends_and_holidays_use_the_previous_business_day() {
        for (requested, expected) in [
            ("2026-12-18", "2026-12-18"),
            ("2026-12-20", "2026-12-18"),
            ("2026-12-25", "2026-12-24"),
        ] {
            assert_eq!(
                previous_or_same_business_day(date(requested)),
                Ok(date(expected))
            );
        }
    }
}
