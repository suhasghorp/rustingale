//! Historical Simulation Value-at-Risk and Expected Shortfall calculators
//! (`OREAnalytics::HistoricalSimulationVarCalculator`).

use crate::market_risk::risk_factor::{RiskClass, RiskFactorKey};
use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_time::Date;

/// P&L accounting mode between Clean and Dirty Historical Simulation VaR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HistoricalPnlMode {
    /// Hold valuation date fixed at `t0`; move only market risk factors.
    #[default]
    Clean,
    /// Roll valuation date forward over the MPOR holding period (`t1 = t0 + mpor`)
    /// and optionally include intermediate cashflows settling inside `(t0, t1]`.
    Dirty {
        /// Advance valuation date (`asof`) forward by `mpor_days`.
        include_theta: bool,
        /// Add intermediate cashflows settling in `(t0, t1]`.
        include_period_cashflows: bool,
    },
}

/// Summary statistics and VaR/ES metrics computed over a historical P&L vector.
#[derive(Debug, Clone)]
pub struct VarDistributionSummary {
    /// Arithmetic mean P&L across windows.
    pub mean: Real,
    /// Sample median P&L.
    pub median: Real,
    /// Sample standard deviation (`n - 1` denominator, or `0` if `n < 2`).
    pub std_dev: Real,
    /// Minimum (worst) P&L in accounting sign.
    pub worst_pnl: Real,
    /// Maximum (best) P&L in accounting sign.
    pub best_pnl: Real,
    /// Window index corresponding to `worst_pnl`.
    pub worst_window_idx: usize,
    /// P&L quantiles matching each requested probability `p` in accounting sign.
    pub quantiles: Vec<(Real, Real)>,
    /// Expected shortfall matching each requested probability `p` in accounting sign.
    pub expected_shortfalls: Vec<(Real, Real)>,
}

/// One-factor-at-a-time risk-factor P&L attribution entry (`riskFactor_PnL`).
#[derive(Debug, Clone)]
pub struct RiskFactorAttribution {
    /// Risk factor key shocked individually.
    pub key: RiskFactorKey,
    /// Asset-class bucket.
    pub risk_class: RiskClass,
    /// Standalone P&L from shocking only `key` on the target window.
    pub pnl: Real,
}

/// One row in standalone risk-class VaR breakdown (`All`, `InterestRate`, `FX`, `Equity`, ...).
#[derive(Debug, Clone)]
pub struct RiskClassVarSummary {
    /// Asset-class bucket.
    pub risk_class: RiskClass,
    /// 95% VaR quoted as positive loss.
    pub var_95: Real,
    /// 99% VaR quoted as positive loss.
    pub var_99: Real,
    /// 99% Expected Shortfall quoted as positive loss.
    pub es_99: Real,
}

/// Full portfolio Historical Simulation VaR report matching ORE's `HistoricalSimulationVarReport`.
#[derive(Debug, Clone)]
pub struct HistoricalVarReport {
    /// Valuation date `t0`.
    pub asof_date: Date,
    /// Scenario revaluation date (`t0` for Clean P&L, `t0 + mpor` for Dirty P&L).
    pub scenario_date: Date,
    /// Holding period in business days.
    pub mpor_days: i32,
    /// P&L mode applied.
    pub pnl_mode: HistoricalPnlMode,
    /// Number of historical windows evaluated.
    pub num_windows: usize,
    /// Portfolio base market NPV in base currency.
    pub base_npv: Real,
    /// Full window P&L distribution summary.
    pub summary: VarDistributionSummary,
    /// Standalone risk-class breakdown rows.
    pub risk_class_breakdown: Vec<RiskClassVarSummary>,
    /// Worst-window single-factor attributions.
    pub worst_window_attribution: Vec<RiskFactorAttribution>,
}

/// Historical Simulation VaR and Expected Shortfall quantile calculator
/// matching `OREAnalytics::HistoricalSimulationVarCalculator`.
///
/// P&Ls follow standard accounting sign convention: losses are negative and gains are positive.
#[derive(Debug, Clone)]
pub struct HistoricalSimulationVarCalculator {
    sorted_pnls: Vec<Real>,
    raw_pnls: Vec<Real>,
}

impl HistoricalSimulationVarCalculator {
    /// Constructs a calculator from raw scenario P&Ls (`losses < 0`, `gains > 0`).
    pub fn new(pnls: Vec<Real>) -> Result<Self> {
        ql_require!(!pnls.is_empty(), "P&L sample vector cannot be empty");
        for (i, &v) in pnls.iter().enumerate() {
            if !v.is_finite() {
                return Err(QlError::InvalidArgument(format!(
                    "non-finite P&L ({v}) at window {i}"
                )));
            }
        }
        let mut sorted_pnls = pnls.clone();
        sorted_pnls.sort_by(Real::total_cmp);
        Ok(Self {
            sorted_pnls,
            raw_pnls: pnls,
        })
    }

    /// Underlying unsorted P&Ls in chronological window order.
    #[must_use]
    pub fn pnls(&self) -> &[Real] {
        &self.raw_pnls
    }

    /// Ascending sorted P&Ls (worst loss at index `0`).
    #[must_use]
    pub fn sorted_pnls(&self) -> &[Real] {
        &self.sorted_pnls
    }

    /// Empirical P&L quantile at cumulative probability `p` in `(0, 1)` matching ORE's
    /// `boost::accumulators::tag::tail_quantile<right>` order-statistic convention.
    ///
    /// For left-tail VaR pass `p = 0.01` (99% confidence) or `p = 0.05` (95% confidence);
    /// for right-tail P&L pass `p = 0.95` or `p = 0.99`. Returned values carry accounting
    /// sign (negative for losses).
    pub fn quantile(&self, p: Real) -> Result<Real> {
        ql_require!(
            p.is_finite() && p > 0.0 && p < 1.0,
            "quantile probability p ({p}) must be in (0, 1)"
        );
        let n = self.sorted_pnls.len();
        // Matches boost::accumulators::tail_quantile<right>::extract:
        // dist_from_right = floor((1 - p) * n), index_from_left = (n - 1) - dist_from_right
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "(1 - p) * n is non-negative and bounded by n"
        )]
        let from_right = ((1.0 - p) * (n as Real)).floor() as usize;
        let idx = n.saturating_sub(1).saturating_sub(from_right).min(n - 1);
        Ok(self.sorted_pnls[idx])
    }

    /// Positive VaR loss number at confidence level `confidence` (e.g., `0.99` -> `-quantile(0.01)`).
    pub fn var_loss(&self, confidence: Real) -> Result<Real> {
        ql_require!(
            confidence.is_finite() && confidence > 0.0 && confidence < 1.0,
            "confidence ({confidence}) must be in (0, 1)"
        );
        Ok(-self.quantile(1.0 - confidence)?)
    }

    /// Conditional Expected Shortfall matching ORE's `HistoricalSimulationVarCalculator::expectedShortfall`:
    /// arithmetic mean of all `pnl <= quantile(p)` (accounting sign: negative for tail losses).
    pub fn expected_shortfall(&self, p: Real) -> Result<Real> {
        let q = self.quantile(p)?;
        let mut sum = 0.0;
        let mut count = 0_usize;
        for &v in &self.sorted_pnls {
            if v <= q {
                sum += v;
                count += 1;
            }
        }
        ql_require!(count > 0, "empty tail slice for expected shortfall");
        Ok(sum / (count as Real))
    }

    /// Positive Expected Shortfall loss at `confidence` (e.g., `0.99` -> `-expected_shortfall(0.01)`).
    pub fn expected_shortfall_loss(&self, confidence: Real) -> Result<Real> {
        ql_require!(
            confidence.is_finite() && confidence > 0.0 && confidence < 1.0,
            "confidence ({confidence}) must be in (0, 1)"
        );
        Ok(-self.expected_shortfall(1.0 - confidence)?)
    }

    /// Computes full distribution statistics plus `(p, quantile)` and `(p, expected_shortfall)` pairs.
    pub fn summary(&self, quantile_probs: &[Real]) -> Result<VarDistributionSummary> {
        let n = self.raw_pnls.len();
        let mean = self.raw_pnls.iter().sum::<Real>() / (n as Real);
        let std_dev = if n > 1 {
            let var = self
                .raw_pnls
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<Real>()
                / ((n - 1) as Real);
            var.sqrt()
        } else {
            0.0
        };
        let median = if n % 2 == 0 {
            f64::midpoint(self.sorted_pnls[n / 2 - 1], self.sorted_pnls[n / 2])
        } else {
            self.sorted_pnls[n / 2]
        };

        let mut worst_window_idx = 0_usize;
        let mut worst_pnl = self.raw_pnls[0];
        for (idx, &v) in self.raw_pnls.iter().enumerate().skip(1) {
            if v < worst_pnl {
                worst_pnl = v;
                worst_window_idx = idx;
            }
        }
        let best_pnl = self.sorted_pnls[n - 1];

        let mut quantiles = Vec::with_capacity(quantile_probs.len());
        let mut expected_shortfalls = Vec::with_capacity(quantile_probs.len());
        for &p in quantile_probs {
            quantiles.push((p, self.quantile(p)?));
            expected_shortfalls.push((p, self.expected_shortfall(p)?));
        }

        Ok(VarDistributionSummary {
            mean,
            median,
            std_dev,
            worst_pnl,
            best_pnl,
            worst_window_idx,
            quantiles,
            expected_shortfalls,
        })
    }
}
