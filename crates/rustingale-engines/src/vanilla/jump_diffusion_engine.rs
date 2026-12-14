//! Merton (1976) jump-diffusion engine
//! (`ql/pricingengines/vanilla/jumpdiffusionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::PoissonDistribution;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, Merton76Process};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;

use super::analytic_european_engine::{AnalyticEuropeanEngine, expired_results};

/// Prices European options under Merton's jump diffusion as a Poisson-weighted
/// sum of Black-Scholes prices, one per number of jumps
/// (`QuantLib::JumpDiffusionEngine`).
///
/// The `i`-jump term uses a flat rate and volatility carrying the jumps'
/// mean and variance, so the diffusion's rate and volatility are taken as
/// constant. Terms are added until the last one's relative contribution to
/// every result falls below `relative_accuracy` (and at least until the
/// expected number of jumps). Value, delta, gamma, theta, vega, rho and
/// dividend rho are provided.
///
/// The defaults are C++'s: relative accuracy 1e-4, at most 100 terms.
#[derive(Debug, Clone)]
pub struct JumpDiffusionEngine {
    process: Arc<Merton76Process>,
    relative_accuracy: Real,
    max_iterations: Size,
}

impl JumpDiffusionEngine {
    /// Engine for `process` with C++'s defaults.
    pub const fn new(process: Arc<Merton76Process>) -> Self {
        Self {
            process,
            relative_accuracy: 1e-4,
            max_iterations: 100,
        }
    }

    /// Relative accuracy at which the series is truncated.
    #[must_use]
    pub const fn with_relative_accuracy(mut self, relative_accuracy: Real) -> Self {
        self.relative_accuracy = relative_accuracy;
        self
    }

    /// Maximum number of terms.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: Size) -> Self {
        self.max_iterations = max_iterations;
        self
    }
}

/// Greeks of one term (`None` read as 0).
fn greeks(results: &OptionResults) -> [Real; 6] {
    [
        results.delta.unwrap_or(0.0),
        results.gamma.unwrap_or(0.0),
        results.theta.unwrap_or(0.0),
        results.vega.unwrap_or(0.0),
        results.rho.unwrap_or(0.0),
        results.dividend_rho.unwrap_or(0.0),
    ]
}

/// `|term / total|`, against 1 when the total vanishes.
fn relative(term: Real, total: Real) -> Real {
    (term / if total.abs() > QL_EPSILON { total } else { 1.0 }).abs()
}

impl PricingEngine<VanillaOption> for JumpDiffusionEngine {
    type Results = OptionResults;

    #[expect(clippy::many_single_char_names, reason = "the C++ notation")]
    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let maturity = option.exercise().last_date()?;
        let rate_ref_date = process.risk_free_rate().reference_date();
        if maturity < rate_ref_date {
            return Ok(expired_results());
        }
        let vol_ts = process.black_volatility();
        let vol_dc = vol_ts.day_counter().clone();
        let t = vol_dc.year_fraction(vol_ts.reference_date(), maturity);
        let diffusion = |r_ts, v_ts| -> Result<Arc<GeneralizedBlackScholesProcess>> {
            Ok(Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
                Arc::clone(process.state_variable()),
                Arc::clone(process.dividend_yield()),
                r_ts,
                v_ts,
            )?))
        };
        if t <= 0.0 {
            // no time for jumps: the Black-Scholes value
            return AnalyticEuropeanEngine::new(Arc::new(GeneralizedBlackScholesProcess::new(
                Arc::clone(process.state_variable()),
                Arc::clone(process.dividend_yield()),
                Arc::clone(process.risk_free_rate()),
                Arc::clone(vol_ts),
            )))
            .calculate(option);
        }

        let jump_intensity = process.jump_intensity().value()?;
        let jump_square_vol = process.log_jump_volatility().value()?.powi(2);
        let mu_plus_half_square_vol = process.log_mean_jump().value()? + 0.5 * jump_square_vol;
        // mean jump size
        let k = mu_plus_half_square_vol.exp() - 1.0;
        let lambda = (k + 1.0) * jump_intensity;

        let variance = vol_ts.black_variance(maturity, option.payoff().strike(), false)?;
        let risk_free_rate = -process.risk_free_rate().discount(maturity, false)?.ln() / t;
        let poisson = PoissonDistribution::new(lambda * t)?;

        let mut value = 0.0;
        // delta, gamma, theta, vega, rho, dividend rho
        let mut sums = [0.0; 6];
        let mut last_contribution: Real = 1.0;
        let mut i: Size = 0;
        // Haug's arbitrary criterion is 11 terms
        while (last_contribution > self.relative_accuracy && i < self.max_iterations)
            || (i as Real) < (lambda * t).trunc()
        {
            let n = i as Real;
            // constant vol/rate assumption
            let v = ((variance + n * jump_square_vol) / t).sqrt();
            let r = risk_free_rate - jump_intensity * k + n * mu_plus_half_square_vol / t;
            let term_process = diffusion(
                Arc::new(FlatForward::continuous(rate_ref_date, r, vol_dc.clone())?),
                Arc::new(BlackConstantVol::new(
                    rate_ref_date,
                    vol_ts.calendar().clone(),
                    v,
                    vol_dc.clone(),
                )),
            )?;
            let base = AnalyticEuropeanEngine::new(term_process).calculate(option)?;
            let [delta, gamma, theta, vega, rho, dividend_rho] = greeks(&base);

            let weight = poisson.value(i as u64);
            value += weight * base.value;
            sums[0] += weight * delta;
            sums[1] += weight * gamma;
            sums[3] += weight * ((variance / t).sqrt() / v) * vega;
            // theta corrected for the term's time-dependent rate and volatility
            let theta_correction = vega * ((n * jump_square_vol) / (2.0 * v * t * t))
                + rho * n * mu_plus_half_square_vol / (t * t);
            sums[2] += weight * (theta + theta_correction + lambda * base.value);
            if i != 0 {
                sums[2] -= poisson.value(i as u64 - 1) * lambda * base.value;
            }
            sums[4] += weight * rho;
            sums[5] += weight * dividend_rho;

            last_contribution = [delta, gamma, theta, vega, rho, dividend_rho]
                .into_iter()
                .zip([sums[0], sums[1], sums[2], sums[3], sums[4], sums[5]])
                .map(|(term, total)| relative(term, total))
                .fold(relative(base.value, value), Real::max)
                * weight;
            i += 1;
        }
        if i >= self.max_iterations {
            return Err(QlError::NotConverged(format!(
                "{i} iterations have been not enough to reach the required {} accuracy. The \
                 {i}th addendum was {last_contribution} while the running sum was {value}",
                self.relative_accuracy
            )));
        }
        ql_require!(value.is_finite(), "jump-diffusion value is not finite");

        let [delta, gamma, theta, vega, rho, dividend_rho] = sums;
        Ok(OptionResults {
            delta: Some(delta),
            gamma: Some(gamma),
            theta: Some(theta),
            vega: Some(vega),
            rho: Some(rho),
            dividend_rho: Some(dividend_rho),
            ..OptionResults::from_value(value)
        })
    }
}
