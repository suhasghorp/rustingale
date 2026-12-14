//! Breeden–Litzenberger risk-neutral density calculator from a [`SmileSection`]
//! (`QuantLib::SmileSectionRNDCalculator`).

use crate::rnd::RiskNeutralDensityCalculator;
use rustingale_core::{
    OptionType, QL_EPSILON, QL_MAX_REAL, Real, Result, Size, Time, close_enough, ql_require,
};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::interpolations::{CubicInterpolation, MonotonicCubicNaturalSpline};
use rustingale_termstructures::volatility::SmileSection;
use std::sync::{Arc, OnceLock};

fn tail_probability(
    smile: &dyn SmileSection,
    strike: Real,
    option_type: OptionType,
) -> Result<Real> {
    let relative_gap = 2.0e-6;
    let gap = strike.abs().max(QL_EPSILON) * relative_gap;
    Ok(smile
        .digital_option_price(strike, option_type, 1.0, gap)?
        .clamp(0.0, 1.0))
}

fn normal_quantile_at(smile: &dyn SmileSection, forward: Real, x: Real) -> Option<Real> {
    let strike = forward * x.exp();
    if !strike.is_finite() || strike <= 0.0 {
        return None;
    }
    let p = if x <= 0.0 {
        tail_probability(smile, strike, OptionType::Put).ok()?
    } else {
        tail_probability(smile, strike, OptionType::Call).ok()?
    };
    if p <= 0.0 || p >= 1.0 {
        return None;
    }
    let inv_phi = InverseCumulativeNormal::standard().value(p);
    let z = if x <= 0.0 { inv_phi } else { -inv_phi };
    z.is_finite().then_some(z)
}

#[derive(Clone, Debug)]
struct SmileCache {
    forward: Real,
    z_min: Real,
    z_max: Real,
    quantile_fn: CubicInterpolation,
}

/// Risk-neutral log-spot ($x = \ln S$) density calculator derived from a [`SmileSection`]
/// via the Breeden–Litzenberger identity (`QuantLib::SmileSectionRNDCalculator`).
#[derive(Clone)]
pub struct SmileSectionRndCalculator {
    smile: Arc<dyn SmileSection>,
    n_strikes: Size,
    n_std: Real,
    cache: OnceLock<SmileCache>,
}

impl std::fmt::Debug for SmileSectionRndCalculator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmileSectionRndCalculator")
            .field("n_strikes", &self.n_strikes)
            .field("n_std", &self.n_std)
            .finish_non_exhaustive()
    }
}

impl SmileSectionRndCalculator {
    /// Creates a `SmileSectionRndCalculator` with QuantLib's defaults (`n_strikes = 200`, `n_std = 8.0`).
    pub fn new(smile: Arc<dyn SmileSection>) -> Result<Self> {
        Self::with_params(smile, 200, 8.0)
    }

    /// Creates a `SmileSectionRndCalculator` with explicit `n_strikes >= 4` and `n_std > 0.0`.
    pub fn with_params(smile: Arc<dyn SmileSection>, n_strikes: Size, n_std: Real) -> Result<Self> {
        ql_require!(
            n_strikes >= 4,
            "at least 4 strikes required, got {n_strikes}"
        );
        ql_require!(n_std > 0.0, "n_std must be positive, got {n_std}");
        Ok(Self {
            smile,
            n_strikes,
            n_std,
            cache: OnceLock::new(),
        })
    }

    /// Returns the underlying smile section.
    #[must_use]
    pub fn smile(&self) -> &Arc<dyn SmileSection> {
        &self.smile
    }

    /// Probability density at log-spot `x = ln(S)` for the smile's own exercise time.
    pub fn pdf_at_exercise(&self, x: Real) -> Result<Real> {
        self.pdf(x, self.smile.exercise_time())
    }

    /// Cumulative distribution at log-spot `x = ln(S)` for the smile's own exercise time.
    pub fn cdf_at_exercise(&self, x: Real) -> Result<Real> {
        self.cdf(x, self.smile.exercise_time())
    }

    /// Quantile `x = ln(S)` for probability `p` at the smile's own exercise time.
    pub fn invcdf_at_exercise(&self, p: Real) -> Result<Real> {
        self.invcdf(p, self.smile.exercise_time())
    }

    fn check_time(&self, t: Time) -> Result<()> {
        let t_ref = self.smile.exercise_time();
        ql_require!(
            close_enough(t, t_ref),
            "SmileSectionRndCalculator: requested t={t} does not match smile exercise time {t_ref}"
        );
        Ok(())
    }

    fn get_cache(&self) -> Result<&SmileCache> {
        if let Some(c) = self.cache.get() {
            return Ok(c);
        }
        let built = self.build_cache()?;
        let _ = self.cache.set(built);
        Ok(self.cache.get().expect("SmileCache initialized"))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs spline-interpolated density/CDF/quantile grid with exponential wings"
    )]
    fn build_cache(&self) -> Result<SmileCache> {
        let forward = self.smile.atm_level().ok_or_else(|| {
            rustingale_core::QlError::MissingData(
                "SmileSectionRndCalculator: smile.atm_level() returned None".into(),
            )
        })?;
        let t_exp = self.smile.exercise_time();
        let log_std = self.smile.volatility(forward)? * t_exp.sqrt();
        ql_require!(
            log_std > 0.0,
            "SmileSectionRndCalculator: non-positive ATM volatility*sqrt(T) {log_std}"
        );

        let z_atm = normal_quantile_at(self.smile.as_ref(), forward, 0.0).ok_or_else(|| {
            rustingale_core::QlError::InvalidOperation(
                "SmileSectionRndCalculator: could not determine quantile at the forward".into(),
            )
        })?;

        let first_step = 0.5 * log_std;
        let max_steps: Size = 200;
        let x_tol = 1.0e-12;

        let edge = |target: Real| -> Result<Real> {
            let mut x = 0.0;
            let mut step = first_step;
            let direction = if target > z_atm { 1.0 } else { -1.0 };
            for _ in 0..max_steps {
                let trial = x + direction * step;
                let Some(trial_z) = normal_quantile_at(self.smile.as_ref(), forward, trial) else {
                    step *= 0.5;
                    if step < x_tol {
                        break;
                    }
                    continue;
                };

                let bracketed = if direction > 0.0 {
                    trial_z >= target
                } else {
                    trial_z <= target
                };
                if bracketed {
                    let mut x_lo = x.min(trial);
                    let mut x_hi = x.max(trial);
                    while x_hi - x_lo > x_tol {
                        let x_mid = f64::midpoint(x_lo, x_hi);
                        if x_mid <= x_lo || x_mid >= x_hi {
                            break;
                        }
                        let z_mid = normal_quantile_at(self.smile.as_ref(), forward, x_mid)
                            .ok_or_else(|| {
                                rustingale_core::QlError::InvalidOperation(
                                    "SmileSectionRndCalculator: could not refine a tail quantile"
                                        .into(),
                                )
                            })?;
                        if z_mid < target {
                            x_lo = x_mid;
                        } else {
                            x_hi = x_mid;
                        }
                    }
                    return Ok(f64::midpoint(x_lo, x_hi));
                }
                x = trial;
                step *= 2.0;
            }
            Ok(x)
        };

        let x_max = edge(self.n_std)?;
        let x_min = edge(-self.n_std)?;
        ql_require!(
            x_max > x_min,
            "SmileSectionRndCalculator: could not bracket the quantile range"
        );

        let linspace = |lo: Real, hi: Real, n: Size| -> Vec<Real> {
            (0..n)
                .map(|i| lo + (hi - lo) * (i as Real) / ((n - 1) as Real))
                .collect()
        };

        let sample = |xs: &[Real]| -> (Vec<Real>, Vec<Real>) {
            let dedup_tol = 1.0e-12;
            let mut z_out = Vec::with_capacity(xs.len());
            let mut x_out = Vec::with_capacity(xs.len());
            let mut last_z = -QL_MAX_REAL;
            for &x in xs {
                if let Some(z) = normal_quantile_at(self.smile.as_ref(), forward, x)
                    && z > last_z + dedup_tol
                {
                    z_out.push(z);
                    x_out.push(x);
                    last_z = z;
                }
            }
            (z_out, x_out)
        };

        let n_coarse = 100.min(self.n_strikes);
        let (z_coarse, x_coarse) = sample(&linspace(x_min, x_max, n_coarse));
        ql_require!(
            z_coarse.len() >= 4,
            "SmileSectionRndCalculator: too few usable quantile points ({}) in locating pass",
            z_coarse.len()
        );
        let coarse_z_min = z_coarse[0];
        let coarse_z_max = z_coarse[z_coarse.len() - 1];
        let coarse = MonotonicCubicNaturalSpline::new(z_coarse, x_coarse)?;
        let mut targets = linspace(coarse_z_min, coarse_z_max, self.n_strikes);
        for t in &mut targets {
            *t = coarse.value(*t)?;
        }

        let (z, log_moneyness) = sample(&targets);
        ql_require!(
            z.len() >= 4,
            "SmileSectionRndCalculator: too few usable quantile points ({}) after deduplication",
            z.len()
        );
        let z_min = z[0];
        let z_max = z[z.len() - 1];
        let quantile_fn = MonotonicCubicNaturalSpline::new(z, log_moneyness)?;

        Ok(SmileCache {
            forward,
            z_min,
            z_max,
            quantile_fn,
        })
    }
}

impl RiskNeutralDensityCalculator for SmileSectionRndCalculator {
    fn pdf(&self, x: Real, t: Time) -> Result<Real> {
        self.check_time(t)?;
        let s = x.exp();
        Ok(s * self.smile.density(s, 1.0, 1.0e-5)?)
    }

    fn cdf(&self, x: Real, t: Time) -> Result<Real> {
        self.check_time(t)?;
        let k = x.exp();
        if let Some(atm) = self.smile.atm_level()
            && k <= atm
        {
            return tail_probability(self.smile.as_ref(), k, OptionType::Put);
        }
        Ok(1.0 - tail_probability(self.smile.as_ref(), k, OptionType::Call)?)
    }

    fn invcdf(&self, p: Real, t: Time) -> Result<Real> {
        self.check_time(t)?;
        let cache = self.get_cache()?;
        ql_require!(p > 0.0 && p < 1.0, "p must be in (0, 1), got {p}");
        let z = InverseCumulativeNormal::standard()
            .value(p)
            .clamp(cache.z_min, cache.z_max);
        Ok(cache.forward.ln() + cache.quantile_fn.value(z)?)
    }
}
