//! Black–Scholes–Merton and Generalized BSM risk-neutral density calculators
//! (`QuantLib::BSMRNDCalculator`, `QuantLib::GBSMRNDCalculator`).

use crate::processes::GeneralizedBlackScholesProcess;
use crate::rnd::RiskNeutralDensityCalculator;
use rustingale_core::{OptionType, Real, Result, Time, ql_require};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal, NormalDistribution,
};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::{black_formula_cash_itm_probability, black_formula_vol_derivative};
use std::sync::Arc;

/// Risk-neutral log-spot density calculator for the Black–Scholes–Merton model
/// with constant/strike-independent volatility (`QuantLib::BSMRNDCalculator`).
///
/// Operates in log-spot space $x = \ln(S)$.
#[derive(Clone, Debug)]
pub struct BsmRndCalculator {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl BsmRndCalculator {
    /// Creates a `BsmRndCalculator` backed by `process`.
    #[must_use]
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// Returns the underlying process.
    #[must_use]
    pub fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }

    fn distribution_params(&self, x: Real, t: Time) -> Result<(Real, Real)> {
        let std_dev = self
            .process
            .black_volatility()
            .black_vol_time(t, x.exp(), true)?
            * t.sqrt();
        let x0 = self.process.x0();
        ql_require!(x0 > 0.0, "positive underlying expected (got {x0})");
        let dq = self.process.dividend_yield().discount_time(t, true)?;
        let dr = self.process.risk_free_rate().discount_time(t, true)?;
        let mean = x0.ln() - 0.5 * std_dev * std_dev + (dq / dr).ln();
        Ok((mean, std_dev))
    }
}

impl RiskNeutralDensityCalculator for BsmRndCalculator {
    fn pdf(&self, x: Real, t: Time) -> Result<Real> {
        let (mean, std_dev) = self.distribution_params(x, t)?;
        Ok(NormalDistribution::new(mean, std_dev)?.value(x))
    }

    fn cdf(&self, x: Real, t: Time) -> Result<Real> {
        let (mean, std_dev) = self.distribution_params(x, t)?;
        Ok(CumulativeNormalDistribution::new(mean, std_dev)?.value(x))
    }

    fn invcdf(&self, q: Real, t: Time) -> Result<Real> {
        let (mean, std_dev) = self.distribution_params(self.process.x0().ln(), t)?;
        let z = InverseCumulativeNormal::standard().value(q);
        Ok(mean + std_dev * z)
    }
}

/// Risk-neutral density calculator in spot/strike space $K = S_T$ for the
/// Black–Scholes–Merton model with skew-dependent volatility (`QuantLib::GBSMRNDCalculator`).
///
/// Unlike [`BsmRndCalculator`] (which uses $x = \ln S$), [`GbsmRndCalculator`]
/// uses linear spot/strike $k = S$.
#[derive(Clone, Debug)]
pub struct GbsmRndCalculator {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl GbsmRndCalculator {
    /// Creates a `GbsmRndCalculator` backed by `process`.
    #[must_use]
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// Returns the underlying process.
    #[must_use]
    pub fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

impl RiskNeutralDensityCalculator for GbsmRndCalculator {
    fn pdf(&self, k: Real, t: Time) -> Result<Real> {
        let dk = 1.0e-3 * k;
        Ok((self.cdf(k + dk, t)? - self.cdf(k - dk, t)?) / (2.0 * dk))
    }

    fn cdf(&self, k: Real, t: Time) -> Result<Real> {
        let vol_ts = self.process.black_volatility();
        let dk = 1.0e-3 * k;
        let dvol_dk = (vol_ts.black_vol_time(t, k + dk, true)?
            - vol_ts.black_vol_time(t, k - dk, true)?)
            / (2.0 * dk);

        let dr = self.process.risk_free_rate().discount_time(t, true)?;
        let dq = self.process.dividend_yield().discount_time(t, true)?;
        let x0 = self.process.x0();
        let forward = x0 * dq / dr;
        let std_dev = vol_ts.black_variance_time(t, k, true)?.sqrt();
        let vega_undiscounted = black_formula_vol_derivative(k, forward, std_dev, t, 1.0, 0.0)?;

        if forward <= k {
            let cash_itm =
                black_formula_cash_itm_probability(OptionType::Call, k, forward, std_dev, 0.0)?;
            Ok(1.0 - cash_itm + vega_undiscounted * dvol_dk)
        } else {
            let cash_itm =
                black_formula_cash_itm_probability(OptionType::Put, k, forward, std_dev, 0.0)?;
            Ok(cash_itm + vega_undiscounted * dvol_dk)
        }
    }

    fn invcdf(&self, q: Real, t: Time) -> Result<Real> {
        let dr = self.process.risk_free_rate().discount_time(t, true)?;
        let dq = self.process.dividend_yield().discount_time(t, true)?;
        let fwd = self.process.x0() / dr * dq;
        let atm_std_dev = self
            .process
            .black_volatility()
            .black_variance_time(t, fwd, true)?
            .sqrt();
        let atm_x = InverseCumulativeNormal::standard().value(q);
        let guess = fwd * (atm_std_dev * atm_x).exp();

        let mut lower = guess;
        while guess / lower < 65_535.0 && self.cdf(lower, t)? > q {
            lower *= 0.5;
        }
        let mut upper = guess;
        while upper / guess < 65_535.0 && self.cdf(upper, t)? < q {
            upper *= 2.0;
        }
        ql_require!(
            guess / lower < 65_535.0 && upper / guess < 65_535.0,
            "could not find a start interval ({lower}, {upper}) -> ({}, {})",
            self.cdf(lower, t)?,
            self.cdf(upper, t)?
        );

        Brent::new().solve_with_bracket(
            |k| self.cdf(k, t).unwrap_or(Real::NAN) - q,
            1.0e-10,
            f64::midpoint(lower, upper),
            lower,
            upper,
        )
    }
}
