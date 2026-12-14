//! Piecewise-constant variances of a single rate over the rate-time grid
//! (`ql/models/marketmodels/models/piecewiseconstantvariance.{hpp,cpp}` and
//! `piecewiseconstantabcdvariance.{hpp,cpp}`).

use std::fmt;

use rustingale_core::{Real, Result, Size, Time, Volatility, ql_require};
use rustingale_math::interpolations::AbcdFunction;

use super::utilities::check_increasing_times;

/// Variance of one rate accrued over each rate-time period
/// (`QuantLib::PiecewiseConstantVariance`).
///
/// Period `i` runs from `rate_times()[i - 1]` (or `0` for `i = 0`) to
/// `rate_times()[i]`.
pub trait PiecewiseConstantVariance: Send + Sync + fmt::Debug {
    /// Variance accrued in each period.
    fn variances(&self) -> &[Real];
    /// Volatility in each period.
    fn volatilities(&self) -> &[Volatility];
    /// The rate-time grid.
    fn rate_times(&self) -> &[Time];

    /// Variance accrued in period `i`.
    ///
    /// # Errors
    /// Returns an error if `i` is not a valid period.
    fn variance(&self, i: Size) -> Result<Real> {
        self.variances()
            .get(i)
            .copied()
            .ok_or_else(|| invalid_step(i))
    }

    /// Volatility in period `i`.
    ///
    /// # Errors
    /// Returns an error if `i` is not a valid period.
    fn volatility(&self, i: Size) -> Result<Volatility> {
        self.volatilities()
            .get(i)
            .copied()
            .ok_or_else(|| invalid_step(i))
    }

    /// Variance accrued up to the end of period `i`.
    ///
    /// # Errors
    /// Returns an error if `i` is not a valid period.
    fn total_variance(&self, i: Size) -> Result<Real> {
        ql_require!(i < self.variances().len(), "invalid step index");
        Ok(self.variances()[..=i].iter().sum())
    }

    /// Average volatility up to the end of period `i`.
    ///
    /// # Errors
    /// Returns an error if `i` is not a valid period.
    fn total_volatility(&self, i: Size) -> Result<Volatility> {
        Ok((self.total_variance(i)? / self.rate_times()[i]).sqrt())
    }
}

fn invalid_step(i: Size) -> rustingale_core::QlError {
    rustingale_core::QlError::InvalidArgument(format!("invalid step index {i}"))
}

/// Piecewise-constant variance of the rate resetting at `rate_times[reset_index]`
/// under an Abcd instantaneous volatility (`QuantLib::PiecewiseConstantAbcdVariance`).
///
/// Periods after the reset carry no variance.
#[derive(Debug, Clone)]
pub struct PiecewiseConstantAbcdVariance {
    variances: Vec<Real>,
    volatilities: Vec<Volatility>,
    rate_times: Vec<Time>,
    abcd: [Real; 4],
}

impl PiecewiseConstantAbcdVariance {
    /// Integrates the Abcd variance of the rate resetting at
    /// `rate_times[reset_index]` over each period up to the reset.
    ///
    /// # Errors
    /// Returns an error if `rate_times` has fewer than two increasing times,
    /// `reset_index` is not below `rate_times.len() - 1`, or the Abcd parameters are
    /// invalid.
    pub fn new(
        a: Real,
        b: Real,
        c: Real,
        d: Real,
        reset_index: Size,
        rate_times: Vec<Time>,
    ) -> Result<Self> {
        check_increasing_times(&rate_times)?;
        ql_require!(
            rate_times.len() > 1,
            "Rate times must contain at least two values"
        );
        let periods = rate_times.len() - 1;
        ql_require!(
            reset_index < periods,
            "resetIndex ({reset_index}) must be less than rateTimes.size()-1 ({periods})"
        );
        let abcd = AbcdFunction::new(a, b, c, d)?;
        let mut variances = vec![0.0; periods];
        let mut volatilities = vec![0.0; periods];
        for i in 0..=reset_index {
            let start = if i == 0 { 0.0 } else { rate_times[i - 1] };
            variances[i] = abcd.variance(start, rate_times[i], rate_times[reset_index])?;
            volatilities[i] = (variances[i] / (rate_times[i] - start)).sqrt();
        }
        Ok(Self {
            variances,
            volatilities,
            rate_times,
            abcd: [a, b, c, d],
        })
    }

    /// The Abcd parameters `[a, b, c, d]` (`getABCD`).
    pub fn abcd(&self) -> [Real; 4] {
        self.abcd
    }
}

impl PiecewiseConstantVariance for PiecewiseConstantAbcdVariance {
    fn variances(&self) -> &[Real] {
        &self.variances
    }
    fn volatilities(&self) -> &[Volatility] {
        &self.volatilities
    }
    fn rate_times(&self) -> &[Time] {
        &self.rate_times
    }
}
