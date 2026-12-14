//! Gaussian-assumption risk statistics matching
//! `ql/math/statistics/gaussianstatistics.hpp`.

use crate::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal, NormalDistribution,
};
use crate::statistics::{
    DownsideStatistics, ExpectationStatistics, GaussianRiskMeasures, GeneralStatistics,
    MeanAndStdDev, UnivariateStatistics,
};
use rustingale_core::{QlError, Real, Result, Size};
use std::ops::{Deref, DerefMut};

/// Helper struct holding precomputed mean and standard deviation (`QuantLib::StatsHolder`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StatsHolder {
    mean: Real,
    standard_deviation: Real,
}

impl StatsHolder {
    /// Creates a `StatsHolder` with the given `mean` and `standard_deviation`.
    pub const fn new(mean: Real, standard_deviation: Real) -> Self {
        Self {
            mean,
            standard_deviation,
        }
    }

    /// Precomputed mean.
    pub const fn mean(&self) -> Real {
        self.mean
    }

    /// Precomputed standard deviation.
    pub const fn standard_deviation(&self) -> Real {
        self.standard_deviation
    }
}

impl MeanAndStdDev for StatsHolder {
    fn mean(&self) -> Result<Real> {
        Ok(self.mean)
    }

    fn standard_deviation(&self) -> Result<Real> {
        Ok(self.standard_deviation)
    }
}

/// Statistics decorator adding Gaussian-assumption risk measures
/// (`QuantLib::GenericGaussianStatistics<Stat>`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GenericGaussianStatistics<S> {
    inner: S,
}

/// Default Gaussian statistics accumulator (`QuantLib::GaussianStatistics`).
pub type GaussianStatistics = GenericGaussianStatistics<GeneralStatistics>;

impl<S> GenericGaussianStatistics<S> {
    /// Creates a new `GenericGaussianStatistics` wrapping a default inner statistics object.
    pub fn new() -> Self
    where
        S: Default,
    {
        Self {
            inner: S::default(),
        }
    }

    /// Wraps an existing statistics object `inner`.
    pub const fn from_stats(inner: S) -> Self {
        Self { inner }
    }

    /// Returns a reference to the wrapped statistics object.
    pub const fn inner(&self) -> &S {
        &self.inner
    }

    /// Returns a mutable reference to the wrapped statistics object.
    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }
}

impl<S> Deref for GenericGaussianStatistics<S> {
    type Target = S;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<S> DerefMut for GenericGaussianStatistics<S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<S: MeanAndStdDev> GenericGaussianStatistics<S> {
    /// Gaussian-assumption downside variance (regret below `0.0`).
    pub fn gaussian_downside_variance(&self) -> Result<Real> {
        self.gaussian_regret(0.0)
    }

    /// Gaussian-assumption downside deviation.
    pub fn gaussian_downside_deviation(&self) -> Result<Real> {
        Ok(self.gaussian_downside_variance()?.sqrt())
    }

    /// Gaussian-assumption regret below `target`.
    pub fn gaussian_regret(&self, target: Real) -> Result<Real> {
        let m = self.inner.mean()?;
        let std = self.inner.standard_deviation()?;
        let variance = std * std;
        let g_integral = CumulativeNormalDistribution::new(m, std)?;
        let g = NormalDistribution::new(m, std)?;
        let first_term = variance + m * m - 2.0 * target * m + target * target;
        let alfa = g_integral.value(target);
        let second_term = m - target;
        let beta = variance * g.value(target);
        let result = alfa * first_term - beta * second_term;
        Ok(result / alfa)
    }

    /// Gaussian-assumption `percentile`-th percentile for `percentile` in `(0.0, 1.0)`.
    pub fn gaussian_percentile(&self, percentile: Real) -> Result<Real> {
        if percentile <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percentile}) must be > 0.0"
            )));
        }
        if percentile >= 1.0 {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percentile}) must be < 1.0"
            )));
        }
        let g_inv =
            InverseCumulativeNormal::new(self.inner.mean()?, self.inner.standard_deviation()?)?;
        Ok(g_inv.value(percentile))
    }

    /// Gaussian-assumption `percentile`-th top percentile for `percentile` in `(0.0, 1.0)`.
    pub fn gaussian_top_percentile(&self, percentile: Real) -> Result<Real> {
        self.gaussian_percentile(1.0 - percentile)
    }

    /// Gaussian-assumption potential upside at `percentile` in `[0.9, 1.0)`.
    pub fn gaussian_potential_upside(&self, percentile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&percentile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percentile}) out of range [0.9, 1)"
            )));
        }
        let result = self.gaussian_percentile(percentile)?;
        Ok(result.max(0.0))
    }

    /// Gaussian-assumption value-at-risk at `percentile` in `[0.9, 1.0)`.
    pub fn gaussian_value_at_risk(&self, percentile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&percentile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percentile}) out of range [0.9, 1)"
            )));
        }
        let result = self.gaussian_percentile(1.0 - percentile)?;
        Ok(-result.min(0.0))
    }

    /// Gaussian-assumption expected shortfall (CVaR) at `percentile` in `[0.9, 1.0)`.
    pub fn gaussian_expected_shortfall(&self, percentile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&percentile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percentile}) out of range [0.9, 1)"
            )));
        }
        let m = self.inner.mean()?;
        let std = self.inner.standard_deviation()?;
        let g_inv = InverseCumulativeNormal::new(m, std)?;
        let var = g_inv.value(1.0 - percentile);
        let g = NormalDistribution::new(m, std)?;
        let result = m - std * std * g.value(var) / (1.0 - percentile);
        Ok(-result.min(0.0))
    }

    /// Gaussian-assumption shortfall probability below `target`.
    pub fn gaussian_shortfall(&self, target: Real) -> Result<Real> {
        let g_integral = CumulativeNormalDistribution::new(
            self.inner.mean()?,
            self.inner.standard_deviation()?,
        )?;
        Ok(g_integral.value(target))
    }

    /// Gaussian-assumption average shortfall below `target`.
    pub fn gaussian_average_shortfall(&self, target: Real) -> Result<Real> {
        let m = self.inner.mean()?;
        let std = self.inner.standard_deviation()?;
        let g_integral = CumulativeNormalDistribution::new(m, std)?;
        let g = NormalDistribution::new(m, std)?;
        Ok((target - m) + std * std * g.value(target) / g_integral.value(target))
    }
}

impl<S: MeanAndStdDev> MeanAndStdDev for GenericGaussianStatistics<S> {
    fn mean(&self) -> Result<Real> {
        self.inner.mean()
    }

    fn standard_deviation(&self) -> Result<Real> {
        self.inner.standard_deviation()
    }
}

impl<S: UnivariateStatistics> UnivariateStatistics for GenericGaussianStatistics<S> {
    fn samples(&self) -> Size {
        self.inner.samples()
    }

    fn weight_sum(&self) -> Real {
        self.inner.weight_sum()
    }

    fn variance(&self) -> Result<Real> {
        self.inner.variance()
    }

    fn error_estimate(&self) -> Result<Real> {
        self.inner.error_estimate()
    }

    fn skewness(&self) -> Result<Real> {
        self.inner.skewness()
    }

    fn kurtosis(&self) -> Result<Real> {
        self.inner.kurtosis()
    }

    fn min(&self) -> Result<Real> {
        self.inner.min()
    }

    fn max(&self) -> Result<Real> {
        self.inner.max()
    }

    fn add(&mut self, value: Real) {
        self.inner.add(value);
    }

    fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()> {
        self.inner.add_weighted(value, weight)
    }

    fn add_sequence(&mut self, data: &[Real]) {
        self.inner.add_sequence(data);
    }

    fn add_weighted_sequence(&mut self, data: &[Real], weights: &[Real]) -> Result<()> {
        self.inner.add_weighted_sequence(data, weights)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

impl<S: ExpectationStatistics> ExpectationStatistics for GenericGaussianStatistics<S> {
    fn expectation_value<F, P>(&self, f: F, in_range: P) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
        P: Fn(Real) -> bool,
    {
        self.inner.expectation_value(f, in_range)
    }

    fn percentile(&self, y: Real) -> Result<Real> {
        self.inner.percentile(y)
    }

    fn top_percentile(&self, y: Real) -> Result<Real> {
        self.inner.top_percentile(y)
    }
}

impl<S: DownsideStatistics> DownsideStatistics for GenericGaussianStatistics<S> {
    fn downside_variance(&self) -> Result<Real> {
        self.inner.downside_variance()
    }
}

impl<S: MeanAndStdDev> GaussianRiskMeasures for GenericGaussianStatistics<S> {
    fn gaussian_percentile(&self, y: Real) -> Result<Real> {
        Self::gaussian_percentile(self, y)
    }

    fn gaussian_top_percentile(&self, y: Real) -> Result<Real> {
        Self::gaussian_top_percentile(self, y)
    }

    fn gaussian_potential_upside(&self, percentile: Real) -> Result<Real> {
        Self::gaussian_potential_upside(self, percentile)
    }

    fn gaussian_value_at_risk(&self, percentile: Real) -> Result<Real> {
        Self::gaussian_value_at_risk(self, percentile)
    }

    fn gaussian_expected_shortfall(&self, percentile: Real) -> Result<Real> {
        Self::gaussian_expected_shortfall(self, percentile)
    }

    fn gaussian_shortfall(&self, target: Real) -> Result<Real> {
        Self::gaussian_shortfall(self, target)
    }

    fn gaussian_average_shortfall(&self, target: Real) -> Result<Real> {
        Self::gaussian_average_shortfall(self, target)
    }

    fn gaussian_regret(&self, target: Real) -> Result<Real> {
        Self::gaussian_regret(self, target)
    }

    fn gaussian_downside_variance(&self) -> Result<Real> {
        Self::gaussian_downside_variance(self)
    }

    fn gaussian_downside_deviation(&self) -> Result<Real> {
        Self::gaussian_downside_deviation(self)
    }
}
