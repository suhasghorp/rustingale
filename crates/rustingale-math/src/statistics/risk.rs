//! Empirical-distribution risk statistics matching
//! `ql/math/statistics/riskstatistics.hpp`.

use crate::statistics::{
    DownsideStatistics, EmpiricalRiskMeasures, ExpectationStatistics, GaussianRiskMeasures,
    GaussianStatistics, MeanAndStdDev, UnivariateStatistics,
};
use rustingale_core::{QlError, Real, Result, Size};
use std::ops::{Deref, DerefMut};

/// Empirical-distribution risk statistics decorator (`QuantLib::GenericRiskStatistics<S>`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GenericRiskStatistics<S> {
    inner: S,
}

/// Default empirical risk statistics tool (`QuantLib::RiskStatistics`).
pub type RiskStatistics = GenericRiskStatistics<GaussianStatistics>;

impl<S> GenericRiskStatistics<S> {
    /// Creates a new `GenericRiskStatistics` wrapping a default inner statistics object.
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

impl<S> Deref for GenericRiskStatistics<S> {
    type Target = S;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<S> DerefMut for GenericRiskStatistics<S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<S: ExpectationStatistics> GenericRiskStatistics<S> {
    /// Semi-variance (variance of observations below the mean).
    pub fn semi_variance(&self) -> Result<Real> {
        let m = self.inner.mean()?;
        self.regret(m)
    }

    /// Semi-deviation (square root of semi-variance).
    pub fn semi_deviation(&self) -> Result<Real> {
        Ok(self.semi_variance()?.sqrt())
    }

    /// Downside variance (variance of observations below `0.0`).
    pub fn downside_variance(&self) -> Result<Real> {
        self.regret(0.0)
    }

    /// Downside deviation (square root of downside variance).
    pub fn downside_deviation(&self) -> Result<Real> {
        Ok(self.downside_variance()?.sqrt())
    }

    /// Variance of observations below `target`:
    /// `(N / (N - 1)) * E[(x - target)^2 | x < target]`.
    pub fn regret(&self, target: Real) -> Result<Real> {
        let (x, n) = self.inner.expectation_value(
            |xi| {
                let d = xi - target;
                d * d
            },
            |xi| xi < target,
        );
        if n <= 1 {
            return Err(QlError::InvalidOperation(
                "samples under target <= 1, insufficient".into(),
            ));
        }
        let nf = n as Real;
        Ok((nf / (nf - 1.0)) * x.expect("n > 1 guarantees non-empty expectation"))
    }

    /// Potential upside at `centile` in `[0.9, 1.0)`.
    pub fn potential_upside(&self, centile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&centile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({centile}) out of range [0.9, 1.0)"
            )));
        }
        Ok(self.inner.percentile(centile)?.max(0.0))
    }

    /// Empirical value-at-risk at `centile` in `[0.9, 1.0)`.
    pub fn value_at_risk(&self, centile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&centile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({centile}) out of range [0.9, 1.0)"
            )));
        }
        Ok(-self.inner.percentile(1.0 - centile)?.min(0.0))
    }

    /// Empirical expected shortfall (CVaR) at `centile` in `[0.9, 1.0)`.
    pub fn expected_shortfall(&self, centile: Real) -> Result<Real> {
        if !(0.9..1.0).contains(&centile) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({centile}) out of range [0.9, 1.0)"
            )));
        }
        if self.inner.samples() == 0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        let target = -self.value_at_risk(centile)?;
        let (x, n) = self.inner.expectation_value(|xi| xi, |xi| xi < target);
        if n == 0 {
            return Err(QlError::InvalidOperation("no data below the target".into()));
        }
        Ok(-x.expect("n != 0 guarantees non-empty expectation").min(0.0))
    }

    /// Empirical probability of missing `target` (`P(x < target)`).
    pub fn shortfall(&self, target: Real) -> Result<Real> {
        if self.inner.samples() == 0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        Ok(self
            .inner
            .expectation_value_all(|x| if x < target { 1.0 } else { 0.0 })
            .0
            .expect("samples > 0 checked above"))
    }

    /// Empirical average shortfall `E[target - x | x < target]`.
    pub fn average_shortfall(&self, target: Real) -> Result<Real> {
        let (x, n) = self
            .inner
            .expectation_value(|xi| target - xi, |xi| xi < target);
        if n == 0 {
            return Err(QlError::InvalidOperation("no data below the target".into()));
        }
        Ok(x.expect("n != 0 guarantees non-empty expectation"))
    }
}

impl<S: MeanAndStdDev> MeanAndStdDev for GenericRiskStatistics<S> {
    fn mean(&self) -> Result<Real> {
        self.inner.mean()
    }

    fn standard_deviation(&self) -> Result<Real> {
        self.inner.standard_deviation()
    }
}

impl<S: UnivariateStatistics> UnivariateStatistics for GenericRiskStatistics<S> {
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

impl<S: ExpectationStatistics> ExpectationStatistics for GenericRiskStatistics<S> {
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

impl<S: ExpectationStatistics> DownsideStatistics for GenericRiskStatistics<S> {
    fn downside_variance(&self) -> Result<Real> {
        Self::downside_variance(self)
    }
}

impl<S: GaussianRiskMeasures> GaussianRiskMeasures for GenericRiskStatistics<S> {
    fn gaussian_percentile(&self, y: Real) -> Result<Real> {
        self.inner.gaussian_percentile(y)
    }

    fn gaussian_top_percentile(&self, y: Real) -> Result<Real> {
        self.inner.gaussian_top_percentile(y)
    }

    fn gaussian_potential_upside(&self, percentile: Real) -> Result<Real> {
        self.inner.gaussian_potential_upside(percentile)
    }

    fn gaussian_value_at_risk(&self, percentile: Real) -> Result<Real> {
        self.inner.gaussian_value_at_risk(percentile)
    }

    fn gaussian_expected_shortfall(&self, percentile: Real) -> Result<Real> {
        self.inner.gaussian_expected_shortfall(percentile)
    }

    fn gaussian_shortfall(&self, target: Real) -> Result<Real> {
        self.inner.gaussian_shortfall(target)
    }

    fn gaussian_average_shortfall(&self, target: Real) -> Result<Real> {
        self.inner.gaussian_average_shortfall(target)
    }

    fn gaussian_regret(&self, target: Real) -> Result<Real> {
        self.inner.gaussian_regret(target)
    }

    fn gaussian_downside_variance(&self) -> Result<Real> {
        self.inner.gaussian_downside_variance()
    }

    fn gaussian_downside_deviation(&self) -> Result<Real> {
        self.inner.gaussian_downside_deviation()
    }
}

impl<S: ExpectationStatistics> EmpiricalRiskMeasures for GenericRiskStatistics<S> {
    fn semi_variance(&self) -> Result<Real> {
        Self::semi_variance(self)
    }

    fn semi_deviation(&self) -> Result<Real> {
        Self::semi_deviation(self)
    }

    fn regret(&self, target: Real) -> Result<Real> {
        Self::regret(self, target)
    }

    fn potential_upside(&self, percentile: Real) -> Result<Real> {
        Self::potential_upside(self, percentile)
    }

    fn value_at_risk(&self, percentile: Real) -> Result<Real> {
        Self::value_at_risk(self, percentile)
    }

    fn expected_shortfall(&self, percentile: Real) -> Result<Real> {
        Self::expected_shortfall(self, percentile)
    }

    fn shortfall(&self, target: Real) -> Result<Real> {
        Self::shortfall(self, target)
    }

    fn average_shortfall(&self, target: Real) -> Result<Real> {
        Self::average_shortfall(self, target)
    }
}
