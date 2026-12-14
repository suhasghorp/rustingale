//! Statistical accumulators, risk measures, histograms, and discrepancy statistics
//! matching `ql/math/statistics/`.

pub mod convergence;
pub mod discrepancy;
pub mod gaussian;
pub mod general;
pub mod histogram;
pub mod incremental;
pub mod risk;
pub mod sequence;

use rustingale_core::{Real, Result, Size};

pub use convergence::{ConvergenceRule, ConvergenceStatistics, DoublingConvergenceSteps};
pub use discrepancy::DiscrepancyStatistics;
pub use gaussian::{GaussianStatistics, GenericGaussianStatistics, StatsHolder};
pub use general::GeneralStatistics;
pub use histogram::{Histogram, HistogramAlgorithm};
pub use incremental::IncrementalStatistics;
pub use risk::{GenericRiskStatistics, RiskStatistics};
pub use sequence::{GenericSequenceStatistics, SequenceStatistics, SequenceStatisticsInc};

/// Default statistics tool (`QuantLib::Statistics`).
pub type Statistics = RiskStatistics;

/// Weighted sample (`QuantLib::Sample<T>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sample<T> {
    /// Sample value.
    pub value: T,
    /// Sample weight.
    pub weight: Real,
}

impl<T> Sample<T> {
    /// Creates a new weighted sample.
    pub const fn new(value: T, weight: Real) -> Self {
        Self { value, weight }
    }
}

/// Minimal interface providing mean and standard deviation, required by
/// [`GenericGaussianStatistics`].
pub trait MeanAndStdDev {
    /// Sample mean.
    fn mean(&self) -> Result<Real>;

    /// Sample standard deviation.
    fn standard_deviation(&self) -> Result<Real>;
}

/// Common interface for univariate sample accumulators (`GeneralStatistics`,
/// `IncrementalStatistics`, and decorators).
pub trait UnivariateStatistics: MeanAndStdDev + Default + Clone {
    /// Number of samples collected.
    fn samples(&self) -> Size;

    /// Sum of sample weights.
    fn weight_sum(&self) -> Real;

    /// Sample variance.
    fn variance(&self) -> Result<Real>;

    /// Standard error estimate of the mean (`sigma / sqrt(N)`).
    fn error_estimate(&self) -> Result<Real> {
        let n = self.samples();
        Ok((self.variance()? / (n as Real)).sqrt())
    }

    /// Sample skewness.
    fn skewness(&self) -> Result<Real>;

    /// Sample excess kurtosis.
    fn kurtosis(&self) -> Result<Real>;

    /// Minimum sample value.
    fn min(&self) -> Result<Real>;

    /// Maximum sample value.
    fn max(&self) -> Result<Real>;

    /// Adds a datum with weight `1.0`.
    fn add(&mut self, value: Real) {
        self.add_weighted(value, 1.0)
            .expect("unit weight 1.0 is non-negative");
    }

    /// Adds a datum with a non-negative `weight`.
    fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()>;

    /// Adds a sequence of unweighted data (weight `1.0`).
    fn add_sequence(&mut self, data: &[Real]) {
        for &v in data {
            self.add(v);
        }
    }

    /// Adds a sequence of weighted data.
    fn add_weighted_sequence(&mut self, data: &[Real], weights: &[Real]) -> Result<()> {
        if data.len() != weights.len() {
            return Err(rustingale_core::QlError::InvalidArgument(format!(
                "data length ({}) does not match weights length ({})",
                data.len(),
                weights.len()
            )));
        }
        for (&v, &w) in data.iter().zip(weights.iter()) {
            self.add_weighted(v, w)?;
        }
        Ok(())
    }

    /// Resets the accumulator to an empty state.
    fn reset(&mut self);
}

/// Statistics accumulators that store the empirical distribution and support
/// conditional expectations and empirical percentiles.
pub trait ExpectationStatistics: UnivariateStatistics {
    /// Conditional expectation `E[f(x) | in_range(x)]` and count of matching samples.
    fn expectation_value<F, P>(&self, f: F, in_range: P) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
        P: Fn(Real) -> bool;

    /// Unconditional expectation `E[f(x)]` and sample count.
    fn expectation_value_all<F>(&self, f: F) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
    {
        self.expectation_value(f, |_| true)
    }

    /// Empirical `y`-th percentile for `y` in `(0, 1]`.
    fn percentile(&self, y: Real) -> Result<Real>;

    /// Empirical `y`-th top percentile for `y` in `(0, 1]`.
    fn top_percentile(&self, y: Real) -> Result<Real>;
}

/// Statistics accumulators supporting downside variance and downside deviation.
pub trait DownsideStatistics {
    /// Downside variance (below `0.0`).
    fn downside_variance(&self) -> Result<Real>;

    /// Downside deviation (square root of downside variance).
    fn downside_deviation(&self) -> Result<Real> {
        Ok(self.downside_variance()?.sqrt())
    }
}

/// Statistics accumulators supporting Gaussian-assumption risk measures.
pub trait GaussianRiskMeasures {
    /// Gaussian-assumption `y`-th percentile.
    fn gaussian_percentile(&self, y: Real) -> Result<Real>;

    /// Gaussian-assumption `y`-th top percentile.
    fn gaussian_top_percentile(&self, y: Real) -> Result<Real>;

    /// Gaussian-assumption potential upside at `percentile` in `[0.9, 1.0)`.
    fn gaussian_potential_upside(&self, percentile: Real) -> Result<Real>;

    /// Gaussian-assumption value-at-risk at `percentile` in `[0.9, 1.0)`.
    fn gaussian_value_at_risk(&self, percentile: Real) -> Result<Real>;

    /// Gaussian-assumption expected shortfall at `percentile` in `[0.9, 1.0)`.
    fn gaussian_expected_shortfall(&self, percentile: Real) -> Result<Real>;

    /// Gaussian-assumption shortfall probability below `target`.
    fn gaussian_shortfall(&self, target: Real) -> Result<Real>;

    /// Gaussian-assumption average shortfall below `target`.
    fn gaussian_average_shortfall(&self, target: Real) -> Result<Real>;

    /// Gaussian-assumption regret below `target`.
    fn gaussian_regret(&self, target: Real) -> Result<Real>;

    /// Gaussian-assumption downside variance.
    fn gaussian_downside_variance(&self) -> Result<Real>;

    /// Gaussian-assumption downside deviation.
    fn gaussian_downside_deviation(&self) -> Result<Real>;
}

/// Statistics accumulators supporting empirical risk measures.
pub trait EmpiricalRiskMeasures {
    /// Semi-variance (below the mean).
    fn semi_variance(&self) -> Result<Real>;

    /// Semi-deviation (square root of semi-variance).
    fn semi_deviation(&self) -> Result<Real>;

    /// Empirical regret below `target`.
    fn regret(&self, target: Real) -> Result<Real>;

    /// Empirical potential upside at `percentile` in `[0.9, 1.0)`.
    fn potential_upside(&self, percentile: Real) -> Result<Real>;

    /// Empirical value-at-risk at `percentile` in `[0.9, 1.0)`.
    fn value_at_risk(&self, percentile: Real) -> Result<Real>;

    /// Empirical expected shortfall at `percentile` in `[0.9, 1.0)`.
    fn expected_shortfall(&self, percentile: Real) -> Result<Real>;

    /// Empirical shortfall probability below `target`.
    fn shortfall(&self, target: Real) -> Result<Real>;

    /// Empirical average shortfall below `target`.
    fn average_shortfall(&self, target: Real) -> Result<Real>;
}
