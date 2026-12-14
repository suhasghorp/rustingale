//! Multi-dimensional sequence statistics matching
//! `ql/math/statistics/sequencestatistics.hpp`.

use crate::matrix::Matrix;
use crate::statistics::{
    DownsideStatistics, EmpiricalRiskMeasures, ExpectationStatistics, GaussianRiskMeasures,
    IncrementalStatistics, Statistics, UnivariateStatistics,
};
use rustingale_core::{QlError, Real, Result, Size};

/// Multi-dimensional statistics accumulator (`QuantLib::GenericSequenceStatistics<S>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GenericSequenceStatistics<S> {
    dimension: Size,
    stats: Vec<S>,
    quadratic_sum: Matrix,
}

/// Default multi-dimensional statistics tool (`QuantLib::SequenceStatistics`).
pub type SequenceStatistics = GenericSequenceStatistics<Statistics>;

/// Incremental multi-dimensional statistics tool (`QuantLib::SequenceStatisticsInc`).
pub type SequenceStatisticsInc = GenericSequenceStatistics<IncrementalStatistics>;

impl<S: UnivariateStatistics> Default for GenericSequenceStatistics<S> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<S: UnivariateStatistics> GenericSequenceStatistics<S> {
    /// Creates a new `GenericSequenceStatistics` for `dimension`-dimensional vectors.
    ///
    /// If `dimension == 0`, the dimension is inferred on the first `add` call.
    pub fn new(dimension: Size) -> Self {
        let mut s = Self {
            dimension: 0,
            stats: Vec::new(),
            quadratic_sum: Matrix::zeros(0, 0),
        };
        s.reset(dimension);
        s
    }

    /// Dimensionality of the accumulated sample vectors.
    pub const fn size(&self) -> Size {
        self.dimension
    }

    /// Direct access to per-dimension statistics accumulators.
    pub fn component_stats(&self) -> &[S] {
        &self.stats
    }

    /// Number of samples collected.
    pub fn samples(&self) -> Size {
        self.stats.first().map_or(0, UnivariateStatistics::samples)
    }

    /// Sum of sample weights.
    pub fn weight_sum(&self) -> Real {
        self.stats
            .first()
            .map_or(0.0, UnivariateStatistics::weight_sum)
    }

    /// Resets the accumulator; if `dimension > 0`, resizes or clears to that dimension.
    pub fn reset(&mut self, dimension: Size) {
        if dimension > 0 {
            if dimension == self.dimension {
                for st in &mut self.stats {
                    st.reset();
                }
            } else {
                self.dimension = dimension;
                self.stats = vec![S::default(); dimension];
            }
            self.quadratic_sum = Matrix::zeros(self.dimension, self.dimension);
        } else {
            self.dimension = 0;
            self.stats.clear();
            self.quadratic_sum = Matrix::zeros(0, 0);
        }
    }

    /// Adds a sample vector with weight `1.0`.
    pub fn add(&mut self, sample: &[Real]) -> Result<()> {
        self.add_weighted(sample, 1.0)
    }

    /// Adds a sample vector with a non-negative `weight`.
    pub fn add_weighted(&mut self, sample: &[Real], weight: Real) -> Result<()> {
        if self.dimension == 0 {
            if sample.is_empty() {
                return Err(QlError::InvalidArgument(
                    "sample error: empty sample".into(),
                ));
            }
            self.reset(sample.len());
        }
        if sample.len() != self.dimension {
            return Err(QlError::InvalidArgument(format!(
                "sample size mismatch: {} required, {} provided",
                self.dimension,
                sample.len()
            )));
        }
        if weight < 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "negative weight ({weight}) not allowed"
            )));
        }

        // Accumulate weight * outer_product(sample, sample)
        let d = self.dimension;
        for i in 0..d {
            let wi = weight * sample[i];
            for j in 0..d {
                self.quadratic_sum[(i, j)] += wi * sample[j];
            }
        }
        for i in 0..d {
            self.stats[i].add_weighted(sample[i], weight)?;
        }
        Ok(())
    }

    /// Component-wise mean vector.
    pub fn mean(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(crate::statistics::MeanAndStdDev::mean)
            .collect()
    }

    /// Component-wise variance vector.
    pub fn variance(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(UnivariateStatistics::variance)
            .collect()
    }

    /// Component-wise standard deviation vector.
    pub fn standard_deviation(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(super::MeanAndStdDev::standard_deviation)
            .collect()
    }

    /// Component-wise error estimate vector.
    pub fn error_estimate(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(UnivariateStatistics::error_estimate)
            .collect()
    }

    /// Component-wise skewness vector.
    pub fn skewness(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(UnivariateStatistics::skewness)
            .collect()
    }

    /// Component-wise kurtosis vector.
    pub fn kurtosis(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(UnivariateStatistics::kurtosis)
            .collect()
    }

    /// Component-wise minimum vector.
    pub fn min(&self) -> Result<Vec<Real>> {
        self.stats.iter().map(UnivariateStatistics::min).collect()
    }

    /// Component-wise maximum vector.
    pub fn max(&self) -> Result<Vec<Real>> {
        self.stats.iter().map(UnivariateStatistics::max).collect()
    }

    /// Sample covariance matrix.
    pub fn covariance(&self) -> Result<Matrix> {
        let sample_weight = self.weight_sum();
        if sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        let sample_number = self.samples() as Real;
        if sample_number <= 1.0 {
            return Err(QlError::InvalidOperation(
                "sample number <= 1, insufficient".into(),
            ));
        }

        let m = self.mean()?;
        let inv = 1.0 / sample_weight;
        let scale = sample_number / (sample_number - 1.0);
        let d = self.dimension;
        let mut result = Matrix::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                result[(i, j)] = (inv * self.quadratic_sum[(i, j)] - m[i] * m[j]) * scale;
            }
        }
        Ok(result)
    }

    /// Sample correlation matrix.
    pub fn correlation(&self) -> Result<Matrix> {
        let mut corr = self.covariance()?;
        let variances = corr.diagonal();
        let d = self.dimension;
        for i in 0..d {
            for j in 0..d {
                if i == j {
                    if variances[i] == 0.0 {
                        corr[(i, j)] = 1.0;
                    } else {
                        corr[(i, j)] /= (variances[i] * variances[j]).sqrt();
                    }
                } else if variances[i] == 0.0 && variances[j] == 0.0 {
                    corr[(i, j)] = 1.0;
                } else if variances[i] == 0.0 || variances[j] == 0.0 {
                    corr[(i, j)] = 0.0;
                } else {
                    corr[(i, j)] /= (variances[i] * variances[j]).sqrt();
                }
            }
        }
        Ok(corr)
    }
}

impl<S: UnivariateStatistics + DownsideStatistics> GenericSequenceStatistics<S> {
    /// Component-wise downside variance vector.
    pub fn downside_variance(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(DownsideStatistics::downside_variance)
            .collect()
    }

    /// Component-wise downside deviation vector.
    pub fn downside_deviation(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(DownsideStatistics::downside_deviation)
            .collect()
    }
}

impl<S: ExpectationStatistics> GenericSequenceStatistics<S> {
    /// Component-wise empirical `y`-th percentile.
    pub fn percentile(&self, y: Real) -> Result<Vec<Real>> {
        self.stats.iter().map(|s| s.percentile(y)).collect()
    }
}

impl<S: UnivariateStatistics + GaussianRiskMeasures> GenericSequenceStatistics<S> {
    /// Component-wise Gaussian percentile.
    pub fn gaussian_percentile(&self, y: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_percentile(y))
            .collect()
    }

    /// Component-wise Gaussian potential upside.
    pub fn gaussian_potential_upside(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_potential_upside(percentile))
            .collect()
    }

    /// Component-wise Gaussian value-at-risk.
    pub fn gaussian_value_at_risk(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_value_at_risk(percentile))
            .collect()
    }

    /// Component-wise Gaussian expected shortfall.
    pub fn gaussian_expected_shortfall(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_expected_shortfall(percentile))
            .collect()
    }

    /// Component-wise Gaussian shortfall.
    pub fn gaussian_shortfall(&self, target: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_shortfall(target))
            .collect()
    }

    /// Component-wise Gaussian average shortfall.
    pub fn gaussian_average_shortfall(&self, target: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.gaussian_average_shortfall(target))
            .collect()
    }
}

impl<S: UnivariateStatistics + EmpiricalRiskMeasures> GenericSequenceStatistics<S> {
    /// Component-wise semi-variance.
    pub fn semi_variance(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(EmpiricalRiskMeasures::semi_variance)
            .collect()
    }

    /// Component-wise semi-deviation.
    pub fn semi_deviation(&self) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(EmpiricalRiskMeasures::semi_deviation)
            .collect()
    }

    /// Component-wise potential upside.
    pub fn potential_upside(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.potential_upside(percentile))
            .collect()
    }

    /// Component-wise value-at-risk.
    pub fn value_at_risk(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.value_at_risk(percentile))
            .collect()
    }

    /// Component-wise expected shortfall.
    pub fn expected_shortfall(&self, percentile: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.expected_shortfall(percentile))
            .collect()
    }

    /// Component-wise regret.
    pub fn regret(&self, target: Real) -> Result<Vec<Real>> {
        self.stats.iter().map(|s| s.regret(target)).collect()
    }

    /// Component-wise shortfall.
    pub fn shortfall(&self, target: Real) -> Result<Vec<Real>> {
        self.stats.iter().map(|s| s.shortfall(target)).collect()
    }

    /// Component-wise average shortfall.
    pub fn average_shortfall(&self, target: Real) -> Result<Vec<Real>> {
        self.stats
            .iter()
            .map(|s| s.average_shortfall(target))
            .collect()
    }
}
