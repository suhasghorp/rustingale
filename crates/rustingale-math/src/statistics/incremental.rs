//! Incremental (streaming) statistics matching
//! `ql/math/statistics/incrementalstatistics.{hpp,cpp}`.

use crate::statistics::{DownsideStatistics, MeanAndStdDev, UnivariateStatistics};
use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, Size};

/// Streaming statistics accumulator using numerically stable weighted online
/// central-moment recurrences (`QuantLib::IncrementalStatistics`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalStatistics {
    sample_number: Size,
    downside_sample_number: Size,
    sample_weight: Real,
    downside_sample_weight: Real,
    weighted_sum: Real,
    imm_mean: Real,
    weighted_var: Real,
    sum_x2: Real,
    sum_x3: Real,
    sum_x4: Real,
    downside_quadratic_sum: Real,
    min: Real,
    max: Real,
}

impl Default for IncrementalStatistics {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalStatistics {
    /// Creates an empty `IncrementalStatistics` accumulator.
    pub fn new() -> Self {
        Self {
            sample_number: 0,
            downside_sample_number: 0,
            sample_weight: 0.0,
            downside_sample_weight: 0.0,
            weighted_sum: 0.0,
            imm_mean: 0.0,
            weighted_var: 0.0,
            sum_x2: 0.0,
            sum_x3: 0.0,
            sum_x4: 0.0,
            downside_quadratic_sum: 0.0,
            min: QL_MAX_REAL,
            max: QL_MIN_REAL,
        }
    }

    /// Number of samples collected.
    pub const fn samples(&self) -> Size {
        self.sample_number
    }

    /// Sum of data weights.
    pub const fn weight_sum(&self) -> Real {
        self.sample_weight
    }

    /// Weighted mean.
    pub fn mean(&self) -> Result<Real> {
        if self.sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        Ok(self.weighted_sum / self.sample_weight)
    }

    /// Unbiased sample variance `N / (N - 1) * M2 / W`.
    pub fn variance(&self) -> Result<Real> {
        if self.sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        if self.sample_number <= 1 {
            return Err(QlError::InvalidOperation(
                "sample number <= 1, insufficient".into(),
            ));
        }
        let n = self.sample_number as Real;
        Ok((n / (n - 1.0)) * self.weighted_var.max(0.0))
    }

    /// Sample standard deviation.
    pub fn standard_deviation(&self) -> Result<Real> {
        Ok(self.variance()?.sqrt())
    }

    /// Error estimate on the mean (`sigma / sqrt(N)`).
    pub fn error_estimate(&self) -> Result<Real> {
        Ok((self.variance()? / (self.sample_number as Real)).sqrt())
    }

    /// Unbiased sample skewness.
    pub fn skewness(&self) -> Result<Real> {
        if self.sample_number <= 2 {
            return Err(QlError::InvalidOperation(
                "sample number <= 2, insufficient".into(),
            ));
        }
        if self.sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        let n = self.sample_number as Real;
        let r1 = n / (n - 2.0);
        let r2 = (n - 1.0) / (n - 2.0);
        let m = self.weighted_sum / self.sample_weight;
        let m2 = self.sum_x2 / self.sample_weight;
        let m3 = self.sum_x3 / self.sample_weight;
        let v = m2 - m * m;
        let weighted_skew = (m3 - 3.0 * m2 * m + 2.0 * m * m * m) / (v * v.sqrt());
        Ok((r1 * r2).sqrt() * weighted_skew)
    }

    /// Unbiased excess kurtosis.
    pub fn kurtosis(&self) -> Result<Real> {
        if self.sample_number <= 3 {
            return Err(QlError::InvalidOperation(
                "sample number <= 3, insufficient".into(),
            ));
        }
        if self.sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        let n = self.sample_number as Real;
        let r1 = (n - 1.0) / (n - 2.0);
        let r2 = (n + 1.0) / (n - 3.0);
        let r3 = (n - 1.0) / (n - 3.0);
        let m = self.weighted_sum / self.sample_weight;
        let m2 = self.sum_x2 / self.sample_weight;
        let m3 = self.sum_x3 / self.sample_weight;
        let m4 = self.sum_x4 / self.sample_weight;
        let v = m2 - m * m;
        let weighted_kurt =
            (m4 - 4.0 * m3 * m + 6.0 * m2 * m * m - 3.0 * m * m * m * m) / (v * v) - 3.0;
        Ok(((3.0 + weighted_kurt) * r2 - 3.0 * r3) * r1)
    }

    /// Minimum sample value.
    pub fn min(&self) -> Result<Real> {
        if self.sample_number == 0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        Ok(self.min)
    }

    /// Maximum sample value.
    pub fn max(&self) -> Result<Real> {
        if self.sample_number == 0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        Ok(self.max)
    }

    /// Number of negative samples collected.
    pub const fn downside_samples(&self) -> Size {
        self.downside_sample_number
    }

    /// Sum of data weights for negative samples.
    pub const fn downside_weight_sum(&self) -> Real {
        self.downside_sample_weight
    }

    /// Downside variance (below `0.0`).
    pub fn downside_variance(&self) -> Result<Real> {
        if self.downside_sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation(
                "sampleWeight = 0, insufficient".into(),
            ));
        }
        if self.downside_sample_number <= 1 {
            return Err(QlError::InvalidOperation(
                "sample number <= 1, insufficient".into(),
            ));
        }
        let n = self.downside_sample_number as Real;
        let r1 = n / (n - 1.0);
        Ok(r1 * (self.downside_quadratic_sum / self.downside_sample_weight))
    }

    /// Downside deviation (square root of downside variance).
    pub fn downside_deviation(&self) -> Result<Real> {
        Ok(self.downside_variance()?.sqrt())
    }

    /// Adds a datum with weight `1.0`.
    pub fn add(&mut self, value: Real) {
        self.add_weighted(value, 1.0)
            .expect("unit weight 1.0 is non-negative");
    }

    /// Adds a datum with a non-negative `weight`.
    pub fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()> {
        if weight < 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "negative weight ({weight}) not allowed"
            )));
        }

        self.sample_number += 1;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }

        if weight > 0.0 {
            let old_w = self.sample_weight;
            let new_w = old_w + weight;
            self.weighted_sum += weight * value;
            let v2 = value * value;
            self.sum_x2 += weight * v2;
            self.sum_x3 += weight * v2 * value;
            self.sum_x4 += weight * v2 * v2;
            if self.sample_number == 1 || old_w == 0.0 {
                self.imm_mean = value;
                self.weighted_var = 0.0;
            } else {
                self.imm_mean = (self.imm_mean * old_w + value * weight) / new_w;
                let tmp = value - self.imm_mean;
                self.weighted_var =
                    (self.weighted_var * old_w) / new_w + (tmp * tmp * weight) / old_w;
            }
            self.sample_weight = new_w;
        }

        if value < 0.0 {
            self.downside_sample_number += 1;
            self.downside_sample_weight += weight;
            self.downside_quadratic_sum += weight * value * value;
        }

        Ok(())
    }

    /// Adds a sequence of unweighted data.
    pub fn add_sequence(&mut self, data: &[Real]) {
        for &v in data {
            self.add(v);
        }
    }

    /// Adds a sequence of weighted data.
    pub fn add_weighted_sequence(&mut self, data: &[Real], weights: &[Real]) -> Result<()> {
        if data.len() != weights.len() {
            return Err(QlError::InvalidArgument(format!(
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
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

impl MeanAndStdDev for IncrementalStatistics {
    fn mean(&self) -> Result<Real> {
        Self::mean(self)
    }

    fn standard_deviation(&self) -> Result<Real> {
        Self::standard_deviation(self)
    }
}

impl UnivariateStatistics for IncrementalStatistics {
    fn samples(&self) -> Size {
        Self::samples(self)
    }

    fn weight_sum(&self) -> Real {
        Self::weight_sum(self)
    }

    fn variance(&self) -> Result<Real> {
        Self::variance(self)
    }

    fn error_estimate(&self) -> Result<Real> {
        Self::error_estimate(self)
    }

    fn skewness(&self) -> Result<Real> {
        Self::skewness(self)
    }

    fn kurtosis(&self) -> Result<Real> {
        Self::kurtosis(self)
    }

    fn min(&self) -> Result<Real> {
        Self::min(self)
    }

    fn max(&self) -> Result<Real> {
        Self::max(self)
    }

    fn add(&mut self, value: Real) {
        Self::add(self, value);
    }

    fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()> {
        Self::add_weighted(self, value, weight)
    }

    fn add_sequence(&mut self, data: &[Real]) {
        Self::add_sequence(self, data);
    }

    fn add_weighted_sequence(&mut self, data: &[Real], weights: &[Real]) -> Result<()> {
        Self::add_weighted_sequence(self, data, weights)
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

impl DownsideStatistics for IncrementalStatistics {
    fn downside_variance(&self) -> Result<Real> {
        Self::downside_variance(self)
    }
}
