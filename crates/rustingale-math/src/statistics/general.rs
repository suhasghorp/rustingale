//! Empirical sample statistics matching `ql/math/statistics/generalstatistics.{hpp,cpp}`.

use crate::statistics::{ExpectationStatistics, MeanAndStdDev, UnivariateStatistics};
use rustingale_core::{QlError, Real, Result, Size};

/// Empirical statistics accumulator storing all weighted samples (`QuantLib::GeneralStatistics`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeneralStatistics {
    samples: Vec<(Real, Real)>,
    sorted: bool,
}

impl Default for GeneralStatistics {
    fn default() -> Self {
        Self::new()
    }
}

impl GeneralStatistics {
    /// Creates an empty `GeneralStatistics` accumulator.
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
            sorted: true,
        }
    }

    /// Number of samples collected.
    pub fn samples(&self) -> Size {
        self.samples.len()
    }

    /// Collected `(value, weight)` pairs.
    pub fn data(&self) -> &[(Real, Real)] {
        &self.samples
    }

    /// Sum of all sample weights.
    pub fn weight_sum(&self) -> Real {
        self.samples.iter().map(|&(_, w)| w).sum()
    }

    /// Weighted mean.
    pub fn mean(&self) -> Result<Real> {
        if self.samples.is_empty() {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        let (val, _) = self.expectation_value_all(|x| x);
        val.ok_or_else(|| QlError::InvalidOperation("empty sample set".into()))
    }

    /// Unbiased sample variance `N / (N - 1) * E[(x - mean)^2]`.
    pub fn variance(&self) -> Result<Real> {
        let n = self.samples.len();
        if n <= 1 {
            return Err(QlError::InvalidOperation(
                "sample number <= 1, insufficient".into(),
            ));
        }
        let m = self.mean()?;
        let s2 = self
            .expectation_value_all(|x| {
                let d = x - m;
                d * d
            })
            .0
            .expect("n > 1 guarantees non-zero total weight");
        let nf = n as Real;
        Ok(s2 * nf / (nf - 1.0))
    }

    /// Sample standard deviation.
    pub fn standard_deviation(&self) -> Result<Real> {
        Ok(self.variance()?.sqrt())
    }

    /// Error estimate on the mean (`sigma / sqrt(N)`).
    pub fn error_estimate(&self) -> Result<Real> {
        let n = self.samples.len() as Real;
        Ok((self.variance()? / n).sqrt())
    }

    /// Unbiased sample skewness.
    pub fn skewness(&self) -> Result<Real> {
        let n = self.samples.len();
        if n <= 2 {
            return Err(QlError::InvalidOperation(
                "sample number <= 2, insufficient".into(),
            ));
        }
        let m = self.mean()?;
        let x3 = self
            .expectation_value_all(|x| {
                let d = x - m;
                d * d * d
            })
            .0
            .expect("n > 2 guarantees non-zero total weight");
        let sigma = self.standard_deviation()?;
        let nf = n as Real;
        Ok((x3 / (sigma * sigma * sigma)) * (nf / (nf - 1.0)) * (nf / (nf - 2.0)))
    }

    /// Unbiased excess kurtosis.
    pub fn kurtosis(&self) -> Result<Real> {
        let n = self.samples.len();
        if n <= 3 {
            return Err(QlError::InvalidOperation(
                "sample number <= 3, insufficient".into(),
            ));
        }
        let m = self.mean()?;
        let x4 = self
            .expectation_value_all(|x| {
                let d = x - m;
                let d2 = d * d;
                d2 * d2
            })
            .0
            .expect("n > 3 guarantees non-zero total weight");
        let sigma2 = self.variance()?;
        let nf = n as Real;
        let c1 = (nf / (nf - 1.0)) * (nf / (nf - 2.0)) * ((nf + 1.0) / (nf - 3.0));
        let c2 = 3.0 * ((nf - 1.0) / (nf - 2.0)) * ((nf - 1.0) / (nf - 3.0));
        Ok(c1 * (x4 / (sigma2 * sigma2)) - c2)
    }

    /// Minimum sample value.
    pub fn min(&self) -> Result<Real> {
        self.samples
            .iter()
            .map(|&(x, _)| x)
            .min_by(f64::total_cmp)
            .ok_or_else(|| QlError::InvalidOperation("empty sample set".into()))
    }

    /// Maximum sample value.
    pub fn max(&self) -> Result<Real> {
        self.samples
            .iter()
            .map(|&(x, _)| x)
            .max_by(f64::total_cmp)
            .ok_or_else(|| QlError::InvalidOperation("empty sample set".into()))
    }

    /// Conditional expectation `E[f(x) | in_range(x)]` and number of matching samples.
    pub fn expectation_value<F, P>(&self, f: F, in_range: P) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
        P: Fn(Real) -> bool,
    {
        let mut num = 0.0;
        let mut den = 0.0;
        let mut count = 0usize;
        for &(x, w) in &self.samples {
            if in_range(x) {
                num += f(x) * w;
                den += w;
                count += 1;
            }
        }
        if count == 0 || den == 0.0 {
            (None, count)
        } else {
            (Some(num / den), count)
        }
    }

    /// Unconditional expectation `E[f(x)]` over all samples.
    pub fn expectation_value_all<F>(&self, f: F) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
    {
        self.expectation_value(f, |_| true)
    }

    /// `percent`-th empirical percentile for `percent` in `(0.0, 1.0]`.
    ///
    /// Call [`Self::sort`] beforehand to avoid cloning and re-sorting samples on repeated queries.
    pub fn percentile(&self, percent: Real) -> Result<Real> {
        if !(percent > 0.0 && percent <= 1.0) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percent}) must be in (0.0, 1.0]"
            )));
        }
        let sample_weight = self.weight_sum();
        if sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        let sorted_buf;
        let slice: &[(Real, Real)] = if self.sorted {
            &self.samples
        } else {
            let mut tmp = self.samples.clone();
            tmp.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            sorted_buf = tmp;
            &sorted_buf
        };

        let target = percent * sample_weight;
        let mut k = 0usize;
        let last = slice.len() - 1;
        let mut integral = slice[0].1;
        while integral < target && k != last {
            k += 1;
            integral += slice[k].1;
        }
        Ok(slice[k].0)
    }

    /// `percent`-th empirical top percentile for `percent` in `(0.0, 1.0]`.
    ///
    /// Call [`Self::sort`] beforehand to avoid cloning and re-sorting samples on repeated queries.
    pub fn top_percentile(&self, percent: Real) -> Result<Real> {
        if !(percent > 0.0 && percent <= 1.0) {
            return Err(QlError::InvalidArgument(format!(
                "percentile ({percent}) must be in (0.0, 1.0]"
            )));
        }
        let sample_weight = self.weight_sum();
        if sample_weight <= 0.0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        let sorted_buf;
        let slice: &[(Real, Real)] = if self.sorted {
            &self.samples
        } else {
            let mut tmp = self.samples.clone();
            tmp.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            sorted_buf = tmp;
            &sorted_buf
        };

        let target = percent * sample_weight;
        let mut k = slice.len() - 1;
        let mut integral = slice[k].1;
        while integral < target && k != 0 {
            k -= 1;
            integral += slice[k].1;
        }
        Ok(slice[k].0)
    }

    /// Adds a datum with weight `1.0`.
    pub fn add(&mut self, value: Real) {
        self.samples.push((value, 1.0));
        self.sorted = false;
    }

    /// Adds a datum with a non-negative `weight`.
    pub fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()> {
        if weight < 0.0 {
            return Err(QlError::InvalidArgument(
                "negative weight not allowed".into(),
            ));
        }
        self.samples.push((value, weight));
        self.sorted = false;
        Ok(())
    }

    /// Adds a sequence of unweighted data.
    pub fn add_sequence(&mut self, data: &[Real]) {
        self.samples.reserve(data.len());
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
        self.samples.reserve(data.len());
        for (&v, &w) in data.iter().zip(weights.iter()) {
            self.add_weighted(v, w)?;
        }
        Ok(())
    }

    /// Resets the accumulated data.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.sorted = true;
    }

    /// Reserves capacity for at least `n` samples.
    pub fn reserve(&mut self, n: Size) {
        self.samples.reserve(n);
    }

    /// Sorts the stored samples in increasing order.
    pub fn sort(&mut self) {
        if !self.sorted {
            self.samples
                .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            self.sorted = true;
        }
    }
}

impl MeanAndStdDev for GeneralStatistics {
    fn mean(&self) -> Result<Real> {
        Self::mean(self)
    }

    fn standard_deviation(&self) -> Result<Real> {
        Self::standard_deviation(self)
    }
}

impl UnivariateStatistics for GeneralStatistics {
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

impl ExpectationStatistics for GeneralStatistics {
    fn expectation_value<F, P>(&self, f: F, in_range: P) -> (Option<Real>, Size)
    where
        F: Fn(Real) -> Real,
        P: Fn(Real) -> bool,
    {
        Self::expectation_value(self, f, in_range)
    }

    fn percentile(&self, y: Real) -> Result<Real> {
        Self::percentile(self, y)
    }

    fn top_percentile(&self, y: Real) -> Result<Real> {
        Self::top_percentile(self, y)
    }
}
