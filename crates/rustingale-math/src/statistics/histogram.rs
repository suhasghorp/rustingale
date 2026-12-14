//! Empirical histogram matching `ql/math/statistics/histogram.{hpp,cpp}`.

use crate::statistics::IncrementalStatistics;
use rustingale_core::{QlError, Real, Result, Size, close_enough};

/// Bin-partition algorithm (`QuantLib::Histogram::Algorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HistogramAlgorithm {
    /// No automatic algorithm (explicit breaks or bin count used).
    None,
    /// Sturges' rule.
    Sturges,
    /// Freedman-Diaconis rule.
    FD,
    /// Scott's normal reference rule.
    Scott,
}

/// Empirical histogram (`QuantLib::Histogram`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Histogram {
    data: Vec<Real>,
    bins: Size,
    algorithm: HistogramAlgorithm,
    breaks: Vec<Real>,
    counts: Vec<Size>,
    frequency: Vec<Real>,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            bins: 0,
            algorithm: HistogramAlgorithm::None,
            breaks: Vec::new(),
            counts: Vec::new(),
            frequency: Vec::new(),
        }
    }
}

/// Discontinuous quantile estimator (Hyndman and Fan 1996, type 8).
fn quantile(samples: &[Real], prob: Real) -> Result<Real> {
    let nsample = samples.len();
    if !(0.0..=1.0).contains(&prob) {
        return Err(QlError::InvalidArgument(
            "Probability has to be in [0, 1].".into(),
        ));
    }
    if nsample == 0 {
        return Err(QlError::InvalidArgument(
            "The sample size has to be positive.".into(),
        ));
    }
    if nsample == 1 {
        return Ok(samples[0]);
    }

    let a = 1.0 / 3.0;
    let b = 2.0 * a / ((nsample as Real) + a);
    if prob < b {
        return Ok(samples
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .expect("nsample > 0 checked above"));
    }
    if prob > 1.0 - b {
        return Ok(samples
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("nsample > 0 checked above"));
    }

    let index = (((nsample as Real) + a) * prob + a).floor() as Size;
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let weight = (nsample as Real) * prob + a - (index as Real);
    Ok((1.0 - weight) * sorted[index - 1] + weight * sorted[index])
}

impl Histogram {
    /// Creates an empty histogram.
    pub fn empty_histogram() -> Self {
        Self::default()
    }

    /// Creates a histogram with `breaks` interior break points (`breaks + 1` bins).
    pub fn from_breaks_count(data: &[Real], breaks: Size) -> Result<Self> {
        let mut h = Self {
            data: data.to_vec(),
            bins: breaks + 1,
            algorithm: HistogramAlgorithm::None,
            breaks: Vec::new(),
            counts: Vec::new(),
            frequency: Vec::new(),
        };
        h.calculate(true)?;
        Ok(h)
    }

    /// Creates a histogram determining the number of bins via `algorithm`.
    pub fn from_algorithm(data: &[Real], algorithm: HistogramAlgorithm) -> Result<Self> {
        let mut h = Self {
            data: data.to_vec(),
            bins: 0,
            algorithm,
            breaks: Vec::new(),
            counts: Vec::new(),
            frequency: Vec::new(),
        };
        h.calculate(false)?;
        Ok(h)
    }

    /// Creates a histogram with explicit break points `breaks`.
    pub fn from_breaks(data: &[Real], breaks: &[Real]) -> Result<Self> {
        let mut h = Self {
            data: data.to_vec(),
            bins: breaks.len() + 1,
            algorithm: HistogramAlgorithm::None,
            breaks: breaks.to_vec(),
            counts: Vec::new(),
            frequency: Vec::new(),
        };
        h.calculate(true)?;
        Ok(h)
    }

    fn calculate(&mut self, bins_specified: bool) -> Result<()> {
        if self.data.is_empty() {
            return Err(QlError::InvalidArgument("no data given".into()));
        }

        let min = self
            .data
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .expect("self.data verified non-empty above");
        let max = self
            .data
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("self.data verified non-empty above");

        if !bins_specified {
            let n = self.data.len() as Real;
            self.bins = match self.algorithm {
                HistogramAlgorithm::Sturges => (n.ln() / 2.0_f64.ln() + 1.0).ceil() as Size,
                HistogramAlgorithm::FD => {
                    let r1 = quantile(&self.data, 0.25)?;
                    let r2 = quantile(&self.data, 0.75)?;
                    let h = 2.0 * (r2 - r1) * n.powf(-1.0 / 3.0);
                    ((max - min) / h).ceil() as Size
                }
                HistogramAlgorithm::Scott => {
                    let mut summary = IncrementalStatistics::new();
                    summary.add_sequence(&self.data);
                    let variance = summary.variance()?;
                    let h = 3.5 * variance.sqrt() * n.powf(-1.0 / 3.0);
                    ((max - min) / h).ceil() as Size
                }
                HistogramAlgorithm::None => {
                    return Err(QlError::InvalidArgument(
                        "a bin-partition algorithm is required".into(),
                    ));
                }
            };
            self.bins = self.bins.max(1);
        }

        if self.breaks.is_empty() {
            self.breaks.resize(self.bins - 1, 0.0);
            let h = (max - min) / (self.bins as Real);
            for (i, b) in self.breaks.iter_mut().enumerate() {
                *b = min + ((i + 1) as Real) * h;
            }
        } else {
            self.breaks.sort_by(f64::total_cmp);
            self.breaks.dedup_by(|a, b| close_enough(*a, *b));
            self.bins = self.breaks.len() + 1;
        }

        self.counts = vec![0; self.bins];
        for &p in &self.data {
            let mut processed = false;
            for (i, &b) in self.breaks.iter().enumerate() {
                if p < b {
                    self.counts[i] += 1;
                    processed = true;
                    break;
                }
            }
            if !processed {
                self.counts[self.bins - 1] += 1;
            }
        }

        let total = self.data.len() as Real;
        self.frequency = self.counts.iter().map(|&c| (c as Real) / total).collect();

        Ok(())
    }

    /// Number of bins.
    pub const fn bins(&self) -> Size {
        self.bins
    }

    /// Break points separating the bins.
    pub fn breaks(&self) -> &[Real] {
        &self.breaks
    }

    /// Algorithm used to construct the histogram.
    pub const fn algorithm(&self) -> HistogramAlgorithm {
        self.algorithm
    }

    /// Returns `true` if the histogram has zero bins.
    pub const fn empty(&self) -> bool {
        self.bins == 0
    }

    /// Number of observations in bin `i`.
    pub fn counts(&self, i: Size) -> Size {
        self.counts[i]
    }

    /// Relative frequency of observations in bin `i`.
    pub fn frequency(&self, i: Size) -> Real {
        self.frequency[i]
    }
}
