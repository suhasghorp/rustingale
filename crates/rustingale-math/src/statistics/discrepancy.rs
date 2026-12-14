//! $L^2$ discrepancy statistics matching
//! `ql/math/statistics/discrepancystatistics.{hpp,cpp}`.

use crate::statistics::SequenceStatistics;
use rustingale_core::{QlError, Real, Result, Size};
use std::ops::Deref;

/// Sequence statistics accumulator with incremental $L^2$ discrepancy calculation
/// (`QuantLib::DiscrepancyStatistics`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiscrepancyStatistics {
    inner: SequenceStatistics,
    adiscr: Real,
    bdiscr: Real,
    cdiscr: Real,
    ddiscr: Real,
}

impl DiscrepancyStatistics {
    /// Creates a new `DiscrepancyStatistics` for sequences of dimension `dimension` (`!= 1`).
    pub fn new(dimension: Size) -> Result<Self> {
        let mut s = Self {
            inner: SequenceStatistics::new(0),
            adiscr: 0.0,
            bdiscr: 0.0,
            cdiscr: 0.0,
            ddiscr: 0.0,
        };
        s.reset(dimension)?;
        Ok(s)
    }

    /// Resets the accumulator; if `dimension == 0`, keeps the current dimensionality.
    pub fn reset(&mut self, dimension: Size) -> Result<()> {
        let dim = if dimension == 0 {
            self.inner.size()
        } else {
            dimension
        };
        if dim == 1 {
            return Err(QlError::InvalidArgument(
                "dimension == 1 not allowed".into(),
            ));
        }
        self.inner.reset(dim);
        self.adiscr = 0.0;
        self.bdiscr = if dim > 0 {
            1.0 / 2.0_f64.powi((dim - 1) as i32)
        } else {
            0.0
        };
        self.cdiscr = 0.0;
        self.ddiscr = if dim > 0 {
            1.0 / 3.0_f64.powi(dim as i32)
        } else {
            0.0
        };
        Ok(())
    }

    /// Adds a sample point in `[0, 1]^d` with weight `1.0`.
    pub fn add(&mut self, sample: &[Real]) -> Result<()> {
        self.add_weighted(sample, 1.0)
    }

    /// Adds a sample point in `[0, 1]^d` with a non-negative `weight`.
    pub fn add_weighted(&mut self, sample: &[Real], weight: Real) -> Result<()> {
        self.inner.add_weighted(sample, weight)?;

        let dim = self.inner.size();
        let n = self.inner.samples();
        let stats = self.inner.component_stats();

        let mut temp = 1.0;
        for &r_ik in sample.iter().take(dim) {
            temp *= 1.0 - r_ik * r_ik;
        }
        self.cdiscr += temp;

        // Note: in QuantLib, the pair (m, N-1) and (N-1, m) give identical products
        // because max(a, b) == max(b, a), so adding 2.0 * prod is mathematically identical
        // to the two symmetric loops while halving work.
        for m in 0..(n - 1) {
            let mut prod = 1.0;
            for (k, &r_jk) in sample.iter().enumerate().take(dim) {
                let r_ik = stats[k].data()[m].0;
                prod *= 1.0 - r_ik.max(r_jk);
            }
            self.adiscr += prod;
            self.adiscr += prod;
        }

        let mut diag = 1.0;
        for &r_ik in sample.iter().take(dim) {
            diag *= 1.0 - r_ik;
        }
        self.adiscr += diag;

        Ok(())
    }

    /// Returns the $L^2$ discrepancy of the accumulated points.
    pub fn discrepancy(&self) -> Result<Real> {
        let n = self.inner.samples();
        if n == 0 {
            return Err(QlError::InvalidOperation("empty sample set".into()));
        }
        let nf = n as Real;
        Ok((self.adiscr / (nf * nf) - (self.bdiscr / nf) * self.cdiscr + self.ddiscr).sqrt())
    }

    /// Returns a reference to the underlying [`SequenceStatistics`].
    pub const fn inner(&self) -> &SequenceStatistics {
        &self.inner
    }
}

impl Deref for DiscrepancyStatistics {
    type Target = SequenceStatistics;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
