//! Convergence-table statistics decorator matching
//! `ql/math/statistics/convergencestatistics.hpp`.

use crate::statistics::{MeanAndStdDev, UnivariateStatistics};
use rustingale_core::{Real, Result, Size};
use std::ops::Deref;

/// Sampling schedule rule for [`ConvergenceStatistics`].
pub trait ConvergenceRule: Clone {
    /// Sample count at which the first convergence table entry is recorded.
    fn initial_samples(&self) -> Size;

    /// Next sample count after `current` at which a convergence table entry is recorded.
    fn next_samples(&mut self, current: Size) -> Size;
}

/// Default doubling convergence schedule: records at `1, 3, 7, 15, ...` (`2^n - 1`)
/// (`QuantLib::DoublingConvergenceSteps`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DoublingConvergenceSteps;

impl ConvergenceRule for DoublingConvergenceSteps {
    fn initial_samples(&self) -> Size {
        1
    }

    fn next_samples(&mut self, current: Size) -> Size {
        2 * current + 1
    }
}

/// Statistics decorator recording a convergence table of `(sample_count, mean)` pairs
/// (`QuantLib::ConvergenceStatistics<T, U>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConvergenceStatistics<S, U = DoublingConvergenceSteps> {
    inner: S,
    table: Vec<(Size, Real)>,
    sampling_rule: U,
    next_sample_size: Size,
}

impl<S: UnivariateStatistics, U: ConvergenceRule + Default> Default
    for ConvergenceStatistics<S, U>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<S: UnivariateStatistics, U: ConvergenceRule> ConvergenceStatistics<S, U> {
    /// Creates a new `ConvergenceStatistics` with default inner accumulator and rule.
    pub fn new() -> Self
    where
        U: Default,
    {
        Self::with_rule(U::default())
    }

    /// Creates a new `ConvergenceStatistics` with a custom convergence `rule`.
    pub fn with_rule(rule: U) -> Self {
        Self::from_stats(S::default(), rule)
    }

    /// Creates a new `ConvergenceStatistics` wrapping `stats` and `rule` (and resets both).
    pub fn from_stats(mut stats: S, rule: U) -> Self {
        stats.reset();
        let next_sample_size = rule.initial_samples();
        Self {
            inner: stats,
            table: Vec::new(),
            sampling_rule: rule,
            next_sample_size,
        }
    }

    /// Adds a datum with weight `1.0`, updating the convergence table when scheduled.
    pub fn add(&mut self, value: Real) {
        self.add_weighted(value, 1.0)
            .expect("unit weight 1.0 is non-negative");
    }

    /// Adds a datum with a non-negative `weight`, updating the convergence table when scheduled.
    pub fn add_weighted(&mut self, value: Real, weight: Real) -> Result<()> {
        self.inner.add_weighted(value, weight)?;
        if self.inner.samples() == self.next_sample_size {
            let m = self.inner.mean()?;
            self.table.push((self.inner.samples(), m));
            self.next_sample_size = self.sampling_rule.next_samples(self.next_sample_size);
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

    /// Resets the underlying statistics accumulator and clears the convergence table.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.next_sample_size = self.sampling_rule.initial_samples();
        self.table.clear();
    }

    /// Recorded convergence table of `(samples, mean)` entries.
    pub fn convergence_table(&self) -> &[(Size, Real)] {
        &self.table
    }

    /// Returns a reference to the underlying statistics accumulator.
    pub const fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S, U> Deref for ConvergenceStatistics<S, U> {
    type Target = S;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<S: MeanAndStdDev, U> MeanAndStdDev for ConvergenceStatistics<S, U> {
    fn mean(&self) -> Result<Real> {
        self.inner.mean()
    }

    fn standard_deviation(&self) -> Result<Real> {
        self.inner.standard_deviation()
    }
}
