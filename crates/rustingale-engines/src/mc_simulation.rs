//! Shared Monte Carlo driver settings and sampling loop
//! (`ql/pricingengines/mcsimulation.hpp`).

use rustingale_core::{BigNatural, QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::randomnumbers::{
    MersenneTwisterUniformRng, RandomSequenceGenerator, SequenceGenerator,
};
use rustingale_methods::montecarlo::{
    MonteCarloModel, Path, PathGenerator, PathPricer, PathSource,
};
use rustingale_time::TimeGrid;

/// Smallest batch C++ draws when sampling to a tolerance (`McSimulation::value`'s
/// `minSamples`).
const MIN_SAMPLES: Size = 1023;

/// How many time steps a Monte Carlo engine simulates (C++ `timeSteps` or
/// `timeStepsPerYear`; exactly one must be given).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum McTimeSteps {
    /// This many steps up to maturity.
    Total(Size),
    /// This many steps per year, at least one in all.
    PerYear(Size),
}

impl McTimeSteps {
    /// Uniform grid over `[0, maturity]` (`MCVanillaEngine::timeGrid`).
    ///
    /// # Errors
    /// Returns an error if the step count is zero or `maturity` is not positive.
    pub fn grid(self, maturity: Time) -> Result<TimeGrid> {
        TimeGrid::new(maturity, self.steps(maturity)?)
    }

    /// Grid through all of `times`, with about this many steps up to the last
    /// (C++ `TimeGrid(begin, end, steps)`).
    ///
    /// # Errors
    /// Returns an error if the step count is zero, there are no times, or one
    /// is negative.
    pub fn grid_through(self, times: Vec<Time>) -> Result<TimeGrid> {
        let last = times.iter().copied().fold(0.0, Time::max);
        TimeGrid::from_mandatory_times_with_steps(times, self.steps(last)?)
    }

    /// The number of steps up to `maturity`.
    ///
    /// # Errors
    /// Returns an error if the step count is zero.
    pub(crate) fn steps(self, maturity: Time) -> Result<Size> {
        Ok(match self {
            Self::Total(steps) => {
                ql_require!(steps > 0, "timeSteps must be positive, {steps} not allowed");
                steps
            }
            Self::PerYear(per_year) => {
                ql_require!(
                    per_year > 0,
                    "timeStepsPerYear must be positive, {per_year} not allowed"
                );
                ((per_year as Real * maturity) as Size).max(1)
            }
        })
    }
}

/// When a Monte Carlo engine stops sampling (C++ `requiredSamples` or
/// `requiredTolerance`; exactly one must be given).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum McAccuracy {
    /// Draw exactly this many samples (pairs, with antithetic variates).
    Samples(Size),
    /// Draw until the error estimate is below the tolerance, failing beyond
    /// `max_samples` (C++ `maxSamples`, default unbounded). Needs a pseudo-random
    /// generator: low-discrepancy sequences give no error estimate.
    Tolerance {
        /// Required absolute error estimate.
        tolerance: Real,
        /// Most samples to draw.
        max_samples: Option<Size>,
    },
}

/// Samples `model` until `accuracy` is met and returns the mean
/// (`McSimulation::value` and `valueWithSamples`).
///
/// # Errors
/// Returns an error if a path or price fails, or the tolerance is not reached
/// within `max_samples`.
pub fn mc_value<P, G, PR>(
    model: &mut MonteCarloModel<P, G, PR>,
    accuracy: McAccuracy,
) -> Result<Real>
where
    G: PathSource<P>,
    PR: PathPricer<P>,
{
    match accuracy {
        McAccuracy::Samples(samples) => {
            let done = model.sample_accumulator().samples();
            ql_require!(
                samples >= done,
                "number of already simulated samples ({done}) greater than requested samples \
                 ({samples})"
            );
            model.add_samples(samples - done)?;
        }
        McAccuracy::Tolerance {
            tolerance,
            max_samples,
        } => {
            ql_require!(
                tolerance.is_finite() && tolerance > 0.0,
                "tolerance must be positive and finite: {tolerance}"
            );
            let max_samples = max_samples.unwrap_or(Size::MAX);
            let mut sample_number = model.sample_accumulator().samples();
            if sample_number < MIN_SAMPLES {
                model.add_samples(MIN_SAMPLES - sample_number)?;
                sample_number = model.sample_accumulator().samples();
            }
            let mut error = model.sample_accumulator().error_estimate()?;
            while error > tolerance {
                if sample_number >= max_samples {
                    return Err(QlError::InvalidOperation(format!(
                        "max number of samples ({max_samples}) reached, while error ({error}) \
                         is still above tolerance ({tolerance})"
                    )));
                }
                // conservative estimate of how many samples are needed
                let order = error * error / tolerance / tolerance;
                let next_batch = (sample_number as Real * order * 0.8 - sample_number as Real)
                    .max(MIN_SAMPLES as Real) as Size;
                let next_batch = next_batch.min(max_samples - sample_number);
                sample_number += next_batch;
                model.add_samples(next_batch)?;
                error = model.sample_accumulator().error_estimate()?;
            }
        }
    }
    model.sample_accumulator().mean()
}

/// A path with the uniforms placing each step's extreme, drawn when the
/// path is (C++'s barrier and digital path pricers draw them from their own
/// generator as they price; here they come with the path, so the pricers
/// stay stateless).
#[derive(Debug, Clone)]
pub(crate) struct CrossingPath {
    pub(crate) path: Path,
    /// One uniform per step, or none for a pricer checking the nodes only.
    pub(crate) uniforms: Option<Vec<Real>>,
}

/// Paths from a [`PathGenerator`], each with its step uniforms from a
/// Mersenne twister, in the order C++'s pricer would draw them: a path,
/// then its antithetic one.
pub(crate) struct CrossingPathSource<G: SequenceGenerator> {
    paths: PathGenerator<G>,
    uniforms: Option<RandomSequenceGenerator<MersenneTwisterUniformRng>>,
}

impl<G: SequenceGenerator> CrossingPathSource<G> {
    /// Draws `steps` uniforms a path from a Mersenne twister seeded with
    /// `seed`, or none.
    pub(crate) fn new(
        paths: PathGenerator<G>,
        steps: usize,
        seed: Option<BigNatural>,
    ) -> Result<Self> {
        let uniforms = match seed {
            Some(seed) => Some(RandomSequenceGenerator::from_seed(steps, seed)?),
            None => None,
        };
        Ok(Self { paths, uniforms })
    }

    fn with_uniforms(&mut self, (path, weight): (Path, Real)) -> (CrossingPath, Real) {
        let uniforms = self
            .uniforms
            .as_mut()
            .map(|g| g.next_sequence().value.clone());
        (CrossingPath { path, uniforms }, weight)
    }
}

impl<G: SequenceGenerator> PathSource<CrossingPath> for CrossingPathSource<G> {
    fn next_sample(&mut self) -> Result<(CrossingPath, Real)> {
        let sample = self.paths.next_sample()?;
        Ok(self.with_uniforms(sample))
    }

    fn antithetic_sample(&mut self) -> Result<(CrossingPath, Real)> {
        let sample = self.paths.antithetic_sample()?;
        Ok(self.with_uniforms(sample))
    }
}
