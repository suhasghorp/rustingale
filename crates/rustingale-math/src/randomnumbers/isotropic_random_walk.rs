//! Random steps in any direction, matching `ql/experimental/math/isotropicrandomwalk.hpp`.

use crate::array::Array;
use crate::distributions::{InverseCumulativeNormal, LevyFlightDistribution, NormalDistribution};
use crate::randomnumbers::MersenneTwisterUniformRng;
use rustingale_core::{Real, Result, ql_require};

/// Distribution of the length of the steps of an [`IsotropicRandomWalk`].
pub trait StepLength: Send + Sync {
    /// Draws a length. A negative one reverses the step.
    fn draw(&self, rng: &mut MersenneTwisterUniformRng) -> Real;
}

impl StepLength for LevyFlightDistribution {
    fn draw(&self, rng: &mut MersenneTwisterUniformRng) -> Real {
        self.sample(rng)
    }
}

impl StepLength for NormalDistribution {
    fn draw(&self, rng: &mut MersenneTwisterUniformRng) -> Real {
        self.average() + self.sigma() * InverseCumulativeNormal::standard_value(rng.next_real())
    }
}

/// Random walk whose steps have a random length and go in any direction with the same
/// probability (`QuantLib::IsotropicRandomWalk`).
///
/// Each component of a step can be given a weight, which turns the sphere of directions into
/// an ellipsoid.
///
/// QuantLib draws the angles of the direction uniformly. From three dimensions on this favours
/// the first component, so here the direction is that of a vector of independent normals.
#[derive(Debug, Clone)]
pub struct IsotropicRandomWalk<D> {
    length: D,
    weights: Array,
    rng: MersenneTwisterUniformRng,
}

impl<D: StepLength> IsotropicRandomWalk<D> {
    /// Creates a walk with as many dimensions as there are `weights`.
    pub const fn new(length: D, weights: Array, rng: MersenneTwisterUniformRng) -> Self {
        Self {
            length,
            weights,
            rng,
        }
    }

    /// Changes the number of dimensions and the weights.
    pub fn set_weights(&mut self, weights: Array) {
        self.weights = weights;
    }

    /// Makes each weight proportional to the distance between the bounds, with the largest
    /// equal to 1. Steps can still lead out of the bounds.
    ///
    /// # Errors
    /// Returns an error if the bounds have different sizes, are not finite or are all equal.
    pub fn set_bounds(&mut self, lower: &Array, upper: &Array) -> Result<()> {
        ql_require!(
            lower.len() == upper.len(),
            "incompatible lower and upper bounds"
        );
        let widths = upper - lower;
        let largest = widths.iter().copied().fold(0.0, Real::max);
        ql_require!(
            largest > 0.0 && largest.is_finite(),
            "the bounds must be finite and some must differ"
        );
        self.weights = widths * (1.0 / largest);
        Ok(())
    }

    /// Number of dimensions.
    pub fn dimension(&self) -> usize {
        self.weights.len()
    }

    /// Draws the next step (`nextReal` in C++).
    pub fn next_step(&mut self) -> Array {
        let length = self.length.draw(&mut self.rng);
        if self.weights.len() == 1 {
            let sign = if self.rng.next_real() < 0.5 {
                -1.0
            } else {
                1.0
            };
            return &self.weights * (sign * length);
        }
        loop {
            let direction = Array::from_fn(self.weights.len(), |_| {
                InverseCumulativeNormal::standard_value(self.rng.next_real())
            });
            let norm = direction.norm2();
            if norm > 0.0 || direction.is_empty() {
                return &(&direction * (length / norm)) * &self.weights;
            }
        }
    }
}
