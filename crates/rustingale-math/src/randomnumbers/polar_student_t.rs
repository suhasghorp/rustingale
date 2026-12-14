//! Student-t random numbers matching `ql/experimental/math/polarstudenttrng.hpp`.

use crate::randomnumbers::{MersenneTwisterUniformRng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{Real, Result, ql_require};

/// Student-t random number generator by Bailey's polar method (`QuantLib::PolarStudentTRng`).
///
/// It rejects some of the uniform numbers, so it can't be used with a low-discrepancy sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct PolarStudentTRng<RNG = MersenneTwisterUniformRng> {
    uniform_generator: RNG,
    degrees_of_freedom: Real,
}

impl<RNG: UniformRng> PolarStudentTRng<RNG> {
    /// Creates a generator with `degrees_of_freedom`, which needn't be whole.
    ///
    /// # Errors
    /// Returns an error unless `degrees_of_freedom` is positive.
    pub fn new(degrees_of_freedom: Real, uniform_generator: RNG) -> Result<Self> {
        ql_require!(
            degrees_of_freedom > 0.0,
            "invalid degrees of freedom parameter"
        );
        Ok(Self {
            uniform_generator,
            degrees_of_freedom,
        })
    }

    /// Returns a sample of the Student-t distribution.
    pub fn next(&mut self) -> Sample<Real> {
        loop {
            let v = 2.0 * self.uniform_generator.next().value - 1.0;
            let u = 2.0 * self.uniform_generator.next().value - 1.0;
            let r2 = v * v + u * u;
            if r2 < 1.0 && r2 > 0.0 {
                let nu = self.degrees_of_freedom;
                return Sample::new(u * (nu * (r2.powf(-2.0 / nu) - 1.0) / r2).sqrt(), 1.0);
            }
        }
    }
}
