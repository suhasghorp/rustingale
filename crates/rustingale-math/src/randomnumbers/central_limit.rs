//! Central-limit Gaussian random number generator matching
//! `ql/math/randomnumbers/centrallimitgaussianrng.hpp`.

use crate::randomnumbers::UniformRng;
use crate::statistics::Sample;
use rustingale_core::Real;

/// Central-limit approximate standard normal Gaussian RNG
/// (`QuantLib::CLGaussianRng<RNG>`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CentralLimitGaussianRng<RNG> {
    uniform_generator: RNG,
}

/// Alias matching `QuantLib::CLGaussianRng`.
pub type CLGaussianRng<RNG> = CentralLimitGaussianRng<RNG>;

impl<RNG: UniformRng> CentralLimitGaussianRng<RNG> {
    /// Creates a new `CentralLimitGaussianRng` wrapping `uniform_generator`.
    pub const fn new(uniform_generator: RNG) -> Self {
        Self { uniform_generator }
    }

    /// Returns a sample from the approximate standard normal distribution.
    pub fn next(&mut self) -> Sample<Real> {
        let mut gauss_point = -6.0;
        let mut gauss_weight = 1.0;
        for _ in 0..12 {
            let sample = self.uniform_generator.next();
            gauss_point += sample.value;
            gauss_weight *= sample.weight;
        }
        Sample::new(gauss_point, gauss_weight)
    }
}
