//! Pseudo-random sequence generator matching
//! `ql/math/randomnumbers/randomsequencegenerator.hpp`.

use crate::randomnumbers::{SeedableRng, SequenceGenerator, UniformInt32Rng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, QlError, Real, Result, Size};

/// Pseudo-random sequence generator based on a 1-D RNG
/// (`QuantLib::RandomSequenceGenerator<RNG>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomSequenceGenerator<RNG> {
    dimensionality: Size,
    rng: RNG,
    sequence: Sample<Vec<Real>>,
    int32_sequence: Vec<BigNatural>,
}

impl<RNG: UniformRng> RandomSequenceGenerator<RNG> {
    /// Creates a sequence generator of `dimensionality > 0` using `rng`.
    pub fn new(dimensionality: Size, rng: RNG) -> Result<Self> {
        if dimensionality == 0 {
            return Err(QlError::InvalidArgument(
                "dimensionality must be greater than 0".into(),
            ));
        }
        Ok(Self {
            dimensionality,
            rng,
            sequence: Sample::new(vec![0.0; dimensionality], 1.0),
            int32_sequence: vec![0; dimensionality],
        })
    }

    /// Creates a sequence generator of `dimensionality > 0` seeded with `seed`.
    pub fn from_seed(dimensionality: Size, seed: BigNatural) -> Result<Self>
    where
        RNG: SeedableRng,
    {
        Self::new(dimensionality, RNG::from_seed(seed))
    }

    /// Returns the next random sequence sample.
    #[inline]
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        self.sequence.weight = 1.0;
        for i in 0..self.dimensionality {
            let x = self.rng.next();
            self.sequence.value[i] = x.value;
            self.sequence.weight *= x.weight;
        }
        &self.sequence
    }

    /// Returns the last generated sequence sample.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.sequence
    }

    /// Dimensionality of generated sequences.
    pub const fn dimension(&self) -> Size {
        self.dimensionality
    }
}

impl<RNG: UniformInt32Rng> RandomSequenceGenerator<RNG> {
    /// Returns the next sequence of 32-bit random integers (stored as `BigNatural`).
    pub fn next_int32_sequence(&mut self) -> Vec<BigNatural> {
        for i in 0..self.dimensionality {
            self.int32_sequence[i] = u64::from(self.rng.next_int32());
        }
        self.int32_sequence.clone()
    }
}

impl<RNG: UniformRng> SequenceGenerator for RandomSequenceGenerator<RNG> {
    #[inline]
    fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        Self::next_sequence(self)
    }

    fn last_sequence(&self) -> &Sample<Vec<Real>> {
        Self::last_sequence(self)
    }

    fn dimension(&self) -> Size {
        Self::dimension(self)
    }
}
