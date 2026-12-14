//! Halton low-discrepancy sequence generator matching
//! `ql/math/randomnumbers/haltonrsg.{hpp,cpp}`.

use crate::functions::prime_numbers::PrimeNumbers;
use crate::randomnumbers::{MersenneTwisterUniformRng, RandomSequenceGenerator, SequenceGenerator};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Result, Size, ql_require};

/// Halton low-discrepancy sequence generator (`QuantLib::HaltonRsg`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HaltonRsg {
    dimensionality: Size,
    sequence_counter: BigNatural,
    sequence: Sample<Vec<Real>>,
    random_start: Vec<BigNatural>,
    random_shift: Vec<Real>,
}

impl HaltonRsg {
    /// Creates a new `HaltonRsg` of `dimensionality > 0`.
    ///
    /// If `seed == 0` and `random_start` or `random_shift` is `true`, a seed is drawn
    /// from [`crate::randomnumbers::SeedGenerator`].
    pub fn new(
        dimensionality: Size,
        seed: BigNatural,
        random_start: bool,
        random_shift: bool,
    ) -> Result<Self> {
        ql_require!(dimensionality > 0, "dimensionality must be greater than 0");

        let mut start = vec![0u64; dimensionality];
        let mut shift = vec![0.0_f64; dimensionality];

        if random_start || random_shift {
            let mut uniform_rsg = RandomSequenceGenerator::<MersenneTwisterUniformRng>::from_seed(
                dimensionality,
                seed,
            )?;
            if random_start {
                start = uniform_rsg.next_int32_sequence();
            }
            if random_shift {
                shift.clone_from(&uniform_rsg.next_sequence().value);
            }
        }

        Ok(Self {
            dimensionality,
            sequence_counter: 0,
            sequence: Sample::new(vec![0.0; dimensionality], 1.0),
            random_start: start,
            random_shift: shift,
        })
    }

    /// Creates a new `HaltonRsg` with default `random_start = true` and `random_shift = false`,
    /// matching C++ `HaltonRsg(dimensionality, seed)`.
    pub fn with_seed(dimensionality: Size, seed: BigNatural) -> Result<Self> {
        Self::new(dimensionality, seed, true, false)
    }

    /// Creates a new `HaltonRsg` with default `seed = 0`, `random_start = true`, `random_shift = false`.
    pub fn default_for_dim(dimensionality: Size) -> Result<Self> {
        Self::with_seed(dimensionality, 0)
    }

    /// Returns the next sample sequence.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        self.sequence_counter += 1;
        for i in 0..self.dimensionality {
            let mut h = 0.0_f64;
            let b = PrimeNumbers::get(i);
            let mut f = 1.0_f64;
            let mut k = self.sequence_counter + self.random_start[i];
            while k != 0 {
                f /= b as f64;
                h += ((k % b) as f64) * f;
                k /= b;
            }
            let val = h + self.random_shift[i];
            self.sequence.value[i] = val - ((val as i64) as f64);
        }
        &self.sequence
    }

    /// Returns the last generated sample sequence.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.sequence
    }

    /// Dimensionality of generated sequences.
    pub const fn dimension(&self) -> Size {
        self.dimensionality
    }
}

impl SequenceGenerator for HaltonRsg {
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
