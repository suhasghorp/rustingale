//! L'Ecuyer uniform random number generator with Bays-Durham shuffle matching
//! `ql/math/randomnumbers/lecuyeruniformrng.{hpp,cpp}`.

use crate::randomnumbers::{SeedGenerator, SeedableRng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, QL_EPSILON, Real};

const M1: i64 = 2_147_483_563;
const A1: i64 = 40_014;
const Q1: i64 = 53_668;
const R1: i64 = 12_211;

const M2: i64 = 2_147_483_399;
const A2: i64 = 40_692;
const Q2: i64 = 52_774;
const R2: i64 = 3_791;

const BUFFER_SIZE: usize = 32;
const BUFFER_NORMALIZER: i64 = 67_108_862;
const MAX_RANDOM: Real = 1.0 - QL_EPSILON;

/// L'Ecuyer uniform RNG with Bays-Durham shuffle (`QuantLib::LecuyerUniformRng`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LecuyerUniformRng {
    temp1: i64,
    temp2: i64,
    y: i64,
    buffer: [i64; BUFFER_SIZE],
}

impl Default for LecuyerUniformRng {
    fn default() -> Self {
        Self::new(0)
    }
}

impl LecuyerUniformRng {
    /// Creates an L'Ecuyer generator seeded with `seed`.
    ///
    /// If `seed == 0`, a seed is drawn from [`SeedGenerator`].
    pub fn new(seed: i64) -> Self {
        let mut temp1 = if seed != 0 {
            seed
        } else {
            SeedGenerator::get() as i64
        };
        let temp2 = temp1;
        let mut buffer = [0i64; BUFFER_SIZE];
        for j in (0..(BUFFER_SIZE + 8)).rev() {
            let k = temp1 / Q1;
            temp1 = A1 * (temp1 - k * Q1) - k * R1;
            if temp1 < 0 {
                temp1 += M1;
            }
            if j < BUFFER_SIZE {
                buffer[j] = temp1;
            }
        }
        let y = buffer[0];
        Self {
            temp1,
            temp2,
            y,
            buffer,
        }
    }

    /// Returns a random real number in `(0.0, 1.0)`.
    pub fn next_real(&mut self) -> Real {
        let mut k = self.temp1 / Q1;
        self.temp1 = A1 * (self.temp1 - k * Q1) - k * R1;
        if self.temp1 < 0 {
            self.temp1 += M1;
        }
        k = self.temp2 / Q2;
        self.temp2 = A2 * (self.temp2 - k * Q2) - k * R2;
        if self.temp2 < 0 {
            self.temp2 += M2;
        }
        let j = (self.y / BUFFER_NORMALIZER) as usize;
        self.y = self.buffer[j] - self.temp2;
        self.buffer[j] = self.temp1;
        if self.y < 1 {
            self.y += M1 - 1;
        }
        let mut result = (self.y as Real) / (M1 as Real);
        if result > MAX_RANDOM {
            result = MAX_RANDOM;
        }
        result
    }

    /// Returns a sample with weight `1.0` containing a random number in `(0.0, 1.0)`.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }
}

impl UniformRng for LecuyerUniformRng {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }

    #[inline]
    fn next_real(&mut self) -> Real {
        Self::next_real(self)
    }
}

impl SeedableRng for LecuyerUniformRng {
    fn from_seed(seed: BigNatural) -> Self {
        Self::new(seed as i64)
    }
}
