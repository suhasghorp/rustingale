//! xoshiro256** uniform random number generator matching
//! `ql/math/randomnumbers/xoshiro256starstaruniformrng.{hpp,cpp}`.

use crate::randomnumbers::{SeedGenerator, SeedableRng, UniformInt64Rng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real};

struct SplitMix64 {
    x: u64,
}

impl SplitMix64 {
    const fn new(x: u64) -> Self {
        Self { x }
    }

    fn next(&mut self) -> u64 {
        self.x = self.x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// xoshiro256** 64-bit uniform RNG (`QuantLib::Xoshiro256StarStarUniformRng`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Xoshiro256StarStarUniformRng {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl Default for Xoshiro256StarStarUniformRng {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Xoshiro256StarStarUniformRng {
    /// Creates an xoshiro256** generator initialized via SplitMix64 from `seed`.
    ///
    /// If `seed == 0`, a seed is drawn from [`SeedGenerator`].
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(if seed != 0 {
            seed
        } else {
            SeedGenerator::get()
        });
        let s0 = sm.next();
        let s1 = sm.next();
        let s2 = sm.next();
        let s3 = sm.next();
        Self { s0, s1, s2, s3 }
    }

    /// Creates an xoshiro256** generator directly from its 256-bit state `(s0, s1, s2, s3)`.
    pub const fn from_state(s0: u64, s1: u64, s2: u64, s3: u64) -> Self {
        Self { s0, s1, s2, s3 }
    }

    /// Returns a random 64-bit unsigned integer in `[0, u64::MAX]`.
    #[inline]
    pub fn next_int64(&mut self) -> u64 {
        let result = self.s1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s1 << 17;

        self.s2 ^= self.s0;
        self.s3 ^= self.s1;
        self.s1 ^= self.s2;
        self.s0 ^= self.s3;

        self.s2 ^= t;
        self.s3 = self.s3.rotate_left(45);

        result
    }

    /// Returns a random real number in `(0.0, 1.0)`.
    #[inline]
    pub fn next_real(&mut self) -> Real {
        (((self.next_int64() >> 11) as Real) + 0.5) * (1.0 / ((1u64 << 53) as Real))
    }

    /// Returns a sample with weight `1.0` containing a random number in `(0.0, 1.0)`.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }
}

impl UniformRng for Xoshiro256StarStarUniformRng {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }

    #[inline]
    fn next_real(&mut self) -> Real {
        Self::next_real(self)
    }
}

impl UniformInt64Rng for Xoshiro256StarStarUniformRng {
    #[inline]
    fn next_int64(&mut self) -> u64 {
        Self::next_int64(self)
    }
}

impl SeedableRng for Xoshiro256StarStarUniformRng {
    fn from_seed(seed: BigNatural) -> Self {
        Self::new(seed)
    }
}
