//! Mersenne Twister MT19937 uniform random number generator matching
//! `ql/math/randomnumbers/mt19937uniformrng.{hpp,cpp}`.

use crate::randomnumbers::{SeedGenerator, SeedableRng, UniformInt32Rng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Size};

const N: Size = 624;
const M: Size = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// Mersenne Twister MT19937 uniform RNG (`QuantLib::MersenneTwisterUniformRng`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MersenneTwisterUniformRng {
    mt: [u32; N],
    mti: Size,
}

impl Default for MersenneTwisterUniformRng {
    fn default() -> Self {
        Self::new(0)
    }
}

impl MersenneTwisterUniformRng {
    /// Creates an MT19937 generator seeded with `seed`.
    ///
    /// If `seed == 0`, a seed is drawn from [`SeedGenerator`].
    pub fn new(seed: BigNatural) -> Self {
        let mut rng = Self { mt: [0; N], mti: N };
        rng.seed_initialization(seed);
        rng
    }

    /// Creates an MT19937 generator seeded from a slice of seed words.
    pub fn from_seeds(seeds: &[BigNatural]) -> Self {
        let mut rng = Self { mt: [0; N], mti: N };
        rng.seed_initialization(19_650_218);
        let mut i: Size = 1;
        let mut j: Size = 0;
        let mut k: Size = N.max(seeds.len());
        while k != 0 {
            let prev = rng.mt[i - 1];
            let s_j = if seeds.is_empty() { 0 } else { seeds[j] as u32 };
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(s_j)
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                rng.mt[0] = rng.mt[N - 1];
                i = 1;
            }
            if j >= seeds.len() {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..(N - 1) {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                rng.mt[0] = rng.mt[N - 1];
                i = 1;
            }
        }
        rng.mt[0] = UPPER_MASK;
        rng
    }

    fn seed_initialization(&mut self, seed: BigNatural) {
        let s = if seed != 0 {
            seed as u32
        } else {
            SeedGenerator::get() as u32
        };
        self.mt[0] = s;
        for mti in 1..N {
            let prev = self.mt[mti - 1];
            self.mt[mti] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(mti as u32);
        }
        self.mti = N;
    }

    fn twist(&mut self) {
        const MAG01: [u32; 2] = [0x0, MATRIX_A];
        for kk in 0..(N - M) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        }
        for kk in (N - M)..(N - 1) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        }
        let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
        self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        self.mti = 0;
    }

    /// Returns a random 32-bit unsigned integer in `[0, 0xffff_ffff]`.
    #[inline]
    pub fn next_int32(&mut self) -> u32 {
        if self.mti == N {
            self.twist();
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;

        // Tempering
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Returns a random real number in `(0.0, 1.0)`.
    #[inline]
    pub fn next_real(&mut self) -> Real {
        (f64::from(self.next_int32()) + 0.5) / 4_294_967_296.0
    }

    /// Returns a sample with weight `1.0` containing a random number in `(0.0, 1.0)`.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }
}

impl UniformRng for MersenneTwisterUniformRng {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }

    #[inline]
    fn next_real(&mut self) -> Real {
        Self::next_real(self)
    }
}

impl UniformInt32Rng for MersenneTwisterUniformRng {
    #[inline]
    fn next_int32(&mut self) -> u32 {
        Self::next_int32(self)
    }
}

impl SeedableRng for MersenneTwisterUniformRng {
    fn from_seed(seed: BigNatural) -> Self {
        Self::new(seed)
    }
}
