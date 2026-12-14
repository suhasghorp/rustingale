//! Lüscher's RANLUX64 luxury uniform random number generator matching
//! `ql/math/randomnumbers/ranluxuniformrng.hpp`.

use crate::randomnumbers::{SeedableRng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real};

const WORD_SIZE: u32 = 48;
const SHORT_LAG: usize = 10;
const LONG_LAG: usize = 24;
const MODULUS: u64 = 1u64 << WORD_SIZE;
const MASK: u64 = MODULUS - 1;
const DEFAULT_SEED: u64 = 19_780_503;
const INV_2_POW_48: Real = 1.0 / (MODULUS as Real);

/// Base 48-bit subtract-with-carry engine matching C++
/// `std::subtract_with_carry_engine<uint64_t, 48, 10, 24>`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ranlux64Base01 {
    x: [u64; LONG_LAG],
    carry: u64,
    p: usize,
}

impl Default for Ranlux64Base01 {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl Ranlux64Base01 {
    /// Creates a new base engine initialized with `seed` (using `19780503` if `seed == 0`).
    pub fn new(seed: u64) -> Self {
        // ISO C++ [rand.eng.sub] seeding via
        // linear_congruential_engine<uint_least32_t, 40014u, 0u, 2147483563u>
        const LCG_A: u64 = 40_014;
        const LCG_M: u64 = 2_147_483_563;

        let s = if seed == 0 { DEFAULT_SEED } else { seed };
        let mut lcg = s % LCG_M;
        if lcg == 0 {
            lcg = 1;
        }

        let mut next_lcg = || -> u64 {
            lcg = (lcg * LCG_A) % LCG_M;
            lcg
        };

        let mut x = [0u64; LONG_LAG];
        for xi in &mut x {
            let z0 = next_lcg();
            let z1 = next_lcg();
            *xi = (z0 | (z1 << 32)) & MASK;
        }
        let carry = u64::from(x[LONG_LAG - 1] == 0);
        Self { x, carry, p: 0 }
    }

    /// Generates the next 48-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let ps = (self.p + LONG_LAG - SHORT_LAG) % LONG_LAG;
        let xs = self.x[ps];
        let xr = self.x[self.p];
        let sub = xr + self.carry;
        let xi = if xs >= sub {
            self.carry = 0;
            xs - sub
        } else {
            self.carry = 1;
            (xs + MODULUS) - sub
        };
        self.x[self.p] = xi;
        self.p += 1;
        if self.p == LONG_LAG {
            self.p = 0;
        }
        xi
    }
}

/// Discard-block RANLUX64 uniform RNG (`QuantLib::Ranlux64UniformRng<P, R>`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ranlux64UniformRng<const P: usize, const R: usize> {
    base: Ranlux64Base01,
    n: usize,
}

impl<const P: usize, const R: usize> Default for Ranlux64UniformRng<P, R> {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl<const P: usize, const R: usize> Ranlux64UniformRng<P, R> {
    /// Creates a new `Ranlux64UniformRng` with the given `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            base: Ranlux64Base01::new(seed),
            n: 0,
        }
    }

    /// Generates the next 48-bit integer with discard-block luxury decimation.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        if self.n >= R {
            for _ in 0..(P - R) {
                let _ = self.base.next_u64();
            }
            self.n = 0;
        }
        self.n += 1;
        self.base.next_u64()
    }

    /// Returns a random real number in `[0.0, 1.0)`.
    #[inline]
    pub fn next_real(&mut self) -> Real {
        (self.next_u64() as Real) * INV_2_POW_48
    }

    /// Returns a sample with weight `1.0`.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }
}

impl<const P: usize, const R: usize> UniformRng for Ranlux64UniformRng<P, R> {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }

    #[inline]
    fn next_real(&mut self) -> Real {
        Self::next_real(self)
    }
}

impl<const P: usize, const R: usize> SeedableRng for Ranlux64UniformRng<P, R> {
    fn from_seed(seed: BigNatural) -> Self {
        Self::new(seed)
    }
}

/// RANLUX luxury level 3 generator (`QuantLib::Ranlux3UniformRng`).
pub type Ranlux3UniformRng = Ranlux64UniformRng<223, 24>;

/// RANLUX luxury level 4 generator (`QuantLib::Ranlux4UniformRng`).
pub type Ranlux4UniformRng = Ranlux64UniformRng<389, 24>;
