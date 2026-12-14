//! Scrambled Sobol low-discrepancy sequence generator following Burley (2020),
//! matching `ql/math/randomnumbers/burley2020sobolrsg.{hpp,cpp}`.

use crate::randomnumbers::sobol::DirectionIntegers;
use crate::randomnumbers::{MersenneTwisterUniformRng, SequenceGenerator, SobolRsg};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Result, Size};

/// Scrambled Sobol low-discrepancy sequence generator according to Burley (2020)
/// (`QuantLib::Burley2020SobolRsg`).
///
/// Reference: Brent Burley, *Practical Hash-based Owen Scrambling*,
/// Journal of Computer Graphics Techniques, Vol. 9, No. 4, 2020.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Burley2020SobolRsg {
    dimensionality: Size,
    sobol_rsg: SobolRsg,
    integer_sequence: Vec<u32>,
    sequence: Sample<Vec<Real>>,
    next_sequence_counter: u32,
    group4_seeds: Vec<u32>,
}

impl Burley2020SobolRsg {
    /// Creates a new `Burley2020SobolRsg` with explicit `dimensionality`, `seed`,
    /// `direction_integers`, and `scramble_seed`.
    pub fn new(
        dimensionality: Size,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
        scramble_seed: BigNatural,
    ) -> Result<Self> {
        let sobol_rsg = SobolRsg::new(dimensionality, seed, direction_integers, false)?;
        let num_groups = (dimensionality - 1) / 4 + 1;
        let mut group4_seeds = Vec::with_capacity(num_groups);
        let mut mt = MersenneTwisterUniformRng::new(scramble_seed);
        for _ in 0..num_groups {
            group4_seeds.push(mt.next_int32());
        }
        Ok(Self {
            dimensionality,
            sobol_rsg,
            integer_sequence: vec![0; dimensionality],
            sequence: Sample::new(vec![0.0; dimensionality], 1.0),
            next_sequence_counter: 0,
            group4_seeds,
        })
    }

    /// Creates a new `Burley2020SobolRsg` with default `DirectionIntegers::Jaeckel`
    /// and `scramble_seed = 43`.
    pub fn with_seed(dimensionality: Size, seed: BigNatural) -> Result<Self> {
        Self::new(dimensionality, seed, DirectionIntegers::Jaeckel, 43)
    }

    /// Creates a new `Burley2020SobolRsg` with C++ defaults
    /// (`seed = 42`, `DirectionIntegers::Jaeckel`, `scramble_seed = 43`).
    pub fn default_for_dim(dimensionality: Size) -> Result<Self> {
        Self::with_seed(dimensionality, 42)
    }

    /// Skips to the `n`-th sample (0-based) and returns its scrambled 32-bit integer sequence.
    pub fn skip_to(&mut self, n: u32) -> &[u32] {
        self.next_sequence_counter = n;
        self.next_int32_sequence();
        self.next_sequence_counter = self.next_sequence_counter.wrapping_sub(1);
        &self.integer_sequence
    }

    /// Returns the next scrambled 32-bit integer sequence.
    pub fn next_int32_sequence(&mut self) -> &[u32] {
        let n = nested_uniform_scramble(self.next_sequence_counter, self.group4_seeds[0]);
        let seq = self.sobol_rsg.skip_to(n);
        self.integer_sequence.copy_from_slice(seq);

        let mut i = 0;
        let mut group = 0;
        while i < self.dimensionality {
            let mut seed = u64::from(self.group4_seeds[group]);
            group += 1;
            for g in 0..4u64 {
                if i >= self.dimensionality {
                    break;
                }
                seed = local_hash_combine(seed, g);
                self.integer_sequence[i] =
                    nested_uniform_scramble(self.integer_sequence[i], seed as u32);
                i += 1;
            }
        }

        self.next_sequence_counter = self.next_sequence_counter.wrapping_add(1);
        assert!(
            self.next_sequence_counter != 0,
            "Burley2020SobolRsg::next_int32_sequence(): period exceeded"
        );
        &self.integer_sequence
    }

    /// Returns the next scrambled sample sequence strictly in `(0, 1)`.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        self.next_int32_sequence();
        for (dst, &v) in self
            .sequence
            .value
            .iter_mut()
            .zip(self.integer_sequence.iter())
        {
            *dst = (f64::from(v) + 0.5) / 4_294_967_296.0;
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

impl SequenceGenerator for Burley2020SobolRsg {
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

#[inline]
const fn laine_karras_permutation(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x
}

#[inline]
const fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    laine_karras_permutation(x.reverse_bits(), seed).reverse_bits()
}

#[inline]
const fn local_hash_mix(mut x: u64) -> u64 {
    const M: u64 = 0x0e98_46af_9b1a_615d;
    x ^= x >> 32;
    x = x.wrapping_mul(M);
    x ^= x >> 32;
    x = x.wrapping_mul(M);
    x ^= x >> 28;
    x
}

#[inline]
const fn local_hash(v: u64) -> u64 {
    let mut seed = 0u64;
    seed = (v >> 32).wrapping_add(local_hash_mix(seed));
    seed = (v & 0xffff_ffff).wrapping_add(local_hash_mix(seed));
    seed
}

#[inline]
const fn local_hash_combine(x: u64, v: u64) -> u64 {
    local_hash_mix(x.wrapping_add(0x9e37_79b9).wrapping_add(local_hash(v)))
}
