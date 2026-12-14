//! Randomized (random-shifted) low-discrepancy sequence generator matching
//! `ql/math/randomnumbers/randomizedlds.hpp`.

use crate::randomnumbers::rng_traits::MakeUniformSequence;
use crate::randomnumbers::{MersenneTwisterUniformRng, RandomSequenceGenerator, SequenceGenerator};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Result, Size, ql_require};

/// Randomized (random-shift) low-discrepancy sequence generator
/// (`QuantLib::RandomizedLDS<LDS, PRS>`).
///
/// Shifts a low-discrepancy sequence `LDS` modulo 1 by a pseudo-random vector
/// drawn from `PRS` for Randomized Quasi-Monte Carlo (RQMC).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomizedLDS<LDS, PRS = RandomSequenceGenerator<MersenneTwisterUniformRng>> {
    ldsg: LDS,
    pristine_ldsg: LDS,
    prsg: PRS,
    dimension: Size,
    x: Sample<Vec<Real>>,
    randomizer: Sample<Vec<Real>>,
}

impl<LDS, PRS> RandomizedLDS<LDS, PRS>
where
    LDS: SequenceGenerator + Clone,
    PRS: SequenceGenerator,
{
    /// Creates a `RandomizedLDS` from an existing low-discrepancy sequence generator `ldsg`
    /// and pseudo-random sequence generator `prsg`.
    pub fn new(ldsg: LDS, mut prsg: PRS) -> Result<Self> {
        let dimension = ldsg.dimension();
        ql_require!(
            prsg.dimension() == dimension,
            "generator mismatch: {dimension}-dim low discrepancy and {}-dim pseudo random",
            prsg.dimension()
        );
        let pristine_ldsg = ldsg.clone();
        let randomizer = prsg.next_sequence().clone();
        Ok(Self {
            ldsg,
            pristine_ldsg,
            prsg,
            dimension,
            x: Sample::new(vec![0.0; dimension], 1.0),
            randomizer,
        })
    }

    /// Creates a `RandomizedLDS` from `dimensionality` and seeds for `LDS` and `PRS`.
    pub fn with_seeds(
        dimensionality: Size,
        lds_seed: BigNatural,
        prs_seed: BigNatural,
    ) -> Result<Self>
    where
        LDS: MakeUniformSequence,
        PRS: MakeUniformSequence,
    {
        let ldsg = LDS::make_uniform_sequence(dimensionality, lds_seed)?;
        let prsg = PRS::make_uniform_sequence(dimensionality, prs_seed)?;
        Self::new(ldsg, prsg)
    }

    /// Returns the next randomized sample sequence.
    #[inline]
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        let sample = self.ldsg.next_sequence();
        self.x.weight = self.randomizer.weight * sample.weight;
        for i in 0..self.dimension {
            let mut v = self.randomizer.value[i] + sample.value[i];
            if v > 1.0 {
                v -= 1.0;
            }
            self.x.value[i] = v;
        }
        &self.x
    }

    /// Returns the last generated sequence sample.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.x
    }

    /// Advances to a fresh randomizing shift vector and resets the underlying LDS.
    pub fn next_randomizer(&mut self) {
        self.randomizer = self.prsg.next_sequence().clone();
        self.ldsg = self.pristine_ldsg.clone();
    }

    /// Dimensionality of generated sequences.
    pub const fn dimension(&self) -> Size {
        self.dimension
    }
}

impl<LDS> RandomizedLDS<LDS, RandomSequenceGenerator<MersenneTwisterUniformRng>>
where
    LDS: SequenceGenerator + Clone,
{
    /// Creates a `RandomizedLDS` wrapping `ldsg` with a default MT19937 randomizer.
    pub fn from_lds(ldsg: LDS) -> Result<Self> {
        let prsg =
            RandomSequenceGenerator::<MersenneTwisterUniformRng>::from_seed(ldsg.dimension(), 0)?;
        Self::new(ldsg, prsg)
    }
}

impl<LDS, PRS> SequenceGenerator for RandomizedLDS<LDS, PRS>
where
    LDS: SequenceGenerator + Clone,
    PRS: SequenceGenerator,
{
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
