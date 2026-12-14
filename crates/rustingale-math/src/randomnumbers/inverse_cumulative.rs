//! Inverse cumulative random number and sequence generators matching
//! `ql/math/randomnumbers/inversecumulativerng.hpp` and `inversecumulativersg.hpp`.

use crate::randomnumbers::{InverseCumulative, SequenceGenerator, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{Real, Size};

/// Inverse cumulative random number generator (`QuantLib::InverseCumulativeRng<RNG, IC>`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseCumulativeRng<RNG, IC> {
    uniform_generator: RNG,
    icnd: IC,
}

impl<RNG: UniformRng, IC: InverseCumulative> InverseCumulativeRng<RNG, IC> {
    /// Creates an `InverseCumulativeRng` with a default inverse cumulative distribution.
    pub fn new(uniform_generator: RNG) -> Self
    where
        IC: Default,
    {
        Self {
            uniform_generator,
            icnd: IC::default(),
        }
    }

    /// Creates an `InverseCumulativeRng` with an explicit inverse cumulative distribution `icnd`.
    pub const fn with_distribution(uniform_generator: RNG, icnd: IC) -> Self {
        Self {
            uniform_generator,
            icnd,
        }
    }

    /// Returns the next transformed sample.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        let sample = self.uniform_generator.next();
        Sample::new(self.icnd.value(sample.value), sample.weight)
    }
}

/// Inverse cumulative random sequence generator (`QuantLib::InverseCumulativeRsg<USG, IC>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseCumulativeRsg<USG, IC> {
    uniform_sequence_generator: USG,
    dimension: Size,
    x: Sample<Vec<Real>>,
    icd: IC,
}

impl<USG: SequenceGenerator, IC: InverseCumulative> InverseCumulativeRsg<USG, IC> {
    /// Creates an `InverseCumulativeRsg` with a default inverse cumulative distribution.
    pub fn new(uniform_sequence_generator: USG) -> Self
    where
        IC: Default,
    {
        Self::with_distribution(uniform_sequence_generator, IC::default())
    }

    /// Creates an `InverseCumulativeRsg` with an explicit inverse cumulative distribution `icd`.
    pub fn with_distribution(uniform_sequence_generator: USG, icd: IC) -> Self {
        let dimension = uniform_sequence_generator.dimension();
        Self {
            uniform_sequence_generator,
            dimension,
            x: Sample::new(vec![0.0; dimension], 1.0),
            icd,
        }
    }

    /// Returns the next transformed sequence sample.
    #[inline]
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        let sample = self.uniform_sequence_generator.next_sequence();
        self.x.weight = sample.weight;
        for i in 0..self.dimension {
            self.x.value[i] = self.icd.value(sample.value[i]);
        }
        &self.x
    }

    /// Returns the last generated sequence sample.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.x
    }

    /// Dimensionality of generated sequences.
    pub const fn dimension(&self) -> Size {
        self.dimension
    }
}

impl<USG: SequenceGenerator, IC: InverseCumulative> SequenceGenerator
    for InverseCumulativeRsg<USG, IC>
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
