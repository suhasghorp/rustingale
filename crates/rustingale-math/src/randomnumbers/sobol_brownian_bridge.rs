//! Sobol Brownian-bridge sequence generators matching
//! `ql/math/randomnumbers/sobolbrownianbridgersg.{hpp,cpp}` and
//! `ql/models/marketmodels/browniangenerators/sobolbrowniangenerator.{hpp,cpp}`.

use crate::brownian_bridge::BrownianBridge;
use crate::distributions::InverseCumulativeNormal;
use crate::randomnumbers::sobol::DirectionIntegers;
use crate::randomnumbers::{Burley2020SobolRsg, InverseCumulativeRsg, SequenceGenerator, SobolRsg};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Result, Size, ql_require};

/// Ordering of Sobol variates across factors and Brownian-bridge steps
/// (`QuantLib::SobolBrownianGeneratorBase::Ordering`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SobolBrownianGeneratorOrdering {
    /// Variates with the best quality are used for the evolution of the first factor.
    Factors,
    /// Variates with the best quality are used for the largest steps of all factors.
    Steps,
    /// Diagonal schema assigning best-quality variates to the most important factors
    /// and largest steps.
    #[default]
    Diagonal,
}

fn fill_by_factor(m: &mut [Vec<Size>], factors: Size, steps: Size) {
    let mut counter = 0;
    for row in m.iter_mut().take(factors) {
        for cell in row.iter_mut().take(steps) {
            *cell = counter;
            counter += 1;
        }
    }
}

fn fill_by_step(m: &mut [Vec<Size>], factors: Size, steps: Size) {
    let mut counter = 0;
    for j in 0..steps {
        for row in m.iter_mut().take(factors) {
            row[j] = counter;
            counter += 1;
        }
    }
}

fn fill_by_diagonal(m: &mut [Vec<Size>], factors: Size, steps: Size) {
    let mut i0 = 0;
    let mut j0 = 0;
    let mut i = 0;
    let mut j = 0;
    let mut counter = 0;
    let total = factors * steps;
    while counter < total {
        m[i][j] = counter;
        counter += 1;
        if i == 0 || j == steps - 1 {
            if i0 < factors - 1 {
                i0 += 1;
                j0 = 0;
            } else {
                i0 = factors - 1;
                j0 += 1;
            }
            i = i0;
            j = j0;
        } else {
            i -= 1;
            j += 1;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct BrownianBridgeCore {
    factors: Size,
    steps: Size,
    ordering: SobolBrownianGeneratorOrdering,
    bridge: BrownianBridge,
    ordered_indices: Vec<Vec<Size>>,
    bridged_variates: Vec<Vec<Real>>,
}

impl BrownianBridgeCore {
    fn new(factors: Size, steps: Size, ordering: SobolBrownianGeneratorOrdering) -> Result<Self> {
        ql_require!(factors > 0, "factors must be greater than 0");
        let bridge = BrownianBridge::new(steps)?;
        let mut ordered_indices = vec![vec![0; steps]; factors];
        match ordering {
            SobolBrownianGeneratorOrdering::Factors => {
                fill_by_factor(&mut ordered_indices, factors, steps);
            }
            SobolBrownianGeneratorOrdering::Steps => {
                fill_by_step(&mut ordered_indices, factors, steps);
            }
            SobolBrownianGeneratorOrdering::Diagonal => {
                fill_by_diagonal(&mut ordered_indices, factors, steps);
            }
        }
        Ok(Self {
            factors,
            steps,
            ordering,
            bridge,
            ordered_indices,
            bridged_variates: vec![vec![0.0; steps]; factors],
        })
    }

    fn transform_sample(&mut self, sample: &[Real], out_seq: &mut [Real]) {
        for (i, indices) in self.ordered_indices.iter().enumerate() {
            self.bridge
                .transform_indexed(|k| sample[indices[k]], &mut self.bridged_variates[i])
                .expect("bridged_variates row length matches BrownianBridge size");
        }
        for step in 0..self.steps {
            let offset = step * self.factors;
            for factor in 0..self.factors {
                out_seq[offset + factor] = self.bridged_variates[factor][step];
            }
        }
    }
}

/// Sobol Brownian-bridge Gaussian sequence generator (`QuantLib::SobolBrownianBridgeRsg`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SobolBrownianBridgeRsg {
    core: BrownianBridgeCore,
    generator: InverseCumulativeRsg<SobolRsg, InverseCumulativeNormal>,
    seq: Sample<Vec<Real>>,
}

impl SobolBrownianBridgeRsg {
    /// Creates a new `SobolBrownianBridgeRsg` with explicit configuration.
    pub fn new(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianGeneratorOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
    ) -> Result<Self> {
        let core = BrownianBridgeCore::new(factors, steps, ordering)?;
        let sobol = SobolRsg::new(factors * steps, seed, direction_integers, true)?;
        let generator = InverseCumulativeRsg::new(sobol);
        Ok(Self {
            core,
            generator,
            seq: Sample::new(vec![0.0; factors * steps], 1.0),
        })
    }

    /// Creates a new `SobolBrownianBridgeRsg` with default ordering `Diagonal`,
    /// `seed = 0`, and `DirectionIntegers::JoeKuoD7` matching C++ defaults.
    pub fn with_factors_and_steps(factors: Size, steps: Size) -> Result<Self> {
        Self::new(
            factors,
            steps,
            SobolBrownianGeneratorOrdering::Diagonal,
            0,
            DirectionIntegers::JoeKuoD7,
        )
    }

    /// Returns the ordered index matrix (`factors x steps`).
    pub fn ordered_indices(&self) -> &[Vec<Size>] {
        &self.core.ordered_indices
    }

    /// Returns the next Brownian-bridge transformed Gaussian sequence.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        let sample = self.generator.next_sequence();
        self.seq.weight = sample.weight;
        self.core
            .transform_sample(&sample.value, &mut self.seq.value);
        &self.seq
    }

    /// Returns the last generated sequence sample.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.seq
    }

    /// Dimensionality (`factors * steps`).
    pub const fn dimension(&self) -> Size {
        self.core.factors * self.core.steps
    }
}

impl SequenceGenerator for SobolBrownianBridgeRsg {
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

/// Burley (2020) scrambled Sobol Brownian-bridge Gaussian sequence generator
/// (`QuantLib::Burley2020SobolBrownianBridgeRsg`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Burley2020SobolBrownianBridgeRsg {
    core: BrownianBridgeCore,
    generator: InverseCumulativeRsg<Burley2020SobolRsg, InverseCumulativeNormal>,
    seq: Sample<Vec<Real>>,
}

impl Burley2020SobolBrownianBridgeRsg {
    /// Creates a new `Burley2020SobolBrownianBridgeRsg` with explicit configuration.
    pub fn new(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianGeneratorOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
        scramble_seed: BigNatural,
    ) -> Result<Self> {
        let core = BrownianBridgeCore::new(factors, steps, ordering)?;
        let sobol =
            Burley2020SobolRsg::new(factors * steps, seed, direction_integers, scramble_seed)?;
        let generator = InverseCumulativeRsg::new(sobol);
        Ok(Self {
            core,
            generator,
            seq: Sample::new(vec![0.0; factors * steps], 1.0),
        })
    }

    /// Creates a new `Burley2020SobolBrownianBridgeRsg` with C++ defaults
    /// (`Diagonal`, `seed = 42`, `DirectionIntegers::JoeKuoD7`, `scramble_seed = 43`).
    pub fn with_factors_and_steps(factors: Size, steps: Size) -> Result<Self> {
        Self::new(
            factors,
            steps,
            SobolBrownianGeneratorOrdering::Diagonal,
            42,
            DirectionIntegers::JoeKuoD7,
            43,
        )
    }

    /// Returns the ordered index matrix (`factors x steps`).
    pub fn ordered_indices(&self) -> &[Vec<Size>] {
        &self.core.ordered_indices
    }

    /// Returns the next Brownian-bridge transformed Gaussian sequence.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        let sample = self.generator.next_sequence();
        self.seq.weight = sample.weight;
        self.core
            .transform_sample(&sample.value, &mut self.seq.value);
        &self.seq
    }

    /// Returns the last generated sequence sample.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.seq
    }

    /// Dimensionality (`factors * steps`).
    pub const fn dimension(&self) -> Size {
        self.core.factors * self.core.steps
    }
}

impl SequenceGenerator for Burley2020SobolBrownianBridgeRsg {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_indices_match_quantlib_schemes() {
        let f = SobolBrownianBridgeRsg::new(
            2,
            3,
            SobolBrownianGeneratorOrdering::Factors,
            42,
            DirectionIntegers::JoeKuoD7,
        )
        .unwrap();
        assert_eq!(f.ordered_indices(), &[vec![0, 1, 2], vec![3, 4, 5]]);

        let s = SobolBrownianBridgeRsg::new(
            2,
            3,
            SobolBrownianGeneratorOrdering::Steps,
            42,
            DirectionIntegers::JoeKuoD7,
        )
        .unwrap();
        assert_eq!(s.ordered_indices(), &[vec![0, 2, 4], vec![1, 3, 5]]);

        let d = SobolBrownianBridgeRsg::with_factors_and_steps(3, 3).unwrap();
        assert_eq!(
            d.ordered_indices(),
            &[vec![0, 2, 5], vec![1, 4, 7], vec![3, 6, 8]]
        );
    }

    #[test]
    fn sobol_and_burley_brownian_bridge_moments() {
        let mut sbb = SobolBrownianBridgeRsg::with_factors_and_steps(2, 4).unwrap();
        assert_eq!(sbb.dimension(), 8);
        let samples = 4095;
        let mut sums = [0.0; 8];
        let mut sq_sums = [0.0; 8];
        for _ in 0..samples {
            let seq = sbb.next_sequence().clone();
            assert_eq!(&seq, sbb.last_sequence());
            for (i, &v) in seq.value.iter().enumerate() {
                sums[i] += v;
                sq_sums[i] += v * v;
            }
        }
        for i in 0..8 {
            let mean = sums[i] / Real::from(samples);
            let var = sq_sums[i] / Real::from(samples) - mean * mean;
            assert!(mean.abs() < 1.0e-12, "dim {i} mean = {mean}");
            assert!((var - 1.0).abs() < 2.0e-2, "dim {i} var = {var}");
        }

        let mut bbb = Burley2020SobolBrownianBridgeRsg::with_factors_and_steps(2, 4).unwrap();
        assert_eq!(bbb.dimension(), 8);
        let mut b_sums = [0.0; 8];
        for _ in 0..samples {
            let seq = bbb.next_sequence().clone();
            for (i, &v) in seq.value.iter().enumerate() {
                b_sums[i] += v;
            }
            assert_eq!(&seq, bbb.last_sequence());
        }
        for (i, &s) in b_sums.iter().enumerate() {
            let mean = s / Real::from(samples);
            assert!(mean.abs() < 5.0e-2, "burley dim {i} mean = {mean}");
        }
    }
}
