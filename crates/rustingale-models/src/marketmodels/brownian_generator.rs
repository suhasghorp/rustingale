//! Incremental Brownian path generators and factories matching
//! `ql/models/marketmodels/browniangenerator.hpp`,
//! `ql/models/marketmodels/browniangenerators/mtbrowniangenerator.{hpp,cpp}`, and
//! `ql/models/marketmodels/browniangenerators/sobolbrowniangenerator.{hpp,cpp}`.

use std::fmt;

use rustingale_core::{BigNatural, Real, Result, Size, ql_require};
use rustingale_math::brownian_bridge::BrownianBridge;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{
    Burley2020SobolRsg, DirectionIntegers, GenericPseudoRandom, InverseCumulativeRsg,
    MersenneTwisterUniformRng, RandomSequenceGenerator, RngTraits, SobolRsg,
};

type MtGaussianRsg = InverseCumulativeRsg<
    RandomSequenceGenerator<MersenneTwisterUniformRng>,
    InverseCumulativeNormal,
>;

/// Incremental Gaussian variate generator across `(factors, steps)` for Monte Carlo
/// and market-model simulations (`QuantLib::BrownianGenerator`).
pub trait BrownianGenerator: Send {
    /// Writes the next step's factor variates into `output` and returns the path weight.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `output.len()` differs from
    /// [`Self::number_of_factors`] or all steps for the current path have been consumed.
    fn next_step(&mut self, output: &mut [Real]) -> Result<Real>;

    /// Advances to the next Monte Carlo path, resets the step cursor, and returns the weight.
    ///
    /// # Errors
    /// Returns an error if underlying sequence generation fails.
    fn next_path(&mut self) -> Result<Real>;

    /// Number of Wiener factors per time step.
    fn number_of_factors(&self) -> Size;

    /// Number of time steps per path.
    fn number_of_steps(&self) -> Size;
}

impl fmt::Debug for dyn BrownianGenerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BrownianGenerator")
            .field("factors", &self.number_of_factors())
            .field("steps", &self.number_of_steps())
            .finish()
    }
}

/// Factory creating [`BrownianGenerator`] instances (`QuantLib::BrownianGeneratorFactory`).
pub trait BrownianGeneratorFactory: Send + Sync {
    /// Creates a [`BrownianGenerator`] configured for `factors` and `steps`.
    ///
    /// # Errors
    /// Returns an error if `factors == 0`, `steps == 0`, or the underlying RNG dimension is
    /// unsupported.
    fn create(&self, factors: Size, steps: Size) -> Result<Box<dyn BrownianGenerator>>;
}

/// Pseudo-random Mersenne Twister [`BrownianGenerator`]
/// (`QuantLib::MTBrownianGenerator`).
#[derive(Debug, Clone)]
pub struct MtBrownianGenerator {
    factors: Size,
    steps: Size,
    last_step: Size,
    generator: MtGaussianRsg,
}

impl MtBrownianGenerator {
    /// Creates a new `MtBrownianGenerator` for `factors`, `steps`, and RNG `seed`.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `factors == 0` or `steps == 0`.
    pub fn new(factors: Size, steps: Size, seed: BigNatural) -> Result<Self> {
        ql_require!(factors > 0, "factors must be positive");
        ql_require!(steps > 0, "steps must be positive");
        let generator = <GenericPseudoRandom<
            MersenneTwisterUniformRng,
            InverseCumulativeNormal,
        > as RngTraits>::make_sequence_generator(factors * steps, seed)?;
        Ok(Self {
            factors,
            steps,
            last_step: 0,
            generator,
        })
    }
}

impl BrownianGenerator for MtBrownianGenerator {
    fn next_step(&mut self, output: &mut [Real]) -> Result<Real> {
        ql_require!(
            output.len() == self.factors,
            "output size ({}) does not match factors ({})",
            output.len(),
            self.factors
        );
        ql_require!(self.last_step < self.steps, "uniform sequence exhausted");
        let current = &self.generator.last_sequence().value;
        let start = self.last_step * self.factors;
        let end = start + self.factors;
        output.copy_from_slice(&current[start..end]);
        self.last_step += 1;
        Ok(1.0)
    }

    fn next_path(&mut self) -> Result<Real> {
        let weight = self.generator.next_sequence().weight;
        self.last_step = 0;
        Ok(weight)
    }

    fn number_of_factors(&self) -> Size {
        self.factors
    }

    fn number_of_steps(&self) -> Size {
        self.steps
    }
}

/// Factory for [`MtBrownianGenerator`] (`QuantLib::MTBrownianGeneratorFactory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MtBrownianGeneratorFactory {
    seed: BigNatural,
}

impl MtBrownianGeneratorFactory {
    /// Creates an `MtBrownianGeneratorFactory` with RNG `seed`.
    #[must_use]
    pub const fn new(seed: BigNatural) -> Self {
        Self { seed }
    }
}

impl BrownianGeneratorFactory for MtBrownianGeneratorFactory {
    fn create(&self, factors: Size, steps: Size) -> Result<Box<dyn BrownianGenerator>> {
        Ok(Box::new(MtBrownianGenerator::new(
            factors, steps, self.seed,
        )?))
    }
}

/// Variate-to-(factor, step) assignment ordering for bridged Sobol Brownian paths
/// (`QuantLib::SobolBrownianGeneratorBase::Ordering`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SobolBrownianOrdering {
    /// Assign lower-discrepancy variates sequentially to earlier factors across all steps.
    Factors,
    /// Assign lower-discrepancy variates sequentially to larger bridge steps across factors.
    Steps,
    /// Diagonal interleaving across factors and bridge steps.
    #[default]
    Diagonal,
}

fn fill_by_factor(factors: Size, steps: Size) -> Vec<Vec<Size>> {
    let mut counter = 0;
    let mut m = vec![vec![0; steps]; factors];
    for row in &mut m {
        for cell in row {
            *cell = counter;
            counter += 1;
        }
    }
    m
}

fn fill_by_step(factors: Size, steps: Size) -> Vec<Vec<Size>> {
    let mut counter = 0;
    let mut m = vec![vec![0; steps]; factors];
    for j in 0..steps {
        for row in &mut m {
            row[j] = counter;
            counter += 1;
        }
    }
    m
}

fn fill_by_diagonal(factors: Size, steps: Size) -> Vec<Vec<Size>> {
    let mut m = vec![vec![0; steps]; factors];
    let mut i0 = 0_usize;
    let mut j0 = 0_usize;
    let mut i = 0_usize;
    let mut j = 0_usize;
    let total = factors * steps;
    for counter in 0..total {
        m[i][j] = counter;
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
    m
}

#[derive(Debug, Clone)]
struct SobolBridgeState {
    factors: Size,
    steps: Size,
    ordering: SobolBrownianOrdering,
    bridge: BrownianBridge,
    last_step: Size,
    ordered_indices: Vec<Vec<Size>>,
    bridged_variates: Vec<Vec<Real>>,
}

impl SobolBridgeState {
    fn new(factors: Size, steps: Size, ordering: SobolBrownianOrdering) -> Result<Self> {
        ql_require!(factors > 0, "factors must be positive");
        ql_require!(steps > 0, "steps must be positive");
        let bridge = BrownianBridge::new(steps)?;
        let ordered_indices = match ordering {
            SobolBrownianOrdering::Factors => fill_by_factor(factors, steps),
            SobolBrownianOrdering::Steps => fill_by_step(factors, steps),
            SobolBrownianOrdering::Diagonal => fill_by_diagonal(factors, steps),
        };
        Ok(Self {
            factors,
            steps,
            ordering,
            bridge,
            last_step: 0,
            ordered_indices,
            bridged_variates: vec![vec![0.0; steps]; factors],
        })
    }

    fn apply_sequence(&mut self, values: &[Real]) -> Result<()> {
        for (i, out_row) in self.bridged_variates.iter_mut().enumerate() {
            let idx_row = &self.ordered_indices[i];
            self.bridge
                .transform_indexed(|k| values[idx_row[k]], out_row)?;
        }
        self.last_step = 0;
        Ok(())
    }

    fn next_step(&mut self, output: &mut [Real]) -> Result<Real> {
        ql_require!(
            output.len() == self.factors,
            "output size ({}) does not match factors ({})",
            output.len(),
            self.factors
        );
        ql_require!(self.last_step < self.steps, "sequence exhausted");
        for (dst, src) in output.iter_mut().zip(self.bridged_variates.iter()) {
            *dst = src[self.last_step];
        }
        self.last_step += 1;
        Ok(1.0)
    }

    fn transform(&self, variates: &[Vec<Real>]) -> Result<Vec<Vec<Real>>> {
        ql_require!(
            variates.len() == self.factors * self.steps,
            "inconsistent variate vector"
        );
        ql_require!(!variates.is_empty(), "variate matrix must not be empty");
        let dim = self.factors * self.steps;
        let n_paths = variates[0].len();
        ql_require!(
            variates.iter().all(|v| v.len() == n_paths),
            "inconsistent variate path count"
        );
        let mut ret = vec![vec![0.0; n_paths * self.steps]; self.factors];
        let mut sample = vec![0.0; dim];
        for (j, _) in variates[0].iter().enumerate() {
            for (s, var) in sample.iter_mut().zip(variates.iter()) {
                *s = var[j];
            }
            let out_start = j * self.steps;
            let out_end = out_start + self.steps;
            for (idx_row, ret_row) in self.ordered_indices.iter().zip(ret.iter_mut()) {
                self.bridge
                    .transform_indexed(|k| sample[idx_row[k]], &mut ret_row[out_start..out_end])?;
            }
        }
        Ok(ret)
    }
}

/// Brownian-bridged Sobol low-discrepancy generator (`QuantLib::SobolBrownianGenerator`).
#[derive(Debug, Clone)]
pub struct SobolBrownianGenerator {
    state: SobolBridgeState,
    generator: InverseCumulativeRsg<SobolRsg, InverseCumulativeNormal>,
}

impl SobolBrownianGenerator {
    /// Creates a `SobolBrownianGenerator` with full configuration.
    ///
    /// # Errors
    /// Returns an error if `factors == 0`, `steps == 0`, or the dimension exceeds the
    /// supported limit for `direction_integers`.
    pub fn new(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
    ) -> Result<Self> {
        let state = SobolBridgeState::new(factors, steps, ordering)?;
        let rsg = SobolRsg::new(factors * steps, seed, direction_integers, true)?;
        let generator =
            InverseCumulativeRsg::with_distribution(rsg, InverseCumulativeNormal::standard());
        Ok(Self { state, generator })
    }

    /// Creates a `SobolBrownianGenerator` with QuantLib defaults
    /// (`seed = 0`, [`DirectionIntegers::Jaeckel`]).
    ///
    /// # Errors
    /// Returns an error if `factors == 0`, `steps == 0`, or `factors * steps > 32`.
    pub fn with_defaults(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianOrdering,
    ) -> Result<Self> {
        Self::new(factors, steps, ordering, 0, DirectionIntegers::Jaeckel)
    }

    /// Variate-index assignment table `(factors x steps)` used for bridging.
    #[must_use]
    pub fn ordered_indices(&self) -> &[Vec<Size>] {
        &self.state.ordered_indices
    }

    /// Ordering strategy used by this generator.
    #[must_use]
    pub const fn ordering(&self) -> SobolBrownianOrdering {
        self.state.ordering
    }

    /// Applies the Brownian bridge transform directly to a pre-generated variate matrix.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `variates.len() != factors * steps`.
    pub fn transform(&self, variates: &[Vec<Real>]) -> Result<Vec<Vec<Real>>> {
        self.state.transform(variates)
    }
}

impl BrownianGenerator for SobolBrownianGenerator {
    fn next_step(&mut self, output: &mut [Real]) -> Result<Real> {
        self.state.next_step(output)
    }

    fn next_path(&mut self) -> Result<Real> {
        let sample = self.generator.next_sequence();
        self.state.apply_sequence(&sample.value)?;
        Ok(sample.weight)
    }

    fn number_of_factors(&self) -> Size {
        self.state.factors
    }

    fn number_of_steps(&self) -> Size {
        self.state.steps
    }
}

/// Factory for [`SobolBrownianGenerator`] (`QuantLib::SobolBrownianGeneratorFactory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SobolBrownianGeneratorFactory {
    ordering: SobolBrownianOrdering,
    seed: BigNatural,
    direction_integers: DirectionIntegers,
}

impl SobolBrownianGeneratorFactory {
    /// Creates a `SobolBrownianGeneratorFactory`.
    #[must_use]
    pub const fn new(
        ordering: SobolBrownianOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
    ) -> Self {
        Self {
            ordering,
            seed,
            direction_integers,
        }
    }

    /// Creates a `SobolBrownianGeneratorFactory` with `seed = 0` and [`DirectionIntegers::Jaeckel`].
    #[must_use]
    pub const fn with_ordering(ordering: SobolBrownianOrdering) -> Self {
        Self::new(ordering, 0, DirectionIntegers::Jaeckel)
    }
}

impl BrownianGeneratorFactory for SobolBrownianGeneratorFactory {
    fn create(&self, factors: Size, steps: Size) -> Result<Box<dyn BrownianGenerator>> {
        Ok(Box::new(SobolBrownianGenerator::new(
            factors,
            steps,
            self.ordering,
            self.seed,
            self.direction_integers,
        )?))
    }
}

/// Brownian-bridged Burley (2020) scrambled Sobol generator
/// (`QuantLib::Burley2020SobolBrownianGenerator`).
#[derive(Debug, Clone)]
pub struct Burley2020SobolBrownianGenerator {
    state: SobolBridgeState,
    generator: InverseCumulativeRsg<Burley2020SobolRsg, InverseCumulativeNormal>,
}

impl Burley2020SobolBrownianGenerator {
    /// Creates a `Burley2020SobolBrownianGenerator`.
    ///
    /// # Errors
    /// Returns an error if `factors == 0`, `steps == 0`, or dimension exceeds limits.
    pub fn new(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
        scramble_seed: BigNatural,
    ) -> Result<Self> {
        let state = SobolBridgeState::new(factors, steps, ordering)?;
        let rsg =
            Burley2020SobolRsg::new(factors * steps, seed, direction_integers, scramble_seed)?;
        let generator =
            InverseCumulativeRsg::with_distribution(rsg, InverseCumulativeNormal::standard());
        Ok(Self { state, generator })
    }

    /// Creates a `Burley2020SobolBrownianGenerator` with QuantLib defaults
    /// (`seed = 42`, [`DirectionIntegers::Jaeckel`], `scramble_seed = 43`).
    ///
    /// # Errors
    /// Returns an error if `factors == 0`, `steps == 0`, or dimension exceeds limits.
    pub fn with_defaults(
        factors: Size,
        steps: Size,
        ordering: SobolBrownianOrdering,
    ) -> Result<Self> {
        Self::new(factors, steps, ordering, 42, DirectionIntegers::Jaeckel, 43)
    }

    /// Variate-index assignment table `(factors x steps)` used for bridging.
    #[must_use]
    pub fn ordered_indices(&self) -> &[Vec<Size>] {
        &self.state.ordered_indices
    }

    /// Ordering strategy used by this generator.
    #[must_use]
    pub const fn ordering(&self) -> SobolBrownianOrdering {
        self.state.ordering
    }

    /// Applies the Brownian bridge transform directly to a pre-generated variate matrix.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `variates.len() != factors * steps`.
    pub fn transform(&self, variates: &[Vec<Real>]) -> Result<Vec<Vec<Real>>> {
        self.state.transform(variates)
    }
}

impl BrownianGenerator for Burley2020SobolBrownianGenerator {
    fn next_step(&mut self, output: &mut [Real]) -> Result<Real> {
        self.state.next_step(output)
    }

    fn next_path(&mut self) -> Result<Real> {
        let sample = self.generator.next_sequence();
        self.state.apply_sequence(&sample.value)?;
        Ok(sample.weight)
    }

    fn number_of_factors(&self) -> Size {
        self.state.factors
    }

    fn number_of_steps(&self) -> Size {
        self.state.steps
    }
}

/// Factory for [`Burley2020SobolBrownianGenerator`]
/// (`QuantLib::Burley2020SobolBrownianGeneratorFactory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Burley2020SobolBrownianGeneratorFactory {
    ordering: SobolBrownianOrdering,
    seed: BigNatural,
    direction_integers: DirectionIntegers,
    scramble_seed: BigNatural,
}

impl Burley2020SobolBrownianGeneratorFactory {
    /// Creates a `Burley2020SobolBrownianGeneratorFactory`.
    #[must_use]
    pub const fn new(
        ordering: SobolBrownianOrdering,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
        scramble_seed: BigNatural,
    ) -> Self {
        Self {
            ordering,
            seed,
            direction_integers,
            scramble_seed,
        }
    }

    /// Creates a `Burley2020SobolBrownianGeneratorFactory` with QuantLib defaults
    /// (`seed = 42`, [`DirectionIntegers::Jaeckel`], `scramble_seed = 43`).
    #[must_use]
    pub const fn with_ordering(ordering: SobolBrownianOrdering) -> Self {
        Self::new(ordering, 42, DirectionIntegers::Jaeckel, 43)
    }
}

impl BrownianGeneratorFactory for Burley2020SobolBrownianGeneratorFactory {
    fn create(&self, factors: Size, steps: Size) -> Result<Box<dyn BrownianGenerator>> {
        Ok(Box::new(Burley2020SobolBrownianGenerator::new(
            factors,
            steps,
            self.ordering,
            self.seed,
            self.direction_integers,
            self.scramble_seed,
        )?))
    }
}
