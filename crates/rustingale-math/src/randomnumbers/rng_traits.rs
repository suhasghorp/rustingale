//! Random-number generation traits and policies matching
//! `ql/math/randomnumbers/rngtraits.hpp`.

use crate::distributions::InverseCumulativeNormal;
use crate::functions::factorial::Factorial;
use crate::randomnumbers::{
    Burley2020SobolRsg, HaltonRsg, InverseCumulative, InverseCumulativeRng, InverseCumulativeRsg,
    MersenneTwisterUniformRng, RandomSequenceGenerator, SeedableRng, SequenceGenerator, SobolRsg,
    UniformRng,
};
use rustingale_core::{BigNatural, QL_MAX_REAL, Real, Result, Size, ql_require};
use std::marker::PhantomData;

/// Inverse cumulative Poisson distribution (`QuantLib::InverseCumulativePoisson`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseCumulativePoisson {
    lambda: Real,
}

impl Default for InverseCumulativePoisson {
    fn default() -> Self {
        Self { lambda: 1.0 }
    }
}

impl InverseCumulativePoisson {
    /// Creates an `InverseCumulativePoisson` with rate `lambda > 0.0`.
    pub fn new(lambda: Real) -> Result<Self> {
        ql_require!(lambda > 0.0, "lambda must be positive");
        Ok(Self { lambda })
    }

    /// Rate parameter $\lambda$.
    pub const fn lambda(&self) -> Real {
        self.lambda
    }

    /// Evaluates the inverse cumulative Poisson distribution at `x` in `[0, 1]`.
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    pub fn value(&self, x: Real) -> Real {
        assert!(
            (0.0..=1.0).contains(&x),
            "Inverse cumulative Poisson distribution is only defined on the interval [0,1]"
        );
        if x == 1.0 {
            return QL_MAX_REAL;
        }
        if x == 0.0 {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut index = 0u32;
        while x > sum {
            sum += self.calc_summand(index);
            index += 1;
        }
        f64::from(index - 1)
    }

    fn calc_summand(self, index: u32) -> Real {
        (-self.lambda).exp() * self.lambda.powi(index as i32) / Factorial::get(index)
    }
}

impl InverseCumulative for InverseCumulativePoisson {
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}

/// Uniform sequence generator constructible from `(dimension, seed)`.
pub trait MakeUniformSequence: SequenceGenerator + Sized {
    /// Constructs a uniform sequence generator for `dimension` and `seed`.
    fn make_uniform_sequence(dimension: Size, seed: BigNatural) -> Result<Self>;
}

impl<RNG: UniformRng + SeedableRng> MakeUniformSequence for RandomSequenceGenerator<RNG> {
    fn make_uniform_sequence(dimension: Size, seed: BigNatural) -> Result<Self> {
        Self::from_seed(dimension, seed)
    }
}

impl MakeUniformSequence for SobolRsg {
    fn make_uniform_sequence(dimension: Size, seed: BigNatural) -> Result<Self> {
        Self::with_seed(dimension, seed)
    }
}

impl MakeUniformSequence for Burley2020SobolRsg {
    fn make_uniform_sequence(dimension: Size, seed: BigNatural) -> Result<Self> {
        Self::with_seed(dimension, seed)
    }
}

impl MakeUniformSequence for HaltonRsg {
    fn make_uniform_sequence(dimension: Size, seed: BigNatural) -> Result<Self> {
        Self::with_seed(dimension, seed)
    }
}

/// Policy trait defining a sequence generator family (`QuantLib::PseudoRandom` / `LowDiscrepancy`).
pub trait RngTraits {
    /// Underlying uniform sequence generator type.
    type Ursg: MakeUniformSequence;
    /// Inverse cumulative distribution transformer type.
    type Ic: InverseCumulative;

    /// Whether Monte Carlo error estimates are statistically valid for this generator family.
    const ALLOWS_ERROR_ESTIMATE: bool;

    /// Builds a transformed sequence generator using the default inverse cumulative instance.
    fn make_sequence_generator(
        dimension: Size,
        seed: BigNatural,
    ) -> Result<InverseCumulativeRsg<Self::Ursg, Self::Ic>>
    where
        Self::Ic: Default,
    {
        let g = Self::Ursg::make_uniform_sequence(dimension, seed)?;
        Ok(InverseCumulativeRsg::new(g))
    }

    /// Builds a transformed sequence generator using an explicit inverse cumulative instance `ic`.
    fn make_sequence_generator_with_ic(
        dimension: Size,
        seed: BigNatural,
        ic: Self::Ic,
    ) -> Result<InverseCumulativeRsg<Self::Ursg, Self::Ic>> {
        let g = Self::Ursg::make_uniform_sequence(dimension, seed)?;
        Ok(InverseCumulativeRsg::with_distribution(g, ic))
    }
}

/// Generic pseudo-random traits (`QuantLib::GenericPseudoRandom<URNG, IC>`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericPseudoRandom<URNG, IC>(PhantomData<(URNG, IC)>);

impl<URNG, IC> GenericPseudoRandom<URNG, IC>
where
    URNG: UniformRng + SeedableRng,
    IC: InverseCumulative,
{
    /// Whether error estimates are allowed (`true` for pseudo-random sequences).
    pub const ALLOWS_ERROR_ESTIMATE: bool = true;

    /// Creates a 1-D inverse-cumulative RNG using `seed` and `IC::default()`.
    pub fn make_rng(seed: BigNatural) -> InverseCumulativeRng<URNG, IC>
    where
        IC: Default,
    {
        InverseCumulativeRng::new(URNG::from_seed(seed))
    }

    /// Creates a sequence generator of `dimension` using `seed` and `IC::default()`.
    pub fn make_sequence_generator(
        dimension: Size,
        seed: BigNatural,
    ) -> Result<InverseCumulativeRsg<RandomSequenceGenerator<URNG>, IC>>
    where
        IC: Default,
    {
        <Self as RngTraits>::make_sequence_generator(dimension, seed)
    }

    /// Creates a sequence generator of `dimension` using `seed` and an explicit `ic`.
    pub fn make_sequence_generator_with_ic(
        dimension: Size,
        seed: BigNatural,
        ic: IC,
    ) -> Result<InverseCumulativeRsg<RandomSequenceGenerator<URNG>, IC>> {
        <Self as RngTraits>::make_sequence_generator_with_ic(dimension, seed, ic)
    }
}

impl<URNG, IC> RngTraits for GenericPseudoRandom<URNG, IC>
where
    URNG: UniformRng + SeedableRng,
    IC: InverseCumulative,
{
    type Ursg = RandomSequenceGenerator<URNG>;
    type Ic = IC;
    const ALLOWS_ERROR_ESTIMATE: bool = true;
}

/// Generic low-discrepancy traits (`QuantLib::GenericLowDiscrepancy<URSG, IC>`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericLowDiscrepancy<URSG, IC>(PhantomData<(URSG, IC)>);

impl<URSG, IC> GenericLowDiscrepancy<URSG, IC>
where
    URSG: MakeUniformSequence,
    IC: InverseCumulative,
{
    /// Whether error estimates are allowed (`false` for deterministic low-discrepancy sequences).
    pub const ALLOWS_ERROR_ESTIMATE: bool = false;

    /// Creates a sequence generator of `dimension` using `seed` and `IC::default()`.
    pub fn make_sequence_generator(
        dimension: Size,
        seed: BigNatural,
    ) -> Result<InverseCumulativeRsg<URSG, IC>>
    where
        IC: Default,
    {
        <Self as RngTraits>::make_sequence_generator(dimension, seed)
    }

    /// Creates a sequence generator of `dimension` using `seed` and an explicit `ic`.
    pub fn make_sequence_generator_with_ic(
        dimension: Size,
        seed: BigNatural,
        ic: IC,
    ) -> Result<InverseCumulativeRsg<URSG, IC>> {
        <Self as RngTraits>::make_sequence_generator_with_ic(dimension, seed, ic)
    }
}

impl<URSG, IC> RngTraits for GenericLowDiscrepancy<URSG, IC>
where
    URSG: MakeUniformSequence,
    IC: InverseCumulative,
{
    type Ursg = URSG;
    type Ic = IC;
    const ALLOWS_ERROR_ESTIMATE: bool = false;
}

/// Default traits for pseudo-random number generation (`QuantLib::PseudoRandom`).
pub type PseudoRandom = GenericPseudoRandom<MersenneTwisterUniformRng, InverseCumulativeNormal>;

/// Traits for Poisson-distributed pseudo-random number generation
/// (`QuantLib::PoissonPseudoRandom`).
pub type PoissonPseudoRandom =
    GenericPseudoRandom<MersenneTwisterUniformRng, InverseCumulativePoisson>;

/// Default traits for low-discrepancy sequence generation (`QuantLib::LowDiscrepancy`).
pub type LowDiscrepancy = GenericLowDiscrepancy<SobolRsg, InverseCumulativeNormal>;
