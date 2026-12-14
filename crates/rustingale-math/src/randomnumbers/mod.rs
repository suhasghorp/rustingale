//! Random number and low-discrepancy sequence generators matching `ql/math/randomnumbers/`.

#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod box_muller;
pub mod burley2020_sobol;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod central_limit;
pub mod faure;
pub mod halton;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod inverse_cumulative;
pub mod isotropic_random_walk;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
#[expect(clippy::cast_lossless, reason = "explicit numeric widening")]
#[expect(clippy::manual_memcpy, reason = "direct port of QuantLib array loop")]
#[expect(clippy::if_not_else, reason = "mirrors QuantLib branch order")]
pub mod knuth;
pub mod lattice;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod lecuyer;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod mt19937;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod polar_student_t;
pub mod primitive_polynomials;
pub mod random_sequence_generator;
pub mod randomized_lds;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod ranlux;
pub mod rng_traits;
pub mod seed_generator;
pub mod sobol;
pub mod sobol_brownian_bridge;
pub mod stochastic_collocation;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod xoshiro256starstar;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod ziggurat;
#[expect(
    clippy::should_implement_trait,
    reason = "mirrors QuantLib next() method"
)]
pub mod ziggurat_gaussian;

use crate::distributions::{
    InverseCumulativeNormal, MaddockInverseCumulativeNormal, MoroInverseCumulativeNormal,
};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Size};

/// Interface for 1-D uniform random number generators.
pub trait UniformRng {
    /// Returns a weighted uniform sample in `(0, 1)` (or `[0, 1)`).
    fn next(&mut self) -> Sample<Real>;

    /// Returns a uniform random variate in `(0, 1)` (or `[0, 1)`).
    fn next_real(&mut self) -> Real;
}

/// Interface for 32-bit unsigned integer uniform random number generators.
pub trait UniformInt32Rng {
    /// Returns a random 32-bit unsigned integer.
    fn next_int32(&mut self) -> u32;
}

/// Interface for 64-bit unsigned integer uniform random number generators.
pub trait UniformInt64Rng: UniformRng {
    /// Returns a random 64-bit unsigned integer.
    fn next_int64(&mut self) -> u64;
}

/// Interface for 1-D seedable random number generators.
pub trait SeedableRng {
    /// Constructs an instance from `seed` (drawing a random seed if `seed == 0`).
    fn from_seed(seed: BigNatural) -> Self;
}

/// Interface for multi-dimensional random or low-discrepancy sequence generators.
pub trait SequenceGenerator {
    /// Advances and returns the next sequence sample.
    fn next_sequence(&mut self) -> &Sample<Vec<Real>>;

    /// Returns the last generated sequence sample.
    fn last_sequence(&self) -> &Sample<Vec<Real>>;

    /// Dimensionality of generated sequences.
    fn dimension(&self) -> Size;
}

/// Interface for inverse cumulative distribution functions (`QuantLib::InverseCumulative*`).
pub trait InverseCumulative {
    /// Evaluates $F^{-1}(x)$ for $x \in (0, 1)$.
    fn value(&self, x: Real) -> Real;
}

impl InverseCumulative for InverseCumulativeNormal {
    #[inline]
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}

impl InverseCumulative for MoroInverseCumulativeNormal {
    #[inline]
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}

impl InverseCumulative for MaddockInverseCumulativeNormal {
    #[inline]
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}

/// Interface for 1-D standard normal Gaussian random number generators.
pub trait GaussianRng {
    /// Returns the next sample from the standard normal distribution `N(0, 1)`.
    fn next(&mut self) -> Sample<Real>;
}

impl<RNG: UniformRng> GaussianRng for box_muller::BoxMullerGaussianRng<RNG> {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }
}

impl<RNG: UniformRng> GaussianRng for central_limit::CentralLimitGaussianRng<RNG> {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }
}

impl<RNG: UniformInt64Rng> GaussianRng for ziggurat_gaussian::ZigguratGaussianRng<RNG> {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }
}

impl<RNG: UniformRng, IC: InverseCumulative> GaussianRng
    for inverse_cumulative::InverseCumulativeRng<RNG, IC>
{
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }
}

pub use box_muller::BoxMullerGaussianRng;
pub use burley2020_sobol::Burley2020SobolRsg;
pub use central_limit::{CLGaussianRng, CentralLimitGaussianRng};
pub use faure::FaureRsg;
pub use halton::HaltonRsg;
pub use inverse_cumulative::{InverseCumulativeRng, InverseCumulativeRsg};
pub use isotropic_random_walk::{IsotropicRandomWalk, StepLength};
pub use knuth::KnuthUniformRng;
pub use lattice::{LatticeRsg, LatticeRule, LatticeRuleType};
pub use lecuyer::LecuyerUniformRng;
pub use mt19937::MersenneTwisterUniformRng;
pub use polar_student_t::PolarStudentTRng;
pub use primitive_polynomials::{N_MAX_DEGREE, PPMT_MAX_DIM, PRIMITIVE_POLYNOMIALS};
pub use random_sequence_generator::RandomSequenceGenerator;
pub use randomized_lds::RandomizedLDS;
pub use ranlux::{Ranlux3UniformRng, Ranlux4UniformRng, Ranlux64Base01, Ranlux64UniformRng};
pub use rng_traits::{
    GenericLowDiscrepancy, GenericPseudoRandom, InverseCumulativePoisson, LowDiscrepancy,
    MakeUniformSequence, PoissonPseudoRandom, PseudoRandom, RngTraits,
};
pub use seed_generator::SeedGenerator;
pub use sobol::{DirectionIntegers, SobolRsg};
pub use sobol_brownian_bridge::{
    Burley2020SobolBrownianBridgeRsg, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
pub use stochastic_collocation::StochasticCollocationInvCDF;
pub use xoshiro256starstar::Xoshiro256StarStarUniformRng;
pub use ziggurat::ZigguratRng;
pub use ziggurat_gaussian::ZigguratGaussianRng;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::InverseCumulativeNormal;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_types_are_send_sync() {
        assert_send_sync::<DirectionIntegers>();
        assert_send_sync::<SobolRsg>();
        assert_send_sync::<Burley2020SobolRsg>();
        assert_send_sync::<HaltonRsg>();
        assert_send_sync::<FaureRsg>();
        assert_send_sync::<RandomizedLDS<SobolRsg>>();
        assert_send_sync::<SobolBrownianGeneratorOrdering>();
        assert_send_sync::<SobolBrownianBridgeRsg>();
        assert_send_sync::<Burley2020SobolBrownianBridgeRsg>();
        assert_send_sync::<PseudoRandom>();
        assert_send_sync::<PoissonPseudoRandom>();
        assert_send_sync::<LowDiscrepancy>();
        assert_send_sync::<InverseCumulativePoisson>();
        assert_send_sync::<StochasticCollocationInvCDF>();
        assert_send_sync::<InverseCumulativeRsg<SobolRsg, InverseCumulativeNormal>>();
    }
}
