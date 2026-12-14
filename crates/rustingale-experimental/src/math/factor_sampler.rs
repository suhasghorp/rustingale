//! Random samples of the factors of a latent model
//! (`QuantLib::LatentModel::FactorSampler`).

use rustingale_core::{BigNatural, Real, Result, ql_require};
use rustingale_math::randomnumbers::{
    BoxMullerGaussianRng, MersenneTwisterUniformRng, PolarStudentTRng, SeedableRng,
    SequenceGenerator, SobolRsg, UniformRng,
};

use super::copula::{Copula, GaussianCopulaPolicy, StudentCopulaPolicy};
use super::latent_model::LatentModel;

/// Draws all the factors of a [`LatentModel`] with the copula `C`.
pub trait FactorSampler<C> {
    /// Fills `factors` with the next sample: the systemic factors of `model`
    /// first, then the idiosyncratic one of each variable.
    ///
    /// # Errors
    /// Returns an error if the sampler was made for another number of
    /// factors, or a random number cannot be turned into a factor.
    fn sample(&mut self, model: &LatentModel<C>, factors: &mut [Real]) -> Result<()>;
}

/// Inverts the distributions of the factors at uniform numbers, one
/// dimension of the sequence for each factor.
#[derive(Debug, Clone)]
pub struct InverseFactorSampler<G = SobolRsg> {
    generator: G,
}

impl<G: SequenceGenerator> InverseFactorSampler<G> {
    /// Sampler on a `generator` of uniform numbers with as many dimensions as
    /// the model has factors.
    pub const fn new(generator: G) -> Self {
        Self { generator }
    }
}

impl<C: Copula, G: SequenceGenerator> FactorSampler<C> for InverseFactorSampler<G> {
    fn sample(&mut self, model: &LatentModel<C>, factors: &mut [Real]) -> Result<()> {
        let uniforms = &self.generator.next_sequence().value;
        ql_require!(
            uniforms.len() == factors.len(),
            "sequence of {} dimensions given for {} factors",
            uniforms.len(),
            factors.len()
        );
        let systemic = model.factor_count();
        for (k, (factor, &u)) in factors.iter_mut().zip(uniforms).enumerate() {
            *factor = if k < systemic {
                model.copula().inverse_cumulative_systemic(u, k)?
            } else {
                model.copula().inverse_cumulative_idiosyncratic(u)?
            };
        }
        Ok(())
    }
}

/// Draws Gaussian factors by the Box-Muller method.
#[derive(Debug, Clone)]
pub struct BoxMullerFactorSampler<R = MersenneTwisterUniformRng> {
    generator: BoxMullerGaussianRng<R>,
}

impl<R: UniformRng> BoxMullerFactorSampler<R> {
    /// Sampler on a `generator` of uniform numbers.
    pub const fn new(generator: R) -> Self {
        Self {
            generator: BoxMullerGaussianRng::new(generator),
        }
    }
}

impl<R: UniformRng> FactorSampler<GaussianCopulaPolicy> for BoxMullerFactorSampler<R> {
    fn sample(
        &mut self,
        _model: &LatentModel<GaussianCopulaPolicy>,
        factors: &mut [Real],
    ) -> Result<()> {
        for factor in factors {
            *factor = self.generator.next().value;
        }
        Ok(())
    }
}

/// Draws Student-t factors by Bailey's polar method.
///
/// C++ starts the generators of all the systemic factors and that of the
/// idiosyncratic ones from the same state, so that with equal orders the
/// first variable's idiosyncratic factor always equals the systemic one, and
/// does not scale the factors to unit variance.
#[derive(Debug, Clone)]
pub struct PolarStudentFactorSampler<R = MersenneTwisterUniformRng> {
    /// One for each systemic factor and one for all the idiosyncratic ones,
    /// with their scales.
    generators: Vec<(PolarStudentTRng<R>, Real)>,
}

impl<R: UniformRng + SeedableRng> PolarStudentFactorSampler<R> {
    /// Sampler for `model`, with uniform numbers from `seed`.
    ///
    /// # Errors
    /// Returns an error if the orders of the factors are not valid.
    pub fn new(model: &LatentModel<StudentCopulaPolicy>, seed: BigNatural) -> Result<Self> {
        let generators = model
            .copula()
            .orders_and_scales()
            .zip(seed..)
            .map(|((order, scale), seed)| {
                Ok((
                    PolarStudentTRng::new(Real::from(order), R::from_seed(seed))?,
                    scale,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self { generators })
    }
}

impl<R: UniformRng> FactorSampler<StudentCopulaPolicy> for PolarStudentFactorSampler<R> {
    fn sample(
        &mut self,
        model: &LatentModel<StudentCopulaPolicy>,
        factors: &mut [Real],
    ) -> Result<()> {
        let systemic = model.factor_count();
        ql_require!(
            self.generators.len() == systemic + 1,
            "sampler for {} systemic factors used for {systemic}",
            self.generators.len() - 1
        );
        for (k, factor) in factors.iter_mut().enumerate() {
            let (generator, scale) = &mut self.generators[k.min(systemic)];
            *factor = generator.next().value * *scale;
        }
        Ok(())
    }
}
