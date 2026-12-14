//! Copulas and latent-variable models (`ql/experimental/math/`).

mod convolved_student_t;
mod copula;
mod factor_sampler;
mod latent_model;
mod one_factor_copula;

pub use convolved_student_t::BehrensFisherDistribution;
pub use copula::{Copula, GaussianCopulaPolicy, StudentCopulaOrders, StudentCopulaPolicy};
pub use factor_sampler::{
    BoxMullerFactorSampler, FactorSampler, InverseFactorSampler, PolarStudentFactorSampler,
};
pub use latent_model::{FactorIntegration, LatentModel};
pub use one_factor_copula::{FactorDistribution, OneFactorCopulaPolicy, OneFactorDistributions};
