//! Special mathematical functions matching top-level `ql/math/*.{hpp,cpp}`
//! and `ql/math/distributions/gammadistribution.{hpp,cpp}`.

pub mod abcd;
pub mod bernstein;
pub mod beta;
pub mod bspline;
pub mod expm1;
pub mod factorial;
pub mod gamma;
pub mod incomplete_gamma;
pub mod kernel_functions;
pub mod modified_bessel;
pub mod pascal_triangle;
pub mod polynomial;
pub mod prime_numbers;
pub mod quadratic;
pub mod richardson_extrapolation;
pub mod transformed_grid;

pub use abcd::AbcdMathFunction;
pub use bernstein::BernsteinPolynomial;
pub use beta::{
    DEFAULT_BETA_ACCURACY, DEFAULT_BETA_MAX_ITERATION, beta, beta_continued_fraction,
    beta_function, incomplete_beta, incomplete_beta_default, incomplete_beta_function,
};
pub use bspline::BSpline;
pub use expm1::{expm1, log1p};
pub use factorial::Factorial;
pub use gamma::{CumulativeGammaDistribution, GammaFunction, gamma, ln_gamma};
pub use incomplete_gamma::{
    DEFAULT_INCOMPLETE_GAMMA_ACCURACY, DEFAULT_INCOMPLETE_GAMMA_MAX_ITERATION,
    incomplete_gamma_function, incomplete_gamma_function_continued_fraction_repr,
    incomplete_gamma_function_default, incomplete_gamma_function_series_repr,
};
pub use kernel_functions::{GaussianKernel, KernelFunction};
pub use modified_bessel::{
    ExponentiallyWeightedBesselI, ModifiedBesselArg, modified_bessel_function_i,
    modified_bessel_function_i_exponentially_weighted, modified_bessel_function_k,
    modified_bessel_function_k_exponentially_weighted,
};
pub use pascal_triangle::PascalTriangle;
pub use polynomial::PolynomialFunction;
pub use prime_numbers::PrimeNumbers;
pub use quadratic::Quadratic;
pub use richardson_extrapolation::RichardsonExtrapolation;
pub use transformed_grid::{LogGrid, TransformedGrid};
