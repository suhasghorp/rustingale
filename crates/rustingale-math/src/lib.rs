//! Numerical mathematics, linear algebra, solvers, interpolations, integration,
//! optimization, distributions, statistics, and random number generators for Rustingale.

pub mod array;
pub mod autocovariance;
pub mod brownian_bridge;
pub mod copulas;
pub mod distributions;
pub mod error_function;
pub mod fft;
pub mod functions;
pub mod integrals;
pub mod interpolations;
pub mod linear_least_squares;
pub mod matrix;
pub mod matrix_utilities;
pub mod numerical_differentiation;
pub mod ode;
pub mod optimization;
pub mod randomnumbers;
pub mod solvers1d;
pub mod statistics;

pub use nalgebra;
pub use num_complex;

pub use array::{Array, dot_product, norm2};
pub use brownian_bridge::BrownianBridge;
pub use distributions::{
    BivariateCumulativeNormalDistribution, CumulativeChiSquareDistribution,
    CumulativeGammaDistribution, CumulativeNormalDistribution, GammaFunction, GaussianDistribution,
    InvCumulativeNormalDistribution, InverseCumulativeNormal, MaddockCumulativeNormal,
    MaddockInverseCumulativeNormal, MoroInverseCumulativeNormal, NormalDistribution,
    StudentDistribution,
};
pub use error_function::{ErrorFunction, erf};
pub use fft::FastFourierTransform;
pub use functions::{
    AbcdMathFunction, BSpline, BernsteinPolynomial, Factorial, GaussianKernel, KernelFunction,
    PascalTriangle, PolynomialFunction, PrimeNumbers, Quadratic, RichardsonExtrapolation, beta,
    incomplete_beta, incomplete_gamma_function,
};
pub use integrals::{
    GaussHermiteIntegration, GaussKronrodAdaptive, GaussLaguerreIntegration,
    GaussLegendreIntegration, GaussLobattoIntegral, Integrator, SimpsonIntegral, TrapezoidIntegral,
};
pub use interpolations::{
    AbcdInterpolation, BackwardFlat, BackwardFlatInterpolation, Bicubic, BicubicSpline, Bilinear,
    BilinearInterpolation, BoundaryCondition, Cubic, CubicInterpolation, CubicNaturalSpline,
    Extrapolator, ForwardFlat, ForwardFlatInterpolation, Interpolation, Interpolation2D, Linear,
    LinearInterpolation, LogCubic, LogCubicInterpolation, LogLinear, LogLinearInterpolation,
    SabrInterpolation,
};
pub use linear_least_squares::{GeneralLinearLeastSquares, LinearRegression};
pub use matrix::{Matrix, determinant, inverse, outer_product, transpose};
pub use matrix_utilities::{
    CholeskyMode, CsrMatrix, Pivot, SalvagingAlgorithm, Svd, cholesky_decomposition,
    cholesky_decomposition_with, pseudo_sqrt, qr_decomposition, qr_decomposition_with, qr_solve,
    qr_solve_with,
};
pub use numerical_differentiation::{NumericalDifferentiation, Scheme};
pub use ode::AdaptiveRungeKutta;
pub use optimization::{
    BFGS, Bfgs, BoundaryConstraint, ConjugateGradient, Constraint, CostFunction, EndCriteria,
    EndCriteriaType, LevenbergMarquardt, NoConstraint, OptimizationMethod, PositiveConstraint,
    Problem, Simplex,
};
pub use randomnumbers::{
    HaltonRsg, MersenneTwisterUniformRng, SeedGenerator, SobolRsg, Xoshiro256StarStarUniformRng,
};
pub use solvers1d::{
    Bisection, Brent, DerivSolver1D, FalsePosition, FiniteDifferenceNewtonSafe, Halley, Newton,
    NewtonSafe, Ridder, Secant, Solver1D,
};
pub use statistics::{
    ConvergenceStatistics, GeneralStatistics, Histogram, IncrementalStatistics, RiskStatistics,
    Sample, SequenceStatistics, Statistics,
};
