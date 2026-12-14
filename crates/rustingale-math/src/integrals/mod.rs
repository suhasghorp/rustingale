//! Numerical integration and Gaussian quadratures matching `ql/math/integrals/`
//! and `ql/experimental/math/` integral/polynomial modules.

pub mod decaying_fourier;
pub mod discrete;
pub mod exp_sinh;
pub mod exponential;
pub mod filon;
pub mod gauss_laguerre_cosine;
pub mod gauss_lobatto;
pub mod gaussian_noncentral_chisquared;
pub mod gaussian_orthogonal_polynomial;
pub mod gaussian_quadratures;
pub mod integrator;
pub mod kronrod;
pub mod moment_based;
pub mod multidimensional;
pub mod piecewise;
pub mod segment;
pub mod simpson;
pub mod tanh_sinh;
pub mod trapezoid;
pub mod two_dimensional;

pub use decaying_fourier::DecayingFourierIntegral;
pub use discrete::{
    DiscreteSimpsonIntegral, DiscreteSimpsonIntegrator, DiscreteTrapezoidIntegral,
    DiscreteTrapezoidIntegrator,
};
pub use exp_sinh::ExpSinhIntegral;
pub use exponential::{Expint, M_EULER_MASCHERONI, ci, ci_complex, e1, ei, si, si_complex};
pub use filon::{FilonIntegral, FilonType};
pub use gauss_laguerre_cosine::{GaussLaguerreCosinePolynomial, GaussLaguerreSinePolynomial};
pub use gauss_lobatto::GaussLobattoIntegral;
pub use gaussian_noncentral_chisquared::{
    GaussNonCentralChiSquaredPolynomial, non_central_chi_squared_pdf,
};
pub use gaussian_orthogonal_polynomial::{
    GaussChebyshev2ndPolynomial, GaussChebyshevPolynomial, GaussGegenbauerPolynomial,
    GaussHermitePolynomial, GaussHyperbolicPolynomial, GaussJacobiPolynomial,
    GaussLaguerrePolynomial, GaussLegendrePolynomial, GaussianOrthogonalPolynomial,
};
pub use gaussian_quadratures::{
    GaussChebyshev2ndIntegration, GaussChebyshev2ndIntegrator, GaussChebyshevIntegration,
    GaussChebyshevIntegrator, GaussGegenbauerIntegration, GaussHermiteIntegration,
    GaussHyperbolicIntegration, GaussJacobiIntegration, GaussLaguerreIntegration,
    GaussLegendreIntegration, GaussLegendreIntegrator, GaussianQuadrature,
    GaussianQuadratureIntegrator, MultiDimGaussianIntegration, TabulatedGaussLegendre,
};
pub use integrator::{IntegrationResult, Integrator};
pub use kronrod::{GaussKronrodAdaptive, GaussKronrodNonAdaptive};
pub use moment_based::{MomentBasedGaussianPolynomial, MomentProvider};
pub use multidimensional::{GaussianQuadMultidimIntegrator, MultidimIntegral};
pub use piecewise::{PiecewiseFunction, PiecewiseIntegral, piecewise_function};
pub use segment::SegmentIntegral;
pub use simpson::SimpsonIntegral;
pub use tanh_sinh::TanhSinhIntegral;
pub use trapezoid::{
    DefaultPolicy, IntegrationPolicy, MidPoint, MidPointPolicy, TrapezoidIntegral,
};
pub use two_dimensional::TwoDimensionalIntegral;
