//! Matrix decompositions, factorizations, and linear solvers matching `ql/math/matrixutilities/`.

pub mod basis_incomplete_ordered;
pub mod bicgstab;
pub mod cholesky;
pub mod expm;
pub mod factor_reduction;
pub mod get_covariance;
pub mod gmres;
pub mod householder;
pub mod moore_penrose;
pub mod pseudo_sqrt;
pub mod qr;
pub mod sparse_matrix;
pub mod svd;
pub mod symmetric_schur;
pub mod tap_correlations;
pub mod tqr_eigen;

pub use basis_incomplete_ordered::{
    BasisIncompleteOrdered, OrthogonalProjections, orthogonal_project,
};
pub use bicgstab::{BiCGStab, BiCGStabResult, BiCGstab};
pub use cholesky::{
    CholeskyMode, cholesky_decomposition, cholesky_decomposition_with, cholesky_solve_for,
};
pub use expm::expm;
pub use factor_reduction::factor_reduction;
pub use get_covariance::{
    CovarianceDecomposition, DEFAULT_COVARIANCE_TOLERANCE, correlation, covariance,
    covariance_with_tolerance, get_correlation, get_covariance, get_covariance_with_tolerance,
};
pub use gmres::{GMRES, GMRESResult, Gmres, GmresResult};
pub use householder::{HouseholderReflection, HouseholderTransformation};
pub use moore_penrose::moore_penrose_inverse;
pub use pseudo_sqrt::{SalvagingAlgorithm, pseudo_sqrt, rank_reduced_sqrt};
pub use qr::{Pivot, qr_decomposition, qr_decomposition_with, qr_solve, qr_solve_with};
pub use sparse_matrix::{
    CsrMatrix, SparseILUPreconditioner, SparseIluPreconditioner, SparseMatrix, prod,
};
pub use svd::{SVD, Svd};
pub use symmetric_schur::SymmetricSchurDecomposition;
pub use tap_correlations::{
    FrobeniusCostFunction, lmm_triangular_angles_parametrization,
    lmm_triangular_angles_parametrization_unconstrained, triangular_angles_parametrization,
    triangular_angles_parametrization_rank_three,
    triangular_angles_parametrization_rank_three_vectorial,
    triangular_angles_parametrization_unconstrained,
};
pub use tqr_eigen::{
    EigenVectorCalculation, EigenvectorRetrieval, ShiftStrategy, TqrEigenDecomposition,
};
