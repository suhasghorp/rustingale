//! Lattice methods, finite-difference solvers, Monte Carlo engines, and core
//! stochastic process abstractions for Rustingale (`ql/methods/`).
//!
//! # Examples
//!
//! ```
//! use rustingale_math::Array;
//! use rustingale_methods::TridiagonalOperator;
//!
//! let mut op = TridiagonalOperator::identity(4)?;
//! op.set_mid_rows(-1.0, 2.0, -1.0)?;
//! let rhs = Array::from_elem(4, 1.0);
//! let sol = op.solve_for(&rhs)?;
//! assert_eq!(sol.len(), 4);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod finitedifferences;
pub mod lattices;
pub mod montecarlo;
pub mod stochastic_process;

pub use finitedifferences::{
    AmericanCondition, BoundaryConditionSide, Concentrating1dMesher, CraigSneydScheme,
    CrankNicolsonScheme, DirichletBC, DirichletBc, DouglasScheme, ExplicitEulerScheme,
    ExponentialJump1dMesher, Fdm1dMesher, FdmAmericanStepCondition, FdmBackwardSolver,
    FdmBoundaryCondition, FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary,
    FdmDupire1dOp, FdmInnerValueCalculator, FdmLinearOp, FdmLinearOpComposite, FdmLinearOpHandle,
    FdmLinearOpIterator, FdmLinearOpLayout, FdmLogInnerValue, FdmMesher, FdmMesherComposite,
    FdmScheme, FdmSchemeDesc,
    FdmSchemeType, FdmSnapshotCondition, FdmStepConditionComposite, FiniteDifferenceEvolver,
    FiniteDifferenceModel, Glued1dMesher, HundsdorferScheme, ImplicitEulerScheme,
    ImplicitSolverType, MethodOfLinesScheme, MixedScheme, ModifiedCraigSneydScheme, NeumannBC,
    NeumannBc, NinePointLinearOp, NthOrderDerivativeOp, NullCondition, Predefined1dMesher,
    StepCondition, TrBDF2Scheme, TridiagonalBoundaryCondition, TridiagonalOperator,
    TridiagonalTrBdf2, TripleBandLinearOp, Uniform1dMesher, UniformGridMesher, ZeroCondition,
    bsm_operator, d_minus, d_plus, d_plus_d_minus, d_zero, fdm_mesher_integral,
    first_derivative_op, indices_on_boundary, second_derivative_op,
    second_order_mixed_derivative_op,
};
pub use lattices::{
    AdditiveEQPBinomialTree, AssetState, BlackScholesLattice, Branching, CoxRossRubinstein,
    DiscretizedAsset, DiscretizedAssetHandle, DiscretizedDiscountBond, DiscretizedOption,
    ExtendedAdditiveEQPBinomialTree, ExtendedCoxRossRubinstein, ExtendedJarrowRudd, ExtendedJoshi4,
    ExtendedLeisenReimer, ExtendedTian, ExtendedTrigeorgis, JarrowRudd, Joshi4, Lattice,
    LeisenReimer, Tian, Tree, TreeLattice, TreeLattice2D, TreeLatticeModel, Trigeorgis,
    TrinomialTree,
};
pub use montecarlo::{
    BasisFunction, EarlyExercisePathPricer, LongstaffSchwartzPathPricer, LsmBasisSystem,
    MonteCarloModel, MultiPath, MultiPathGenerator, Path, PathGenerator, PathPricer, PathSource,
    PolynomialType,
};
pub use stochastic_process::{
    Discretization, Discretization1D, EndEulerDiscretization, EulerDiscretization,
    Process1DAdapter, StochasticProcess, StochasticProcess1D,
};
