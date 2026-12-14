//! Finite-difference grids, operators, boundary conditions, step conditions,
//! and time-stepping schemes (`ql/methods/finitedifferences/`).

pub mod arithmetic_average_condition;
mod dupire_op;
pub mod meshers;
pub mod operators;
pub mod schemes;
mod simple_storage_condition;
mod simple_swing_condition;
pub mod solvers;
pub mod tridiagonal_operator;
pub mod zabr_op;

pub use arithmetic_average_condition::FdmArithmeticAverageCondition;
pub use dupire_op::FdmDupire1dOp;
pub use meshers::{
    Concentrating1dMesher, ExponentialJump1dMesher, Fdm1dMesher, FdmLinearOpIterator,
    FdmLinearOpLayout, FdmMesher, FdmMesherComposite, Glued1dMesher, Predefined1dMesher,
    Uniform1dMesher, UniformGridMesher, fdm_mesher_integral, fdm_simple_process_1d_mesher,
};
pub use operators::{
    FdmLinearOp, FdmLinearOpComposite, NinePointLinearOp, NthOrderDerivativeOp, TripleBandLinearOp,
    first_derivative_op, second_derivative_op, second_order_mixed_derivative_op,
};
pub use schemes::{
    CraigSneydScheme, CrankNicolsonScheme, DouglasScheme, ExplicitEulerScheme,
    FdmAmericanStepCondition, FdmBackwardSolver, FdmBermudanStepCondition, FdmBoundaryCondition,
    FdmBoundaryConditionSet, FdmBoundarySide, FdmCellAveragingInnerValue, FdmDirichletBoundary,
    FdmInnerValueCalculator, FdmLinearOpHandle, FdmLogInnerValue, FdmScheme, FdmSchemeDesc,
    FdmSchemeType,
    FdmSnapshotCondition, FdmStepConditionComposite, FdmTimeDepDirichletBoundary,
    FdmZeroInnerValue, HundsdorferScheme, ImplicitEulerScheme, ImplicitSolverType,
    MethodOfLinesScheme, ModifiedCraigSneydScheme, TrBDF2Scheme, indices_on_boundary,
};
pub use simple_storage_condition::FdmSimpleStorageCondition;
pub use simple_swing_condition::FdmSimpleSwingCondition;
pub use solvers::{Fdm1DimSolver, Fdm2DimSolver, Fdm3DimSolver, FdmNdimSolver, FdmSolverDesc};
pub use tridiagonal_operator::{
    AmericanCondition, BoundaryConditionSide, DirichletBC, DirichletBc, FiniteDifferenceEvolver,
    FiniteDifferenceModel, MixedScheme, NeumannBC, NeumannBc, NullCondition, StepCondition,
    TridiagonalBoundaryCondition, TridiagonalOperator, TridiagonalTrBdf2, ZeroCondition,
    bsm_operator, d_minus, d_plus, d_plus_d_minus, d_zero,
};
pub use zabr_op::FdmZabrOp;
