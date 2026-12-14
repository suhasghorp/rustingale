//! Compile-time Send + Sync verification for all public rustingale-methods types and traits.

use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{
    InverseCumulativeRsg, MersenneTwisterUniformRng, RandomSequenceGenerator,
};
use rustingale_methods::{
    AdditiveEQPBinomialTree, AmericanCondition, AssetState, BlackScholesLattice,
    BoundaryConditionSide, Branching, Concentrating1dMesher, CoxRossRubinstein, CraigSneydScheme,
    CrankNicolsonScheme, DirichletBc, Discretization, Discretization1D, DiscretizedAsset,
    DiscretizedDiscountBond, DiscretizedOption, DouglasScheme, EndEulerDiscretization,
    EulerDiscretization, ExplicitEulerScheme, ExponentialJump1dMesher,
    ExtendedAdditiveEQPBinomialTree, ExtendedCoxRossRubinstein, ExtendedJarrowRudd, ExtendedJoshi4,
    ExtendedLeisenReimer, ExtendedTian, ExtendedTrigeorgis, Fdm1dMesher, FdmAmericanStepCondition,
    FdmBackwardSolver, FdmBoundaryCondition, FdmBoundaryConditionSet, FdmBoundarySide,
    FdmDirichletBoundary, FdmInnerValueCalculator, FdmLinearOp, FdmLinearOpComposite,
    FdmLinearOpIterator, FdmLinearOpLayout, FdmLogInnerValue, FdmMesher, FdmMesherComposite,
    FdmScheme, FdmSchemeDesc, FdmSchemeType, FdmSnapshotCondition, FdmStepConditionComposite,
    FiniteDifferenceEvolver, FiniteDifferenceModel, HundsdorferScheme, ImplicitEulerScheme,
    ImplicitSolverType, JarrowRudd, Joshi4, Lattice, LeisenReimer, LongstaffSchwartzPathPricer,
    LsmBasisSystem, MethodOfLinesScheme, MixedScheme, ModifiedCraigSneydScheme, MonteCarloModel,
    MultiPath, MultiPathGenerator, NeumannBc, NinePointLinearOp, NthOrderDerivativeOp,
    NullCondition, Path, PathGenerator, PolynomialType, Predefined1dMesher, Process1DAdapter,
    StepCondition, StochasticProcess, StochasticProcess1D, Tian, TrBDF2Scheme, Tree, TreeLattice,
    TreeLattice2D, TridiagonalBoundaryCondition, TridiagonalOperator, Trigeorgis, TrinomialTree,
    TripleBandLinearOp, Uniform1dMesher, UniformGridMesher,
};

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn all_public_ql_methods_types_are_send_sync() {
    type Rsg = InverseCumulativeRsg<
        RandomSequenceGenerator<MersenneTwisterUniformRng>,
        InverseCumulativeNormal,
    >;
    assert_send_sync::<dyn Discretization>();
    assert_send_sync::<dyn Discretization1D>();
    assert_send_sync::<EulerDiscretization>();
    assert_send_sync::<EndEulerDiscretization>();
    assert_send_sync::<dyn StochasticProcess>();
    assert_send_sync::<dyn StochasticProcess1D>();
    assert_send_sync::<Process1DAdapter>();

    assert_send_sync::<dyn Tree>();
    assert_send_sync::<JarrowRudd>();
    assert_send_sync::<CoxRossRubinstein>();
    assert_send_sync::<AdditiveEQPBinomialTree>();
    assert_send_sync::<Trigeorgis>();
    assert_send_sync::<Tian>();
    assert_send_sync::<LeisenReimer>();
    assert_send_sync::<Joshi4>();
    assert_send_sync::<ExtendedJarrowRudd>();
    assert_send_sync::<ExtendedCoxRossRubinstein>();
    assert_send_sync::<ExtendedAdditiveEQPBinomialTree>();
    assert_send_sync::<ExtendedTrigeorgis>();
    assert_send_sync::<ExtendedTian>();
    assert_send_sync::<ExtendedLeisenReimer>();
    assert_send_sync::<ExtendedJoshi4>();
    assert_send_sync::<Branching>();
    assert_send_sync::<TrinomialTree>();
    assert_send_sync::<AssetState>();
    assert_send_sync::<dyn DiscretizedAsset>();
    assert_send_sync::<DiscretizedDiscountBond>();
    assert_send_sync::<DiscretizedOption>();
    assert_send_sync::<dyn Lattice>();
    assert_send_sync::<TreeLattice<BlackScholesLattice<CoxRossRubinstein>>>();
    assert_send_sync::<BlackScholesLattice<CoxRossRubinstein>>();
    assert_send_sync::<TreeLattice2D>();

    assert_send_sync::<BoundaryConditionSide>();
    assert_send_sync::<dyn TridiagonalBoundaryCondition>();
    assert_send_sync::<NeumannBc>();
    assert_send_sync::<DirichletBc>();
    assert_send_sync::<TridiagonalOperator>();
    assert_send_sync::<dyn StepCondition>();
    assert_send_sync::<AmericanCondition>();
    assert_send_sync::<NullCondition>();
    assert_send_sync::<MixedScheme>();
    assert_send_sync::<dyn FiniteDifferenceEvolver>();
    assert_send_sync::<FiniteDifferenceModel<MixedScheme>>();

    assert_send_sync::<dyn Fdm1dMesher>();
    assert_send_sync::<Uniform1dMesher>();
    assert_send_sync::<Predefined1dMesher>();
    assert_send_sync::<Concentrating1dMesher>();
    assert_send_sync::<ExponentialJump1dMesher>();
    assert_send_sync::<FdmLinearOpIterator>();
    assert_send_sync::<FdmLinearOpLayout>();
    assert_send_sync::<dyn FdmMesher>();
    assert_send_sync::<FdmMesherComposite>();
    assert_send_sync::<UniformGridMesher>();

    assert_send_sync::<dyn FdmLinearOp>();
    assert_send_sync::<dyn FdmLinearOpComposite>();
    assert_send_sync::<TripleBandLinearOp>();
    assert_send_sync::<NinePointLinearOp>();
    assert_send_sync::<NthOrderDerivativeOp>();

    assert_send_sync::<FdmBoundarySide>();
    assert_send_sync::<dyn FdmBoundaryCondition>();
    assert_send_sync::<FdmBoundaryConditionSet>();
    assert_send_sync::<FdmDirichletBoundary>();
    assert_send_sync::<dyn FdmInnerValueCalculator>();
    assert_send_sync::<FdmLogInnerValue>();
    assert_send_sync::<FdmAmericanStepCondition>();
    assert_send_sync::<FdmSnapshotCondition>();
    assert_send_sync::<FdmStepConditionComposite>();
    assert_send_sync::<ImplicitSolverType>();
    assert_send_sync::<FdmSchemeType>();
    assert_send_sync::<FdmSchemeDesc>();
    assert_send_sync::<dyn FdmScheme>();
    assert_send_sync::<DouglasScheme>();
    assert_send_sync::<CraigSneydScheme>();
    assert_send_sync::<ModifiedCraigSneydScheme>();
    assert_send_sync::<HundsdorferScheme>();
    assert_send_sync::<ExplicitEulerScheme>();
    assert_send_sync::<ImplicitEulerScheme>();
    assert_send_sync::<CrankNicolsonScheme>();
    assert_send_sync::<MethodOfLinesScheme>();
    assert_send_sync::<TrBDF2Scheme<CraigSneydScheme>>();
    assert_send_sync::<FdmBackwardSolver>();

    assert_send_sync::<Path>();
    assert_send_sync::<MultiPath>();
    assert_send_sync::<PathGenerator<Rsg>>();
    assert_send_sync::<MultiPathGenerator<Rsg>>();
    assert_send_sync::<
        MonteCarloModel<Path, PathGenerator<Rsg>, LongstaffSchwartzPathPricer<Path, f64>>,
    >();
    assert_send_sync::<PolynomialType>();
    assert_send_sync::<LsmBasisSystem>();
    assert_send_sync::<LongstaffSchwartzPathPricer<Path, f64>>();
    assert_send_sync::<LongstaffSchwartzPathPricer<MultiPath, Array>>();
}
