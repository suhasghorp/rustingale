//! Yield term structures and curves matching `ql/termstructures/yieldtermstructure.hpp`
//! and `ql/termstructures/yield/`.

pub mod discount_curve;
pub mod fitted_bond_discount_curve;
pub mod flat_forward;
pub mod forward_structure;
pub mod implied_term_structure;
pub mod piecewise_yield_curve;
pub mod simple_zero_curve;
pub mod spreaded_curves;
pub mod ultimate_forward_term_structure;
pub mod yield_term_structure;
pub mod zero_curve;

pub use discount_curve::{DiscountCurve, InterpolatedDiscountCurve};
pub use fitted_bond_discount_curve::{
    BondCashFlow, BondCashFlowSchedule, BondFittingConfig, BondFittingMethod, BondHelper,
    BondPriceType, CubicBSplinesFitting, ExponentialSplinesFitting, FitResults, FittedBondConfig,
    FittedBondDiscountCurve, FittedBondHelper, NaturalCubicFitting, NelsonSiegelFitting,
    SimplePolynomialFitting, SpreadFittingMethod, SvenssonFitting,
};
pub use flat_forward::FlatForward;
pub use forward_structure::{
    ForwardCurve, ForwardRateStructure, InterpolatedForwardCurve, forward_rate_zero_yield_impl,
};
pub use implied_term_structure::ImpliedTermStructure;
pub use piecewise_yield_curve::{
    DiscountTraits, ForwardRateTraits, MultiCurve, MultiCurveBootstrappedSpec,
    PiecewiseSpreadYieldCurve, PiecewiseYieldCurve, SimpleZeroYieldTraits, YieldBootstrapSolver,
    YieldBootstrapTrait, YieldInterpolatorKind, ZeroYieldTraits,
};
pub use simple_zero_curve::{InterpolatedSimpleZeroCurve, SimpleZeroCurve};
pub use spreaded_curves::{
    CompositeZeroYieldStructure, ForwardSpreadedTermStructure,
    InterpolatedPiecewiseForwardSpreadedTermStructure,
    InterpolatedPiecewiseZeroSpreadedTermStructure, InterpolatedSpreadDiscountCurve,
    PiecewiseForwardSpreadedTermStructure, PiecewiseZeroSpreadedTermStructure,
    RelinkableYieldTermStructure, SpreadDiscountCurve, ZeroSpreadedTermStructure,
};
pub use ultimate_forward_term_structure::UltimateForwardTermStructure;
pub use yield_term_structure::{YieldTermStructure, ZeroYieldStructure};
pub use zero_curve::{InterpolatedZeroCurve, ZeroCurve};
