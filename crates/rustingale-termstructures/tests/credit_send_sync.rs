//! The default-probability curves can be shared between threads.

use rustingale_math::interpolations::{BackwardFlat, Linear, LogLinear};
use rustingale_termstructures::credit::{
    CreditBootstrapSolver, CreditBootstrapTrait, CreditInterpolatorKind, DefaultDensityCurve,
    DefaultDensityStructure, DefaultDensityTraits, DefaultProbabilityTermStructure, FlatHazardRate,
    HazardRateCurve, HazardRateStructure, HazardRateTraits, InterpolatedDefaultDensityCurve,
    InterpolatedHazardRateCurve, InterpolatedSurvivalProbabilityCurve, PiecewiseDefaultCurve,
    SurvivalProbabilityCurve, SurvivalProbabilityStructure, SurvivalProbabilityTraits,
};

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn test_credit_send_sync_bounds() {
    assert_send_sync::<dyn DefaultProbabilityTermStructure>();
    assert_send_sync::<dyn SurvivalProbabilityStructure>();
    assert_send_sync::<dyn HazardRateStructure>();
    assert_send_sync::<dyn DefaultDensityStructure>();

    assert_send_sync::<FlatHazardRate>();
    assert_send_sync::<InterpolatedHazardRateCurve>();
    assert_send_sync::<HazardRateCurve>();
    assert_send_sync::<InterpolatedDefaultDensityCurve>();
    assert_send_sync::<DefaultDensityCurve>();
    assert_send_sync::<InterpolatedSurvivalProbabilityCurve>();
    assert_send_sync::<SurvivalProbabilityCurve>();

    assert_send_sync::<PiecewiseDefaultCurve<LogLinear>>();
    assert_send_sync::<PiecewiseDefaultCurve<Linear>>();
    assert_send_sync::<PiecewiseDefaultCurve<BackwardFlat>>();
    assert_send_sync::<PiecewiseDefaultCurve<CreditInterpolatorKind>>();

    assert_send_sync::<CreditBootstrapTrait>();
    assert_send_sync::<CreditInterpolatorKind>();
    assert_send_sync::<CreditBootstrapSolver>();
    assert_send_sync::<SurvivalProbabilityTraits>();
    assert_send_sync::<HazardRateTraits>();
    assert_send_sync::<DefaultDensityTraits>();
}
