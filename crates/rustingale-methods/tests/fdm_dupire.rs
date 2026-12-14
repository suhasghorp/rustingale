//! Dupire operator and glued mesher against QuantLib, which has no test of
//! its own for them (`ql/experimental/finitedifferences/`). Expected values
//! come from `tools/quantlib-defects/dupire_and_inflation.cpp`.

use std::sync::Arc;

use rustingale_core::Real;
use rustingale_math::Array;
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, FdmBackwardSolver, FdmBoundaryConditionSet, FdmDupire1dOp, FdmLinearOp,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmSchemeDesc, Glued1dMesher,
    Uniform1dMesher,
};

const FORWARD: Real = 0.03;

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}"
    );
}

fn left() -> Uniform1dMesher {
    Uniform1dMesher::new(0.0, FORWARD, 31).unwrap()
}

/// Strikes up to the forward by 10bp, then by 20bp.
fn glued() -> Glued1dMesher {
    let right = Uniform1dMesher::new(FORWARD, 0.10, 36).unwrap();
    Glued1dMesher::new(&left(), &right).unwrap()
}

/// The operator for normal volatilities growing with the strike, and the
/// calls' payoffs.
fn dupire() -> (FdmDupire1dOp, Array) {
    let mesher: Arc<dyn FdmMesher> =
        Arc::new(FdmMesherComposite::new(vec![Arc::new(glued())]).unwrap());
    let strikes = mesher.locations(0);
    let volatility: Array = strikes.iter().map(|k| 0.005 * (1.0 + 10.0 * k)).collect();
    let payoff: Array = strikes.iter().map(|k| (FORWARD - k).max(0.0)).collect();
    (FdmDupire1dOp::new(&mesher, &volatility).unwrap(), payoff)
}

#[test]
fn glued_meshers_share_a_common_point() {
    let mesher = glued();
    assert_eq!(mesher.size(), 66);
    assert_close(mesher.location(31), 0.032, 1e-15);
    assert_close(mesher.dplus(30).unwrap(), 0.002, 1e-15);
    assert_close(mesher.dminus(30).unwrap(), 0.001, 1e-15);
    assert_eq!(mesher.dplus(65), None);

    let far = Uniform1dMesher::new(0.04, 0.10, 4).unwrap();
    let gap = Glued1dMesher::new(&left(), &far).unwrap();
    assert_eq!(gap.size(), 35);
    assert_close(gap.dplus(30).unwrap(), 0.01, 1e-15);

    assert!(Glued1dMesher::new(&far, &left()).is_err());
}

#[test]
fn dupire_operator_matches_quantlib() {
    let (op, payoff) = dupire();
    let applied = op.apply(&payoff).unwrap();
    assert_close(applied[29], 0.0, 1e-12);
    assert_close(applied[30], 0.014_083_333_333_333_3, 1e-12);
    assert_close(applied[31], 0.0, 1e-12);
    let solved = op.solve_splitting(0, &payoff, -0.1).unwrap();
    assert_close(solved[30], 0.000_639_560_293_729_351, 1e-14);
    assert_close(solved[31], 0.000_180_153_153_487_846, 1e-14);
    assert!(op.apply_direction(1, &payoff).is_err());
    assert!(op.solve_splitting(1, &payoff, -0.1).is_err());
    assert_eq!(op.size(), 1);
}

#[test]
fn every_scheme_gives_the_same_calls() {
    let calls = |scheme: FdmSchemeDesc| {
        let (op, mut values) = dupire();
        let solver = FdmBackwardSolver::new(
            Box::new(op),
            FdmBoundaryConditionSet::default(),
            None,
            scheme,
        );
        solver.rollback(&mut values, 2.0, 0.0, 100, 0).unwrap();
        [values[20], values[30], values[40]]
    };
    let quantlib = [
        0.010_562_480_912_581_1,
        0.003_652_136_634_857_91,
        8.062_016_443_352_62e-5,
    ];
    for (calculated, expected) in calls(FdmSchemeDesc::douglas()).into_iter().zip(quantlib) {
        assert_close(calculated, expected, 1e-13);
    }
    // C++'s operator hands the Craig-Sneyd scheme a mixed derivative that
    // isn't there: 0.0036705 at the money
    for scheme in [FdmSchemeDesc::craig_sneyd(), FdmSchemeDesc::hundsdorfer()] {
        for (calculated, expected) in calls(scheme).into_iter().zip(quantlib) {
            assert_close(calculated, expected, 1e-7);
        }
    }
}

#[test]
fn volatilities_must_match_the_strikes() {
    let mesher: Arc<dyn FdmMesher> =
        Arc::new(FdmMesherComposite::new(vec![Arc::new(glued())]).unwrap());
    assert!(FdmDupire1dOp::new(&mesher, &Array::new(3)).is_err());
}
