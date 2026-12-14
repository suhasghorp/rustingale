//! Regression tests for Layer 1 fixes in `rustingale-methods`.

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::{SparseMatrix, prod};
use rustingale_methods::montecarlo::{
    BasisFunction, EarlyExercisePathPricer, LongstaffSchwartzPathPricer, LsmBasisSystem, Path,
    PathPricer, PolynomialType,
};
use rustingale_methods::{
    CraigSneydScheme, FdmBoundaryConditionSet, FdmLinearOp, FdmLinearOpComposite,
    FdmLinearOpHandle, FdmLinearOpLayout, FdmMesher, FdmMesherComposite, FdmScheme,
    FiniteDifferenceModel, Predefined1dMesher, StochasticProcess1D, TrBDF2Scheme,
    TridiagonalOperator, TrinomialTree, TripleBandLinearOp, Uniform1dMesher, UniformGridMesher,
    fdm_mesher_integral, first_derivative_op,
};
use rustingale_time::TimeGrid;
use std::sync::{Arc, Mutex};

fn uniform_2d_mesher(nx: Size, ny: Size) -> Arc<dyn FdmMesher> {
    let layout = FdmLinearOpLayout::new(vec![nx, ny]).unwrap();
    Arc::new(UniformGridMesher::new(layout, &[(0.0, 2.0), (1.0, 5.0)]).unwrap())
}

#[test]
fn triple_band_mult_r_matches_to_matrix_for_direction_1() {
    let mesher = uniform_2d_mesher(4, 5);
    let op = first_derivative_op(1, &mesher).unwrap();
    let n = mesher.layout().size();

    let u = Array::from_fn(n, |i| 0.5 + 0.13 * (i as Real) + ((i % 3) as Real) * 0.2);
    let x = Array::from_fn(n, |i| 1.0 + 0.07 * (i as Real) - ((i % 4) as Real) * 0.3);

    let mult_r_op = op.mult_r(&u).unwrap();
    let ux = Array::from_fn(n, |i| u[i] * x[i]);

    let lhs = mult_r_op.apply(&x).unwrap();
    let rhs = op.apply(&ux).unwrap();
    let mat_lhs = prod(&mult_r_op.to_matrix().unwrap(), &x).unwrap();

    for i in 0..n {
        assert!(
            (lhs[i] - rhs[i]).abs() < 1e-12,
            "mult_r mismatch at {i}: {} != {}",
            lhs[i],
            rhs[i]
        );
        assert!(
            (lhs[i] - mat_lhs[i]).abs() < 1e-12,
            "to_matrix mismatch at {i}: {} != {}",
            lhs[i],
            mat_lhs[i]
        );
    }
}

#[test]
fn fdm_mesher_integral_direction_1_uses_axis_stride() {
    let m0: Arc<dyn rustingale_methods::Fdm1dMesher> =
        Arc::new(Uniform1dMesher::new(0.0, 1.0, 4).unwrap());
    let m1: Arc<dyn rustingale_methods::Fdm1dMesher> =
        Arc::new(Predefined1dMesher::new(&[1.0, 2.0, 4.0, 7.0]).unwrap());
    let mesher = FdmMesherComposite::from_2d(m0, m1).unwrap();

    // Linear function f(y) = 2y over [1, 7] => exact integral = 7^2 - 1^2 = 48.0
    let y_vals = Array::from_vec(vec![2.0, 4.0, 8.0, 14.0]);
    let integral = fdm_mesher_integral(&mesher, 1, &y_vals).unwrap();
    assert!((integral - 48.0).abs() < 1e-12, "got {integral}");
}

struct SinglePointMesher(FdmLinearOpLayout);

impl FdmMesher for SinglePointMesher {
    fn layout(&self) -> &FdmLinearOpLayout {
        &self.0
    }
    fn dplus(&self, _iter: &rustingale_methods::FdmLinearOpIterator, _dir: Size) -> Option<Real> {
        None
    }
    fn dminus(&self, _iter: &rustingale_methods::FdmLinearOpIterator, _dir: Size) -> Option<Real> {
        None
    }
    fn location(&self, _iter: &rustingale_methods::FdmLinearOpIterator, _dir: Size) -> Real {
        0.0
    }
    fn locations(&self, _dir: Size) -> Array {
        Array::from_elem(1, 0.0)
    }
}

#[test]
fn triple_band_solve_splitting_handles_size_one_without_underflow() {
    let single_mesher: Arc<dyn FdmMesher> =
        Arc::new(SinglePointMesher(FdmLinearOpLayout::new(vec![1]).unwrap()));
    let mut single_op = TripleBandLinearOp::new(0, single_mesher).unwrap();
    single_op.diag_mut()[0] = 3.0;
    let sol1 = single_op
        .solve_splitting(&Array::from_vec(vec![10.0]), 2.0, 4.0)
        .unwrap();
    // (2 * 3 + 4) * x = 10 => x = 1.0
    assert!((sol1[0] - 1.0).abs() < 1e-12);

    // Also ensure FiniteDifferenceModel implements Debug and TridiagonalOperator::set_mid_row rejects tiny size safely
    let tiny = TridiagonalOperator::with_size(2).unwrap();
    let mut tiny_mut = tiny;
    assert!(tiny_mut.set_mid_row(1, 0.0, 1.0, 0.0).is_err());
    let debug_str = format!("{:?}", FiniteDifferenceModel::new(0_usize, vec![0.5]));
    assert!(debug_str.contains("FiniteDifferenceModel"));
}

#[derive(Clone)]
struct TimeRecordingOp {
    mesher: Arc<dyn FdmMesher>,
    op: TripleBandLinearOp,
    recorded_times: Arc<Mutex<Vec<(Time, Time)>>>,
}

impl FdmLinearOp for TimeRecordingOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.op.apply(r)
    }
    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.op.to_matrix()
    }
}

impl FdmLinearOpComposite for TimeRecordingOp {
    fn size(&self) -> Size {
        self.mesher.layout().dim().len()
    }
    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.recorded_times.lock().unwrap().push((t1, t2));
        Ok(())
    }
    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }
    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == 0 {
            self.op.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }
    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        if direction == 0 {
            self.op.solve_splitting(r, s, 1.0)
        } else {
            Ok(r.clone())
        }
    }
    fn preconditioner(&self, r: &Array, _s: Real) -> Result<Array> {
        Ok(r.clone())
    }
}

#[test]
fn tr_bdf2_validates_alpha_and_sets_stage2_time() {
    let layout = FdmLinearOpLayout::new(vec![5]).unwrap();
    let mesher: Arc<dyn FdmMesher> =
        Arc::new(UniformGridMesher::new(layout, &[(0.0, 1.0)]).unwrap());
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let op = TimeRecordingOp {
        op: first_derivative_op(0, &mesher).unwrap(),
        mesher,
        recorded_times: recorded.clone(),
    };
    let handle = FdmLinearOpHandle::new(op);

    for bad_alpha in [0.0, -0.5, 2.0, 2.5, f64::NAN] {
        let mut scheme = TrBDF2Scheme::new(
            bad_alpha,
            handle.clone(),
            CraigSneydScheme::new(0.5, 0.5, handle.clone(), FdmBoundaryConditionSet::default()),
            FdmBoundaryConditionSet::default(),
            1e-8,
            rustingale_methods::ImplicitSolverType::BiCGStab,
        );
        scheme.set_step(0.2);
        let mut a = Array::from_elem(5, 1.0);
        assert!(
            scheme.step(&mut a, 1.0).is_err(),
            "alpha={bad_alpha} should error"
        );
    }

    let alpha = 2.0 - std::f64::consts::SQRT_2;
    let mut scheme = TrBDF2Scheme::new(
        alpha,
        handle.clone(),
        CraigSneydScheme::new(0.5, 0.5, handle, FdmBoundaryConditionSet::default()),
        FdmBoundaryConditionSet::default(),
        1e-8,
        rustingale_methods::ImplicitSolverType::BiCGStab,
    );
    scheme.set_step(0.2);
    let mut a = Array::from_elem(5, 1.0);
    scheme.step(&mut a, 1.0).unwrap();

    let calls = recorded.lock().unwrap();
    // Stage 1 (CraigSneydScheme) calls set_time once, Stage 2 (TrBDF2Scheme) must also call set_time
    assert_eq!(calls.len(), 2);
    assert!((calls[1].0 - 0.8).abs() < 1e-12);
    assert!((calls[1].1 - (1.0 - 0.2 * alpha)).abs() < 1e-12);
}

struct ZeroVarianceProcess;

impl StochasticProcess1D for ZeroVarianceProcess {
    fn x0(&self) -> Real {
        1.0
    }
    fn drift(&self, _t: Time, _x: Real) -> Real {
        0.0
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        0.0
    }
    fn variance(&self, _t0: Time, _x0: Real, _dt: Time) -> Real {
        0.0
    }
}

#[test]
fn trinomial_tree_rejects_zero_variance_without_hanging() {
    let grid = TimeGrid::new(1.0, 4).unwrap();
    let res = TrinomialTree::new(&ZeroVarianceProcess, grid, true);
    assert!(res.is_err());
}

struct SimpleBermudanPricer;

impl EarlyExercisePathPricer<Path, Real> for SimpleBermudanPricer {
    fn exercise_value(&self, path: &Path, t: Size) -> Real {
        (1.05 - path[t]).max(0.0)
    }
    fn state(&self, path: &Path, t: Size) -> Real {
        path[t]
    }
    fn basis_system(&self) -> Vec<BasisFunction<Real>> {
        LsmBasisSystem::path_basis_system(2, PolynomialType::Monomial)
    }
}

#[test]
fn lsm_post_calibration_concurrent_pricing_tracks_exercise_probability() {
    let grid = TimeGrid::new(1.0, 3).unwrap();
    let pricer = Arc::new(
        LongstaffSchwartzPathPricer::new(&grid, Arc::new(SimpleBermudanPricer), |t| {
            (-0.02 * t).exp()
        })
        .unwrap(),
    );

    let paths: Vec<Path> = [
        [1.0, 0.90, 0.85, 0.80],
        [1.0, 1.10, 1.15, 1.20],
        [1.0, 0.95, 1.00, 0.92],
        [1.0, 1.02, 0.88, 0.90],
        [1.0, 0.85, 0.80, 0.75],
    ]
    .into_iter()
    .map(|vals| Path::new(grid.clone(), Some(Array::from_vec(vals.to_vec()))).unwrap())
    .collect();

    for p in &paths {
        pricer.price(p).unwrap();
    }
    pricer.calibrate().unwrap();

    // Price paths concurrently via shared read-lock fast path
    std::thread::scope(|s| {
        for p in &paths {
            let pricer = Arc::clone(&pricer);
            s.spawn(move || {
                let v = pricer.price(p).unwrap();
                assert!(v.is_finite() && v >= 0.0);
            });
        }
    });

    let ex_prob = pricer.exercise_probability().unwrap();
    assert!((0.0..=1.0).contains(&ex_prob));
}
