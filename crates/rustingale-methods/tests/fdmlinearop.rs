//! Port of `test-suite/fdmlinearop.cpp`: layouts, meshers, derivative operators,
//! triple-band solves, Krylov solvers and sparse matrices.
//!
//! The C++ cases that need processes (Heston, Heston–Hull-White and Black-Scholes
//! operators, meshers and solvers) are in
//! `crates/rustingale-models/tests/fdmlinearop.rs`.

use rustingale_core::{
    QL_EPSILON, Rate, Real, Result, Size, Time, Volatility, close_enough, close_enough_n,
};
use rustingale_math::Array;
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::matrix_utilities::{BiCGStab, GMRES, SparseIluPreconditioner, SparseMatrix};
use rustingale_math::numerical_differentiation::calc_weights;
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_methods::{
    Concentrating1dMesher, CraigSneydScheme, CrankNicolsonScheme, DouglasScheme,
    ExplicitEulerScheme, Fdm1dMesher, FdmAmericanStepCondition, FdmBackwardSolver,
    FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary, FdmInnerValueCalculator,
    FdmLinearOp, FdmLinearOpComposite, FdmLinearOpLayout, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmScheme, FdmSchemeDesc, FdmStepConditionComposite, HundsdorferScheme,
    ImplicitEulerScheme, ImplicitSolverType, MethodOfLinesScheme, ModifiedCraigSneydScheme,
    TrBDF2Scheme, TripleBandLinearOp, UniformGridMesher, first_derivative_op, second_derivative_op,
    second_order_mixed_derivative_op,
};
use std::sync::{Arc, RwLock};

/// An exact derivative of the test function at `(x, y, z)`.
type Exact = fn(Real, Real, Real) -> Real;

fn uniform_mesher(dim: &[Size], boundaries: &[(Real, Real)]) -> Arc<dyn FdmMesher> {
    let layout = FdmLinearOpLayout::new(dim.to_vec()).unwrap();
    Arc::new(UniformGridMesher::new(layout, boundaries).unwrap())
}

#[test]
fn test_fdm_linear_op_layout() {
    let dim = vec![5, 7, 8];
    let layout = FdmLinearOpLayout::new(dim.clone()).unwrap();
    assert_eq!(layout.dim().len(), dim.len());
    assert_eq!(layout.size(), dim.iter().product::<Size>());

    for k in 0..dim[0] {
        for l in 0..dim[1] {
            for m in 0..dim[2] {
                assert_eq!(
                    layout.index(&[k, l, m]),
                    k + l * dim[0] + m * dim[0] * dim[1]
                );
            }
        }
    }

    let mut iter = layout.iter();
    for m in 0..dim[2] {
        for l in 0..dim[1] {
            for k in 0..dim[0] {
                let cur = iter.next().unwrap();
                for n in 1..4 {
                    let nn = layout.neighbourhood(&cur, 1, n as i32);
                    let reflected = if l < dim[1] - n {
                        l + n
                    } else {
                        dim[1] - 1 - (l + n - (dim[1] - 1))
                    };
                    assert_eq!(nn, k + m * dim[0] * dim[1] + reflected * dim[0]);
                }
                for n in 1usize..7 {
                    let nn = layout.neighbourhood(&cur, 2, -(n as i32));
                    assert_eq!(nn, k + l * dim[0] + n.abs_diff(m) * dim[0] * dim[1]);
                }
            }
        }
    }
}

#[test]
fn test_uniform_grid_mesher() {
    let dim = [5, 7, 8];
    let mesher = uniform_mesher(&dim, &[(-5.0, 10.0), (5.0, 100.0), (10.0, 20.0)]);
    let begin = mesher.layout().iter().next().unwrap();
    let expected = [15.0 / 4.0, 95.0 / 6.0, 10.0 / 7.0];
    let tol = 100.0 * QL_EPSILON;
    for (direction, dx) in expected.into_iter().enumerate() {
        assert!((dx - mesher.dminus(&begin, direction).unwrap()).abs() <= tol);
        assert!((dx - mesher.dplus(&begin, direction).unwrap()).abs() <= tol);
    }
}

#[test]
fn test_first_derivatives_map_apply() {
    let dim = [400, 100, 50];
    let boundaries = [(-5.0, 5.0), (0.0, 10.0), (5.0, 15.0)];
    let mesher = uniform_mesher(&dim, &boundaries);
    let map = first_derivative_op(2, &mesher).unwrap();

    let mut r = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        r[iter.index()] = mesher.location(&iter, 0).sin() + mesher.location(&iter, 2).cos();
    }
    let t = map.apply(&r).unwrap();
    let (z_min, z_max) = boundaries[2];
    let dz = (z_max - z_min) / (dim[2] - 1) as Real;
    for iter in mesher.layout() {
        let z = iter.coordinates()[2];
        let expected = if z == 0 {
            ((z_min + dz).cos() - z_min.cos()) / dz
        } else if z == dim[2] - 1 {
            (z_max.cos() - (z_max - dz).cos()) / dz
        } else {
            let lz0 = z_min + (z - 1) as Real * dz;
            let lz2 = z_min + (z + 1) as Real * dz;
            (lz2.cos() - lz0.cos()) / (2.0 * dz)
        };
        let calculated = t[iter.index()];
        assert!(
            (calculated - expected).abs() <= 1e-10,
            "first derivative: calculated {calculated}, expected {expected}"
        );
    }
}

/// `sin(x) cos(y) exp(z)` on the `[0, 0.5]^3` uniform grid of the C++
/// second-derivative tests.
fn trig_exp_grid() -> (Arc<dyn FdmMesher>, Array) {
    let mesher = uniform_mesher(&[50, 50, 50], &[(0.0, 0.5); 3]);
    let mut r = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        let (x, y, z) = (
            mesher.location(&iter, 0),
            mesher.location(&iter, 1),
            mesher.location(&iter, 2),
        );
        r[iter.index()] = x.sin() * y.cos() * z.exp();
    }
    (mesher, r)
}

#[test]
fn test_second_derivatives_map_apply() {
    let (mesher, r) = trig_exp_grid();
    let tol = 5e-2;
    // exact second derivative in each direction
    let exact: [Exact; 3] = [
        |x, y, z| -x.sin() * y.cos() * z.exp(),
        |x, y, z| -x.sin() * y.cos() * z.exp(),
        |x, y, z| x.sin() * y.cos() * z.exp(),
    ];
    for (direction, d) in exact.into_iter().enumerate() {
        let t = second_derivative_op(direction, &mesher)
            .unwrap()
            .apply(&r)
            .unwrap();
        let last = mesher.layout().dim()[direction] - 1;
        for iter in mesher.layout() {
            let (x, y, z) = (
                mesher.location(&iter, 0),
                mesher.location(&iter, 1),
                mesher.location(&iter, 2),
            );
            let c = iter.coordinates()[direction];
            let expected = if c == 0 || c == last { 0.0 } else { d(x, y, z) };
            assert!(
                (expected - t[iter.index()]).abs() <= tol,
                "second derivative in direction {direction} too far off at {x} {y} {z}"
            );
        }
    }
}

fn assert_weights(calculated: &[Real], expected: &Array, what: &str) {
    for (c, e) in calculated.iter().zip(expected.iter()) {
        assert!(
            ((c - e) / c).abs() <= 1e-13,
            "{what}: calculated {calculated:?}, expected {expected:?}"
        );
    }
}

#[test]
fn test_derivative_weights_on_non_uniform_grids() {
    let concentrating = |start, end, size, point| -> Arc<dyn Fdm1dMesher> {
        Arc::new(Concentrating1dMesher::single_point(start, end, size, Some(point), false).unwrap())
    };
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_3d(
            concentrating(-2.0, 3.0, 50, (0.5, 0.01)),
            concentrating(0.5, 5.0, 25, (0.5, 0.1)),
            concentrating(-1.0, 2.0, 31, (1.5, 0.01)),
        )
        .unwrap(),
    );
    let layout = mesher.layout();

    for direction in 0..3 {
        let dfdx = first_derivative_op(direction, &mesher)
            .unwrap()
            .to_matrix()
            .unwrap();
        let d2fdx2 = second_derivative_op(direction, &mesher)
            .unwrap()
            .to_matrix()
            .unwrap();
        let grid = mesher.locations(direction);
        let last = layout.dim()[direction] - 1;
        for iter in layout {
            let c = iter.coordinates()[direction];
            let i = iter.index();
            let im1 = layout.neighbourhood(&iter, direction, -1);
            let ip1 = layout.neighbourhood(&iter, direction, 1);
            if c == 0 {
                let w = calc_weights(&Array::from_vec(vec![0.0, grid[ip1] - grid[i]]), 1).unwrap();
                assert_weights(
                    &[dfdx.get(i, i), dfdx.get(i, ip1)],
                    &w,
                    "lower first derivative",
                );
                // free boundary condition by default
                assert!(d2fdx2.get(i, i).abs() <= QL_EPSILON);
                assert!(d2fdx2.get(i, ip1).abs() <= QL_EPSILON);
            } else if c == last {
                let w = calc_weights(&Array::from_vec(vec![grid[im1] - grid[i], 0.0]), 1).unwrap();
                assert_weights(
                    &[dfdx.get(i, im1), dfdx.get(i, i)],
                    &w,
                    "upper first derivative",
                );
                assert!(d2fdx2.get(i, im1).abs() <= QL_EPSILON);
                assert!(d2fdx2.get(i, i).abs() <= QL_EPSILON);
            } else {
                let points = Array::from_vec(vec![grid[im1] - grid[i], 0.0, grid[ip1] - grid[i]]);
                assert_weights(
                    &[dfdx.get(i, im1), dfdx.get(i, i), dfdx.get(i, ip1)],
                    &calc_weights(&points, 1).unwrap(),
                    "first derivative",
                );
                assert_weights(
                    &[d2fdx2.get(i, im1), d2fdx2.get(i, i), d2fdx2.get(i, ip1)],
                    &calc_weights(&points, 2).unwrap(),
                    "second derivative",
                );
            }
        }
    }
}

#[test]
fn test_second_order_mixed_derivatives_map_apply() {
    let (mesher, r) = trig_exp_grid();
    let tol = 5e-2;
    let cases: [(Size, Size, Exact); 3] = [
        (0, 1, |x, y, z| -x.cos() * y.sin() * z.exp()),
        (0, 2, |x, y, z| x.cos() * y.cos() * z.exp()),
        (1, 2, |x, y, z| -x.sin() * y.sin() * z.exp()),
    ];
    for (d0, d1, d) in cases {
        let t = second_order_mixed_derivative_op(d0, d1, &mesher)
            .unwrap()
            .apply(&r)
            .unwrap();
        let u = second_order_mixed_derivative_op(d1, d0, &mesher)
            .unwrap()
            .apply(&r)
            .unwrap();
        for iter in mesher.layout() {
            let i = iter.index();
            let (x, y, z) = (
                mesher.location(&iter, 0),
                mesher.location(&iter, 1),
                mesher.location(&iter, 2),
            );
            assert!(
                (d(x, y, z) - t[i]).abs() <= tol,
                "mixed derivative d{d0}d{d1} too far off at {x} {y} {z}"
            );
            assert!(
                (t[i] - u[i]).abs() <= 1e5 * QL_EPSILON,
                "mixed derivative d{d0}d{d1} differs from d{d1}d{d0} at {x} {y} {z}"
            );
        }
    }
}

/// `op.solve_splitting(op.apply(u), 1, 0)` recovers `u` (`op` is `I + op'`).
fn assert_solve_inverts_apply(op: &TripleBandLinearOp, u: &Array) {
    let t = op.solve_splitting(&op.apply(u).unwrap(), 1.0, 0.0).unwrap();
    for (expected, calculated) in u.iter().zip(t.iter()) {
        assert!(
            (expected - calculated).abs() <= 1e-6,
            "solve and apply are not consistent: expected {expected}, calculated {calculated}"
        );
    }
}

#[test]
fn test_triple_band_map_solve() {
    let mesher = uniform_mesher(&[100, 400], &[(0.0, 1.0), (0.0, 1.0)]);
    let size = mesher.layout().size();
    let u = Array::from_vec(
        (0..size)
            .map(|i| (0.1 * i as Real).sin() + (0.35 * i as Real).cos())
            .collect(),
    );
    let one = Array::from_elem(1, 1.0);

    // dy = 2 dy + dy + 1; the C++ test also checks copy construction and
    // assignment, which in Rust are `Clone`
    let mut dy = first_derivative_op(1, &mesher).unwrap();
    let base = dy.clone();
    dy.axpyb(&Array::from_elem(1, 2.0), &base, &base, &one)
        .unwrap();
    assert_solve_inverts_apply(&dy.clone(), &u);

    let mut dx = first_derivative_op(0, &mesher).unwrap();
    let base = dx.clone();
    dx.axpyb(&Array::new(0), &base, &base, &one).unwrap();
    assert_solve_inverts_apply(&dx.clone(), &u);

    let mut dxx = second_derivative_op(0, &mesher).unwrap();
    let base = dxx.clone();
    dxx.axpyb(&Array::from_elem(1, 0.5), &base, &dx, &one)
        .unwrap();
    assert_solve_inverts_apply(&dxx.clone(), &u);
}

/// The C++ `createTestMatrix`: identity plus a mixed-derivative stencil on the
/// interior of an `n × m` grid.
fn create_test_matrix(n: Size, m: Size, theta: Real) -> SparseMatrix {
    let mut a = SparseMatrix::new(n * m, n * m);
    for i in 0..n {
        for j in 0..m {
            let k = i * m + j;
            a.set(k, k, 1.0);
            if i > 0 && j > 0 && i < n - 1 && j < m - 1 {
                let delta = theta / 4.0; // (ip1 - im1) * (jp1 - jm1) = 4
                a.set(k, (i - 1) * m + j - 1, delta);
                a.set(k, (i - 1) * m + j + 1, -delta);
                a.set(k, (i + 1) * m + j - 1, -delta);
                a.set(k, (i + 1) * m + j + 1, delta);
            }
        }
    }
    a
}

fn uniform_rhs(size: Size) -> Array {
    let mut rng = MersenneTwisterUniformRng::new(1234);
    Array::from_vec((0..size).map(|_| rng.next().value).collect())
}

fn relative_residual(a: &SparseMatrix, x: &Array, b: &Array) -> Real {
    let r = b - &a.prod(x).unwrap();
    (r.dot(&r) / b.dot(b)).sqrt()
}

#[test]
fn test_bicgstab() {
    let (n, m) = (41, 21);
    let a = create_test_matrix(n, m, 1.0);
    let ilu = SparseIluPreconditioner::new(&a, 4).unwrap();
    let b = uniform_rhs(n * m);
    let tol = 1e-10;
    let solver = BiCGStab::with_preconditioner(
        |x: &Array| a.prod(x).unwrap(),
        n * m,
        tol,
        |x: &Array| ilu.apply(x),
    );
    let x = solver.solve(&b, None).unwrap().x;
    let error = relative_residual(&a, &x, &b);
    assert!(error <= tol, "BiCGstab error {error} above {tol}");
}

#[test]
fn test_gmres() {
    let (n, m) = (41, 21);
    let a = create_test_matrix(n, m, 1.0);
    let ilu = SparseIluPreconditioner::new(&a, 4).unwrap();
    let b = uniform_rhs(n * m);
    let tol = 1e-10;
    let matmult = |x: &Array| a.prod(x).unwrap();
    let precond = |x: &Array| ilu.apply(x);

    let gmres = GMRES::with_preconditioner(matmult, n * m, tol, precond).unwrap();
    let result = gmres.solve(&b, Some(&b)).unwrap();
    let error = relative_residual(&a, &result.x, &b);
    let error_calculated = *result.errors.last().unwrap();
    assert!(error <= tol, "GMRES error {error} above {tol}");
    assert!(
        (error - error_calculated).abs() <= 10.0 * QL_EPSILON,
        "GMRES reported error {error_calculated}, actual {error}"
    );

    let gmres_restart = GMRES::with_preconditioner(matmult, 5, tol, precond).unwrap();
    let result_restart = gmres_restart.solve_with_restart(5, &b, Some(&b)).unwrap();
    let error_restart = *result_restart.errors.last().unwrap();
    assert!(
        error_restart <= tol,
        "restarted GMRES error {error_restart} above {tol}"
    );
}

/// The C++ test accumulates `SparseMatrixReference`s (aliases into a vector of
/// matrices); Rust writes each matrix through `&mut` and sums them.
#[test]
fn test_sparse_matrix_reference() {
    let (rows, columns, n_matrices, n_elements) = (10, 10, 5, 50);
    let mut rng = MersenneTwisterUniformRng::new(1234);
    let mut expected = SparseMatrix::new(rows, columns);
    let mut v = vec![SparseMatrix::new(rows, columns); n_matrices];
    for m in &mut v {
        for _ in 0..n_elements {
            let row = (rng.next().value * rows as Real) as Size;
            let column = (rng.next().value * columns as Real) as Size;
            let value = rng.next().value;
            m.set(row, column, m.get(row, column) + value);
            expected.set(row, column, expected.get(row, column) + value);
        }
    }
    let mut calculated = v[0].clone();
    for m in &v[1..] {
        for (i, j, value) in m.iter_entries() {
            calculated.set(i, j, calculated.get(i, j) + value);
        }
    }
    for i in 0..rows {
        for j in 0..columns {
            assert!(
                (calculated.get(i, j) - expected.get(i, j)).abs() <= 100.0 * QL_EPSILON,
                "element ({i}, {j}): expected {}, calculated {}",
                expected.get(i, j),
                calculated.get(i, j)
            );
        }
    }
}

#[test]
fn test_sparse_matrix_zero_assignment() {
    let mut m = SparseMatrix::new(5, 5);
    assert_eq!(m.nnz(), 0, "non zero return for an empty matrix");
    m.set(0, 0, 0.0);
    m.set(1, 2, 0.0);
    assert_eq!(m.nnz(), 2, "two elements expected");
    m.set(1, 3, 1.0);
    assert_eq!(m.nnz(), 3, "three elements expected");
    m.set(1, 3, 0.0);
    assert_eq!(m.nnz(), 3, "three elements expected");
}

/// Not in C++: the mixed derivative is exact on `x y`, boundaries and corners included.
#[test]
fn mixed_derivative_op_exact_on_bilinear() {
    let dim = vec![20, 20];
    let layout = FdmLinearOpLayout::new(dim).unwrap();
    let mesher: Arc<dyn FdmMesher> =
        Arc::new(UniformGridMesher::new(layout.clone(), &[(-1.0, 1.0), (-1.0, 1.0)]).unwrap());
    let mixed = second_order_mixed_derivative_op(0, 1, &mesher).unwrap();

    let mut u = Array::new(layout.size());
    for iter in &layout {
        let x = mesher.location(&iter, 0);
        let y = mesher.location(&iter, 1);
        u[iter.index()] = x * y;
    }
    let du = mixed.apply(&u).unwrap();
    for iter in &layout {
        // d^2(xy)/dxdy == 1 everywhere including boundaries and corners
        assert!(close_enough_n(du[iter.index()], 1.0, 100));
    }
}

/// 1-D Black-Scholes log-space composite PDE operator: L = 0.5 sigma^2 d2/dx2 + (r - q - 0.5 sigma^2) d/dx - r I.
struct BsmCompositeOp {
    map_x: TripleBandLinearOp,
    mesher: Arc<dyn FdmMesher>,
}

impl BsmCompositeOp {
    fn new(mesher: Arc<dyn FdmMesher>, r: Rate, q: Rate, sigma: Volatility) -> Result<Self> {
        let dx = first_derivative_op(0, &mesher)?;
        let d2x = second_derivative_op(0, &mesher)?;
        let n = mesher.layout().size();
        let mu = r - q - 0.5 * sigma * sigma;
        let mut map_x = TripleBandLinearOp::new(0, mesher.clone())?;
        map_x.axpyb(
            &Array::from_elem(n, mu),
            &dx,
            &d2x.mult(&Array::from_elem(n, 0.5 * sigma * sigma))?,
            &Array::from_elem(n, -r),
        )?;
        Ok(Self { map_x, mesher })
    }
}

impl FdmLinearOp for BsmCompositeOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.map_x.apply(r)
    }
    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_x.to_matrix()
    }
}

impl FdmLinearOpComposite for BsmCompositeOp {
    fn size(&self) -> Size {
        1
    }
    fn set_time(&mut self, _t1: Time, _t2: Time) -> Result<()> {
        Ok(())
    }
    fn apply_mixed(&self, _r: &Array) -> Result<Array> {
        Ok(Array::new(self.mesher.layout().size()))
    }
    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == 0 {
            self.map_x.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }
    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        if direction == 0 {
            self.map_x.solve_splitting(r, s, 1.0)
        } else {
            Ok(r.clone())
        }
    }
    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array> {
        self.solve_splitting(0, r, s)
    }
}

/// Not in C++: every scheme prices a Black-Scholes call close to the analytic
/// value, plus a smoke test of each scheme's single step.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "runs every FD scheme against the same BSM call"
)]
fn fdm_backward_solver_all_schemes_agree_on_bsm_call() {
    let s0: Real = 100.0;
    let strike: Real = 100.0;
    let r: Rate = 0.05;
    let q: Rate = 0.02;
    let sigma: Volatility = 0.25;
    let maturity: Time = 1.0;

    let cdf = CumulativeNormalDistribution::default();
    let d1 =
        ((s0 / strike).ln() + (r - q + 0.5 * sigma * sigma) * maturity) / (sigma * maturity.sqrt());
    let d2 = d1 - sigma * maturity.sqrt();
    let analytic =
        s0 * (-q * maturity).exp() * cdf.value(d1) - strike * (-r * maturity).exp() * cdf.value(d2);

    let x_min = (s0 * 0.2).ln();
    let x_max = (s0 * 3.0).ln();
    let n_x: Size = 101;
    let m1d: Arc<dyn Fdm1dMesher> = Arc::new(
        Concentrating1dMesher::single_point(x_min, x_max, n_x, Some((strike.ln(), 0.05)), true)
            .unwrap(),
    );
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(m1d).unwrap());

    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| (s - strike).max(0.0));
    let calc = FdmLogInnerValue::new(payoff.clone(), mesher.clone(), 0);
    let mut initial = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        initial[iter.index()] = calc.inner_value(&iter, maturity).unwrap();
    }

    let spot_idx = mesher
        .locations(0)
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((**a - s0.ln()).abs()).total_cmp(&(**b - s0.ln()).abs()))
        .unwrap()
        .0;
    assert!(close_enough(mesher.locations(0)[spot_idx], s0.ln()));

    let schemes = [
        ("Douglas", FdmSchemeDesc::douglas()),
        ("CraigSneyd", FdmSchemeDesc::craig_sneyd()),
        ("ModifiedCraigSneyd", FdmSchemeDesc::modified_craig_sneyd()),
        ("Hundsdorfer", FdmSchemeDesc::hundsdorfer()),
        ("ImplicitEuler", FdmSchemeDesc::implicit_euler()),
        ("CrankNicolson", FdmSchemeDesc::crank_nicolson()),
        ("TrBDF2", FdmSchemeDesc::tr_bdf2()),
        ("MethodOfLines", FdmSchemeDesc::method_of_lines(1e-6, 0.05)),
    ];

    for (name, desc) in schemes {
        let op = Box::new(BsmCompositeOp::new(mesher.clone(), r, q, sigma).unwrap());
        let solver = FdmBackwardSolver::new(op, FdmBoundaryConditionSet::default(), None, desc);
        let mut rhs = initial.clone();
        solver.rollback(&mut rhs, maturity, 0.0, 60, 2).unwrap();
        let price = rhs[spot_idx];
        assert!(
            (price - analytic).abs() < 0.05,
            "{name} BSM price {price} deviated from analytic {analytic}"
        );
    }

    // Also test explicit Dirichlet boundary + American condition + individual scheme structs directly
    let bc_low = Arc::new(
        FdmDirichletBoundary::new(mesher.as_ref(), 0.0, 0, FdmBoundarySide::Lower).unwrap(),
    );
    let bc_set = FdmBoundaryConditionSet::new(vec![bc_low]);
    let amer_cond = Arc::new(FdmAmericanStepCondition::new(
        mesher.clone(),
        Arc::new(FdmLogInnerValue::new(payoff, mesher.clone(), 0)),
        0.0,
    ));
    let comp = Arc::new(FdmStepConditionComposite::new(&[], vec![amer_cond]));
    let op_amer = Box::new(BsmCompositeOp::new(mesher.clone(), r, q, sigma).unwrap());
    let amer_solver = FdmBackwardSolver::new(
        op_amer,
        bc_set.clone(),
        Some(comp),
        FdmSchemeDesc::douglas(),
    );
    let mut rhs_amer = initial;
    amer_solver
        .rollback(&mut rhs_amer, maturity, 0.0, 40, 2)
        .unwrap();
    assert!(rhs_amer[spot_idx] >= analytic - 0.1);

    // Smoke-test direct scheme step calls
    let op_arc: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> = Arc::new(RwLock::new(Box::new(
        BsmCompositeOp::new(mesher, r, q, sigma).unwrap(),
    )));
    let mut v = Array::from_elem(n_x, 1.0);
    for mut scheme in [
        Box::new(DouglasScheme::new(0.5, op_arc.clone(), bc_set.clone())) as Box<dyn FdmScheme>,
        Box::new(CraigSneydScheme::new(
            0.5,
            0.5,
            op_arc.clone(),
            bc_set.clone(),
        )),
        Box::new(ModifiedCraigSneydScheme::new(
            1.0 / 3.0,
            1.0 / 3.0,
            op_arc.clone(),
            bc_set.clone(),
        )),
        Box::new(HundsdorferScheme::new(
            0.75,
            0.5,
            op_arc.clone(),
            bc_set.clone(),
        )),
        Box::new(ImplicitEulerScheme::new(
            op_arc.clone(),
            bc_set.clone(),
            1e-8,
            ImplicitSolverType::Gmres,
        )),
        Box::new(ExplicitEulerScheme::new(op_arc.clone(), bc_set.clone())),
        Box::new(CrankNicolsonScheme::new(
            0.5,
            op_arc.clone(),
            bc_set.clone(),
            1e-8,
            ImplicitSolverType::BiCGStab,
        )),
        Box::new(MethodOfLinesScheme::new(
            1e-5,
            0.1,
            op_arc.clone(),
            bc_set.clone(),
        )),
        Box::new(TrBDF2Scheme::new(
            2.0 - std::f64::consts::SQRT_2,
            op_arc.clone(),
            CraigSneydScheme::new(0.5, 0.5, op_arc, bc_set.clone()),
            bc_set,
            1e-8,
            ImplicitSolverType::BiCGStab,
        )),
    ] {
        scheme.set_step(0.001);
        scheme.step(&mut v, 1.0).unwrap();
    }
    assert!(v[spot_idx].is_finite());
}
