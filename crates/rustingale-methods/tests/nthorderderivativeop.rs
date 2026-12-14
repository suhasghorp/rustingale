//! Port of `reference/QuantLib/test-suite/nthorderderivativeop.cpp`.

use rustingale_core::{Real, Size, close_enough};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::{SparseMatrix, prod};
use rustingale_methods::finitedifferences::{
    first_derivative_op, second_order_mixed_derivative_op,
};
use rustingale_methods::{
    Fdm1dMesher, FdmLinearOp, FdmMesher, FdmMesherComposite, NthOrderDerivativeOp,
    Predefined1dMesher, Uniform1dMesher,
};
use std::sync::Arc;

#[test]
fn sparse_matrix_apply() {
    let mut sm = SparseMatrix::new(5, 7);
    assert_eq!(sm.size1(), 5);
    assert_eq!(sm.size2(), 7);
    sm.set(1, 3, 3.0);

    let x = Array::from_increment(7, 0.0, 1.0);
    let y = prod(&sm, &x).unwrap();
    assert!(close_enough(y[0], 0.0));
    assert!(close_enough(y[1], 9.0));
    assert!(close_enough(y[2], 0.0));
    assert!(close_enough(y[3], 0.0));
    assert!(close_enough(y[4], 0.0));
}

#[test]
fn first_order_2_points_apply() {
    let dx = 1.0 / 5.0;
    let m1d: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 1.0, 6).unwrap());
    let mesher = FdmMesherComposite::from_1d(m1d).unwrap();
    let op = NthOrderDerivativeOp::new(0, 1, 3, &mesher).unwrap();
    let x = Array::from_increment(6, 0.0, 1.0);
    let y = op.apply(&x).unwrap();
    for val in &y {
        assert!(close_enough(*val, 1.0 / dx));
    }
}

#[test]
fn first_order_3_points_on_uniform_grid() {
    let ddx = 1.0 / 0.2;
    let m1d: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 1.0, 6).unwrap());
    let mesher = FdmMesherComposite::from_1d(m1d).unwrap();
    let m = NthOrderDerivativeOp::new(0, 1, 3, &mesher)
        .unwrap()
        .to_matrix()
        .unwrap();

    assert!(close_enough(m.get(2, 0), 0.0));
    assert!(close_enough(m.get(2, 1), -0.5 * ddx));
    assert!(m.get(2, 2).abs() < 42.0 * rustingale_core::QL_EPSILON);
    assert!(close_enough(m.get(2, 3), 0.5 * ddx));
    assert!(close_enough(m.get(2, 4), 0.0));
    assert!(close_enough(m.get(2, 5), 0.0));

    assert!(close_enough(m.get(0, 0), -1.5 * ddx));
    assert!(close_enough(m.get(0, 1), 2.0 * ddx));
    assert!(close_enough(m.get(0, 2), -0.5 * ddx));

    assert!(close_enough(m.get(5, 3), 0.5 * ddx));
    assert!(close_enough(m.get(5, 4), -2.0 * ddx));
    assert!(close_enough(m.get(5, 5), 1.5 * ddx));
}

#[test]
fn first_order_5_points_on_uniform_grid() {
    let ddx = 1.0 / 0.4;
    let m1d: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 2.0, 6).unwrap());
    let mesher = FdmMesherComposite::from_1d(m1d).unwrap();
    let m = NthOrderDerivativeOp::new(0, 1, 5, &mesher)
        .unwrap()
        .to_matrix()
        .unwrap();

    assert!(close_enough(m.get(2, 0), (1.0 / 12.0) * ddx));
    assert!(close_enough(m.get(2, 1), (-2.0 / 3.0) * ddx));
    assert!(m.get(2, 2).abs() < 42.0 * rustingale_core::QL_EPSILON);
    assert!(close_enough(m.get(2, 3), (2.0 / 3.0) * ddx));
    assert!(close_enough(m.get(2, 4), (-1.0 / 12.0) * ddx));
    assert!(close_enough(m.get(2, 5), 0.0));

    assert!(close_enough(m.get(0, 0), (-25.0 / 12.0) * ddx));
    assert!(close_enough(m.get(0, 1), 4.0 * ddx));
    assert!(close_enough(m.get(0, 2), -3.0 * ddx));
    assert!(close_enough(m.get(0, 3), (4.0 / 3.0) * ddx));
    assert!(close_enough(m.get(0, 4), -0.25 * ddx));

    assert!(close_enough(m.get(1, 0), -0.25 * ddx));
    assert!(close_enough(m.get(1, 1), (-5.0 / 6.0) * ddx));
    assert!(close_enough(m.get(1, 2), 1.5 * ddx));
    assert!(close_enough(m.get(1, 3), -0.5 * ddx));
    assert!(close_enough(m.get(1, 4), (1.0 / 12.0) * ddx));

    assert!(close_enough(m.get(4, 5), 0.25 * ddx));
    assert!(close_enough(m.get(4, 4), (5.0 / 6.0) * ddx));
    assert!(close_enough(m.get(4, 3), -1.5 * ddx));
    assert!(close_enough(m.get(4, 2), 0.5 * ddx));
    assert!(close_enough(m.get(4, 1), (-1.0 / 12.0) * ddx));

    assert!(close_enough(m.get(5, 1), 0.25 * ddx));
    assert!(close_enough(m.get(5, 2), (-4.0 / 3.0) * ddx));
    assert!(close_enough(m.get(5, 3), 3.0 * ddx));
    assert!(close_enough(m.get(5, 4), -4.0 * ddx));
    assert!(close_enough(m.get(5, 5), (25.0 / 12.0) * ddx));
}

#[test]
fn first_order_2_and_4_points_on_uniform_and_2d_grid() {
    let ddx = 1.0 / 0.2;
    let m1d: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 0.6, 4).unwrap());
    let mesher = FdmMesherComposite::from_1d(m1d).unwrap();

    let m2 = NthOrderDerivativeOp::new(0, 1, 2, &mesher)
        .unwrap()
        .to_matrix()
        .unwrap();
    assert!(close_enough(m2.get(0, 0), -ddx));
    assert!(close_enough(m2.get(0, 1), ddx));
    assert!(close_enough(m2.get(1, 0), -ddx));
    assert!(close_enough(m2.get(1, 1), ddx));
    assert!(close_enough(m2.get(2, 1), -ddx));
    assert!(close_enough(m2.get(2, 2), ddx));
    assert!(close_enough(m2.get(3, 2), -ddx));
    assert!(close_enough(m2.get(3, 3), ddx));

    let m4 = NthOrderDerivativeOp::new(0, 1, 4, &mesher)
        .unwrap()
        .to_matrix()
        .unwrap();
    assert!(close_enough(m4.get(0, 0), (-11.0 / 6.0) * ddx));
    assert!(close_enough(m4.get(0, 1), 3.0 * ddx));
    assert!(close_enough(m4.get(0, 2), -1.5 * ddx));
    assert!(close_enough(m4.get(0, 3), (1.0 / 3.0) * ddx));
    assert!(close_enough(m4.get(1, 0), (-1.0 / 3.0) * ddx));
    assert!(close_enough(m4.get(1, 1), -0.5 * ddx));
    assert!(close_enough(m4.get(1, 2), ddx));
    assert!(close_enough(m4.get(1, 3), (-1.0 / 6.0) * ddx));

    let x_grid: Size = 4;
    let mx: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 1.0, x_grid).unwrap());
    let my: Arc<dyn Fdm1dMesher> = Arc::new(Uniform1dMesher::new(0.0, 0.4, 3).unwrap());
    let mesher_2d = FdmMesherComposite::from_2d(mx, my).unwrap();
    let m2d = NthOrderDerivativeOp::new(1, 1, 2, &mesher_2d)
        .unwrap()
        .to_matrix()
        .unwrap();

    for iter in mesher_2d.layout() {
        let i = iter.index();
        let iy = iter.coordinates()[1];
        match iy {
            0 => {
                assert!(close_enough(m2d.get(i, i), -ddx));
                assert!(close_enough(m2d.get(i, i + x_grid), ddx));
                assert!(close_enough(m2d.get(i, i + 2 * x_grid), 0.0));
            }
            1 => {
                assert!(close_enough(m2d.get(i, i - x_grid), -ddx));
                assert!(close_enough(m2d.get(i, i), ddx));
                assert!(close_enough(m2d.get(i, i + x_grid), 0.0));
            }
            2 => {
                assert!(close_enough(m2d.get(i, i - 2 * x_grid), 0.0));
                assert!(close_enough(m2d.get(i, i - x_grid), -ddx));
                assert!(close_enough(m2d.get(i, i), ddx));
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn second_order_non_uniform_grids() {
    let x3 = vec![0.5, 1.0, 2.0, 4.0];
    let mesher3 =
        FdmMesherComposite::from_1d(Arc::new(Predefined1dMesher::new(&x3).unwrap())).unwrap();
    let m3 = NthOrderDerivativeOp::new(0, 2, 3, &mesher3)
        .unwrap()
        .to_matrix()
        .unwrap();
    assert!(close_enough(m3.get(0, 0), 8.0 / 3.0));
    assert!(close_enough(m3.get(0, 1), -4.0));
    assert!(close_enough(m3.get(0, 2), 4.0 / 3.0));
    assert!(close_enough(m3.get(2, 1), 2.0 / 3.0));
    assert!(close_enough(m3.get(2, 2), -1.0));
    assert!(close_enough(m3.get(2, 3), 1.0 / 3.0));

    let x4 = vec![0.5, 1.0, 2.0, 4.0, 8.0];
    let mesher4 =
        FdmMesherComposite::from_1d(Arc::new(Predefined1dMesher::new(&x4).unwrap())).unwrap();
    let m4 = NthOrderDerivativeOp::new(0, 2, 4, &mesher4)
        .unwrap()
        .to_matrix()
        .unwrap();
    assert!(close_enough(m4.get(0, 0), 88.0 / 21.0));
    assert!(close_enough(m4.get(0, 1), -140.0 / 21.0));
    assert!(close_enough(m4.get(0, 2), 56.0 / 21.0));
    assert!(close_enough(m4.get(0, 3), -4.0 / 21.0));
    assert!(close_enough(m4.get(2, 0), 16.0 / 21.0));
    assert!(close_enough(m4.get(2, 1), -2.0 / 3.0));
    assert!(close_enough(m4.get(2, 2), -1.0 / 3.0));
    assert!(close_enough(m4.get(2, 3), 5.0 / 21.0));

    // Polynomial exactness check for order 2 with 4-point stencil: d^2(x^3)/dx^2 = 6 x
    let f = Array::from_iter(x4.iter().map(|&v: &Real| v * v * v));
    let df = NthOrderDerivativeOp::new(0, 2, 4, &mesher4)
        .unwrap()
        .apply(&f)
        .unwrap();
    for (i, &xv) in x4.iter().enumerate() {
        assert!((df[i] - 6.0 * xv).abs() < 1e-12);
    }
}

fn uniform(start: Real, end: Real, size: Size) -> Arc<dyn Fdm1dMesher> {
    Arc::new(Uniform1dMesher::new(start, end, size).unwrap())
}

fn nth_matrix(
    direction: Size,
    order: Size,
    n_points: Size,
    mesher: &dyn FdmMesher,
) -> SparseMatrix {
    NthOrderDerivativeOp::new(direction, order, n_points, mesher)
        .unwrap()
        .to_matrix()
        .unwrap()
}

#[test]
fn third_order_4_points_uniform_grid() {
    let mesher = FdmMesherComposite::from_1d(uniform(0.0, 0.6, 4)).unwrap();
    let m = nth_matrix(0, 3, 4, &mesher);
    for i in 0..4 {
        for (j, expected) in [-125.0, 375.0, -375.0, 125.0].into_iter().enumerate() {
            assert!(
                close_enough(m.get(i, j), expected),
                "m({i},{j}) = {}",
                m.get(i, j)
            );
        }
    }
}

#[test]
fn compare_first_derivative_op_non_uniform_grid() {
    let x_values = Array::from_increment(7, 0.0, 0.1).exp();
    let m: Arc<dyn Fdm1dMesher> = Arc::new(Predefined1dMesher::new(x_values.as_slice()).unwrap());
    let m1d: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(Arc::clone(&m)).unwrap());
    let fm = first_derivative_op(0, &m1d).unwrap().to_matrix().unwrap();
    let dm = nth_matrix(0, 1, 3, m1d.as_ref());
    // the boundary rows use different one-sided stencils
    for i in 1..m.size() - 1 {
        for j in 0..m.size() {
            assert!((fm.get(i, j) - dm.get(i, j)).abs() < 1e-12, "({i},{j})");
        }
    }
}

#[test]
fn compare_first_derivative_op_2d_uniform_grid() {
    let mc: Arc<dyn FdmMesher> =
        Arc::new(FdmMesherComposite::from_2d(uniform(0.0, 0.6, 5), uniform(0.0, 1.6, 6)).unwrap());
    let (n, m) = (mc.layout().dim()[0], mc.layout().dim()[1]);

    let fm = first_derivative_op(0, &mc).unwrap().to_matrix().unwrap();
    let dm = nth_matrix(0, 1, 3, mc.as_ref());
    for k in 0..m {
        let idx = k * n;
        for i in 1..n - 1 {
            for j in 0..n * m {
                assert!((fm.get(idx + i, j) - dm.get(idx + i, j)).abs() < 1e-12);
            }
        }
    }

    let fm = first_derivative_op(1, &mc).unwrap().to_matrix().unwrap();
    let dm = nth_matrix(1, 1, 3, mc.as_ref());
    for i in n..n * (m - 1) {
        for j in 0..n * m {
            assert!((fm.get(i, j) - dm.get(i, j)).abs() < 1e-12);
        }
    }
}

#[test]
fn mixed_second_order_9_points_on_uniform_grid() {
    let m = uniform(0.0, 0.6, 5);
    let mc: Arc<dyn FdmMesher> =
        Arc::new(FdmMesherComposite::from_2d(Arc::clone(&m), Arc::clone(&m)).unwrap());
    let cc = nth_matrix(0, 1, 3, mc.as_ref())
        .sparse_prod(&nth_matrix(1, 1, 3, mc.as_ref()))
        .unwrap();
    let mm = second_order_mixed_derivative_op(0, 1, &mc)
        .unwrap()
        .to_matrix()
        .unwrap();
    let n = m.size();
    for i in 1..n - 1 {
        for j in 1..n - 1 {
            let idx = i * n + j;
            for k in 1..n - 1 {
                for l in 1..n - 1 {
                    let kdx = k * n + l;
                    assert!((mm.get(idx, kdx) - cc.get(idx, kdx)).abs() < 1e-12);
                }
            }
        }
    }
}
