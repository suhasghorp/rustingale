//! Port of `test-suite/matrices.cpp` (QuantLib v1.44).

use rustingale_core::{QL_EPSILON, QL_MAX_REAL, Real, Size};
use rustingale_math::matrix_utilities::{
    BiCGstab, GMRES, HouseholderReflection, HouseholderTransformation, OrthogonalProjections, SVD,
    SalvagingAlgorithm, SparseMatrix, SymmetricSchurDecomposition, cholesky_decomposition,
    cholesky_solve_for, moore_penrose_inverse, prod, pseudo_sqrt, qr_decomposition, qr_solve,
};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_math::{
    Array, Matrix, determinant, dot_product, inverse, norm2, outer_product, transpose,
};
use std::f64::consts::{PI, SQRT_2};

struct Fixture {
    n: Size,
    m1: Matrix,
    m2: Matrix,
    m3: Matrix,
    m4: Matrix,
    m5: Matrix,
    m6: Matrix,
    m7: Matrix,
    eye: Matrix,
}

fn setup() -> Fixture {
    let n: Size = 3;

    #[rustfmt::skip]
    let m1 = Matrix::from_row_slice(n, n, &[
        1.0, 0.9, 0.7,
        0.9, 1.0, 0.4,
        0.7, 0.4, 1.0,
    ]);

    #[rustfmt::skip]
    let m2 = Matrix::from_row_slice(n, n, &[
        1.0, 0.9, 0.7,
        0.9, 1.0, 0.3,
        0.7, 0.3, 1.0,
    ]);

    let eye = Matrix::identity(n);

    #[rustfmt::skip]
    let m3 = Matrix::from_row_slice(3, 4, &[
        1.0, 2.0, 3.0, 4.0,
        2.0, 0.0, 2.0, 1.0,
        0.0, 1.0, 0.0, 0.0,
    ]);

    #[rustfmt::skip]
    let m4 = Matrix::from_row_slice(4, 3, &[
         1.0, 2.0, 400.0,
         2.0, 0.0,   1.0,
        30.0, 2.0,   0.0,
         2.0, 0.0,   1.05,
    ]);

    // from Higham - nearest correlation matrix
    #[rustfmt::skip]
    let m5 = Matrix::from_row_slice(4, 4, &[
         2.0, -1.0,  0.0,  0.0,
        -1.0,  2.0, -1.0,  0.0,
         0.0, -1.0,  2.0, -1.0,
         0.0,  0.0, -1.0,  2.0,
    ]);

    // from Higham - nearest correlation matrix to M5
    #[rustfmt::skip]
    let m6 = Matrix::from_row_slice(4, 4, &[
         1.0,          -0.8084124981,  0.1915875019,  0.106775049,
        -0.8084124981,  1.0,          -0.6562326948,  0.1915875019,
         0.1915875019, -0.6562326948,  1.0,          -0.8084124981,
         0.106775049,   0.1915875019, -0.8084124981,  1.0,
    ]);

    let mut m7 = m1.clone();
    m7[(0, 1)] = 0.3;
    m7[(0, 2)] = 0.2;
    m7[(2, 1)] = 1.2;

    Fixture {
        n,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        eye,
    }
}

fn mat_norm(m: &Matrix) -> Real {
    let mut sum = 0.0;
    for i in 0..m.rows() {
        for j in 0..m.columns() {
            sum += m[(i, j)] * m[(i, j)];
        }
    }
    sum.sqrt()
}

fn vec_norm(v: &Array) -> Real {
    dot_product(v, v).sqrt()
}

fn check_close(actual: Real, expected: Real, percent_tol: Real, ctx: &str) {
    if actual == 0.0 && expected == 0.0 {
        return;
    }
    let rel_tol = percent_tol / 100.0;
    let diff = (actual - expected).abs();
    assert!(
        diff <= rel_tol * actual.abs() && diff <= rel_tol * expected.abs(),
        "{ctx}: actual={actual}, expected={expected}, diff={diff}, rel_tol={rel_tol}"
    );
}

fn check_close_matrix_tol(actual: &Matrix, expected: &Matrix, percent_tol: Real) {
    assert_eq!(actual.rows(), expected.rows());
    assert_eq!(actual.columns(), expected.columns());
    for i in 0..actual.rows() {
        for j in 0..actual.columns() {
            check_close(
                actual[(i, j)],
                expected[(i, j)],
                percent_tol,
                &format!("matrix mismatch at ({i}, {j})"),
            );
        }
    }
}

fn check_close_matrix(actual: &Matrix, expected: &Matrix) {
    check_close_matrix_tol(actual, expected, 100.0 * QL_EPSILON);
}

fn check_close_array_tol(actual: &Array, expected: &Array, tol: Real) {
    assert_eq!(actual.len(), expected.len());
    for i in 0..actual.len() {
        let diff = (actual[i] - expected[i]).abs();
        assert!(
            diff <= tol,
            "array mismatch at index {i}: actual={}, expected={}, diff={diff}, tol={tol}",
            actual[i],
            expected[i]
        );
    }
}

fn create_test_correlation_matrix(n: Size) -> Matrix {
    let mut rho = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let val = (-(0.1 * ((i as Real) - (j as Real)).abs())
                - if i == j {
                    0.0
                } else {
                    0.02 * ((i + j) as Real)
                })
            .exp();
            rho[(i, j)] = val;
            rho[(j, i)] = val;
        }
    }
    rho
}

#[test]
fn test_eigenvectors() {
    let f = setup();
    let test_matrices = [&f.m1, &f.m2];

    for m in test_matrices {
        let dec = SymmetricSchurDecomposition::new(m).unwrap();
        let eigen_values = dec.eigenvalues();
        let eigen_vectors = dec.eigenvectors();
        let mut min_holder = QL_MAX_REAL;

        for i in 0..f.n {
            let mut v = Array::new(f.n);
            for j in 0..f.n {
                v[j] = eigen_vectors[(j, i)];
            }
            // check definition
            let a = m * &v;
            let b = eigen_values[i] * &v;
            assert!(
                vec_norm(&(&a - &b)) <= 1.0e-15,
                "Eigenvector definition not satisfied"
            );
            // check decreasing ordering
            assert!(
                eigen_values[i] < min_holder,
                "Eigenvalues not ordered: {eigen_values}"
            );
            min_holder = eigen_values[i];
        }

        // check normalization
        let m_norm = eigen_vectors * transpose(eigen_vectors);
        assert!(
            mat_norm(&(&m_norm - &f.eye)) <= 1.0e-15,
            "Eigenvector not normalized"
        );
    }
}

#[test]
fn test_sqrt() {
    let f = setup();

    let m = pseudo_sqrt(&f.m1, SalvagingAlgorithm::None).unwrap();
    let temp = &m * transpose(&m);
    let error = mat_norm(&(&temp - &f.m1));
    let tolerance = 1.0e-12;
    assert!(
        error <= tolerance,
        "Matrix square root calculation failed: error={error}, tolerance={tolerance}"
    );
}

#[test]
fn test_higham_sqrt() {
    let f = setup();

    let temp_sqrt = pseudo_sqrt(&f.m5, SalvagingAlgorithm::Higham).unwrap();
    let ans_sqrt = pseudo_sqrt(&f.m6, SalvagingAlgorithm::None).unwrap();
    let error = mat_norm(&(&ans_sqrt - &temp_sqrt));
    let tolerance = 1.0e-4;
    assert!(
        error <= tolerance,
        "Higham matrix correction failed: error={error}, tolerance={tolerance}"
    );
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "exact reference comparison in QuantLib test"
)]
fn test_svd() {
    let f = setup();
    let tol = 1.0e-12;
    let test_matrices = [&f.m1, &f.m2, &f.m3, &f.m4];

    for a in test_matrices {
        let svd = SVD::new(a);
        let u = svd.u();
        let s_vec = svd.singular_values();
        let s_mat = svd.s();
        let v = svd.v();

        for i in 0..s_mat.rows() {
            assert_eq!(s_mat[(i, i)], s_vec[i], "S not consistent with s");
        }

        let u_utranspose = transpose(u) * u;
        let u_err = mat_norm(&(&u_utranspose - &f.eye));
        assert!(u_err <= tol, "U not orthogonal (norm of U^T*U-I = {u_err})");

        let v_vtranspose = transpose(v) * v;
        let v_err = mat_norm(&(&v_vtranspose - &f.eye));
        assert!(v_err <= tol, "V not orthogonal (norm of V^T*V-I = {v_err})");

        let a_reconstructed = (u * &s_mat) * transpose(v);
        let recon_err = mat_norm(&(&a_reconstructed - a));
        assert!(
            recon_err <= tol,
            "Product does not recover A: (norm of U*S*V^T-A = {recon_err})"
        );
    }
}

#[test]
fn test_qr_decomposition() {
    let f = setup();
    let tol = 1.0e-12;
    let m3_t = transpose(&f.m3);
    let m4_t = transpose(&f.m4);
    let test_matrices = [&f.m1, &f.m2, &f.eye, &f.m3, &m3_t, &f.m4, &m4_t, &f.m5];

    for a in test_matrices {
        let (q, r, ipvt) = qr_decomposition(a, true);
        let mut p = Matrix::zeros(a.columns(), a.columns());
        for i in 0..p.columns() {
            p[(ipvt[i], i)] = 1.0;
        }

        let err_piv = mat_norm(&(&(q * r) - &(a * p)));
        assert!(
            err_piv <= tol,
            "Q*R does not match matrix A*P (norm = {err_piv})"
        );

        let (q, r, _) = qr_decomposition(a, false);
        let err = mat_norm(&(&(q * r) - a));
        assert!(err <= tol, "Q*R does not match matrix A (norm = {err})");
    }
}

#[test]
fn test_qr_solve() {
    let f = setup();
    let tol = 1.0e-12;
    let mut rng = MersenneTwisterUniformRng::new(1234);

    let mut big_m = Matrix::zeros(50, 100);
    for i in 0..big_m.rows().min(big_m.columns()) {
        big_m[(i, i)] = (i + 1) as Real;
    }

    let mut rand_m = Matrix::zeros(50, 200);
    for i in 0..rand_m.rows() {
        for j in 0..rand_m.columns() {
            rand_m[(i, j)] = rng.next().value;
        }
    }

    let m3_t = transpose(&f.m3);
    let m4_t = transpose(&f.m4);
    let big_m_t = transpose(&big_m);
    let rand_m_t = transpose(&rand_m);

    let test_matrices = [
        &f.m1, &f.m2, &f.m3, &m3_t, &f.m4, &m4_t, &f.m5, &f.eye, &f.m7, &big_m, &big_m_t, &rand_m,
        &rand_m_t,
    ];

    for a in test_matrices {
        let mut b = Array::new(a.rows());

        for _k in 0..10 {
            for iter in &mut b {
                *iter = rng.next().value;
            }
            let x = qr_solve(a, &b, true, None).unwrap();

            if a.columns() >= a.rows() {
                let err = vec_norm(&(&(a * &x) - &b));
                assert!(err <= tol, "A*x does not match vector b (norm = {err})");
            } else {
                // use the SVD to calculate the reference values
                let n = a.columns();
                let mut xr = Array::new(n);

                let svd = SVD::new(a);
                let v = svd.v();
                let u = svd.u();
                let w = svd.singular_values();
                let threshold = (n as Real) * QL_EPSILON;

                for i in 0..n {
                    if w[i] > threshold {
                        let col = u.column(i);
                        let u_dot_b = dot_product(&col, &b) / w[i];
                        for j in 0..n {
                            xr[j] += u_dot_b * v[(j, i)];
                        }
                    }
                }

                let err = vec_norm(&(&xr - &x));
                assert!(
                    err <= tol,
                    "least square solution does not match (norm = {err})"
                );
            }
        }
    }
}

#[test]
fn test_inverse() {
    let f = setup();
    let tol = 1.0e-12;
    let test_matrices = [&f.m1, &f.m2, &f.eye, &f.m5];

    for a in test_matrices {
        let inv_a = inverse(a).unwrap();

        let i1 = &inv_a * a;
        let i2 = a * &inv_a;

        let identity = Matrix::identity(a.rows());

        let err1 = mat_norm(&(&i1 - &identity));
        assert!(
            err1 <= tol,
            "inverse(A)*A does not recover unit matrix (norm = {err1})"
        );

        let err2 = mat_norm(&(&i2 - &identity));
        assert!(
            err2 <= tol,
            "A*inverse(A) does not recover unit matrix (norm = {err2})"
        );
    }
}

#[test]
fn test_determinant() {
    let f = setup();
    let tol = 1e-10;

    let test_matrices = [&f.m1, &f.m2, &f.m5, &f.m6, &f.eye];
    // expected results calculated with octave
    let expected = [0.044, -0.012, 5.0, 5.7621e-11, 1.0];

    for (j, a) in test_matrices.iter().enumerate() {
        let calculated = determinant(a).unwrap();
        assert!(
            (expected[j] - calculated).abs() <= tol,
            "determinant calculation failed: calculated={calculated}, expected={}",
            expected[j]
        );
    }

    let mut rng = MersenneTwisterUniformRng::new(1234);
    for j in 0..100 {
        let mut m = Matrix::zeros(3, 3);
        for row in 0..3 {
            for col in 0..3 {
                m[(row, col)] = rng.next().value;
            }
        }

        if j % 3 == 0 {
            // every third matrix is a singular matrix
            let row = (3.0 * rng.next().value) as Size;
            for col in 0..3 {
                m[(row, col)] = 0.0;
            }
        }

        let a = m[(0, 0)];
        let b = m[(0, 1)];
        let c = m[(0, 2)];
        let d = m[(1, 0)];
        let e = m[(1, 1)];
        let fl = m[(1, 2)];
        let g = m[(2, 0)];
        let h = m[(2, 1)];
        let i = m[(2, 2)];

        let expected_det =
            a * e * i + b * fl * g + c * d * h - (g * e * c + h * fl * a + i * d * b);
        let calculated_det = determinant(&m).unwrap();

        assert!(
            (expected_det - calculated_det).abs() <= tol,
            "determinant calculation failed: calculated={calculated_det}, expected={expected_det}"
        );
    }
}

#[test]
fn test_orthogonal_projection() {
    let dimension: Size = 1000;
    let number_vectors: Size = 50;
    let multiplier = 100.0;
    let tolerance = 1e-6;
    let seed = 1;
    let error_acceptable = 1e-11;

    let mut test = Matrix::zeros(number_vectors, dimension);
    let mut rng = MersenneTwisterUniformRng::new(seed);

    for i in 0..number_vectors {
        for j in 0..dimension {
            test[(i, j)] = rng.next().value;
        }
    }

    let projector = OrthogonalProjections::new(&test, multiplier, tolerance);

    let mut number_failures = 0usize;
    let mut failures_two = 0usize;

    for i in 0..number_vectors {
        if projector.valid_vectors()[i] {
            for j in 0..number_vectors {
                if projector.valid_vectors()[j] && i != j {
                    let mut dp = 0.0;
                    for k in 0..dimension {
                        dp += test[(j, k)] * projector.get_vector(i)[k];
                    }
                    if dp.abs() > error_acceptable {
                        number_failures += 1;
                    }
                }
            }

            let mut inner_product_with_original = 0.0;
            let mut norm_sq = 0.0;

            for j in 0..dimension {
                inner_product_with_original += projector.get_vector(i)[j] * test[(i, j)];
                norm_sq += test[(i, j)] * test[(i, j)];
            }

            if (inner_product_with_original - norm_sq).abs() > error_acceptable {
                failures_two += 1;
            }
        }
    }

    assert!(
        number_failures == 0 && failures_two == 0,
        "OrthogonalProjections test failed with {number_failures} failures of orthogonality and {failures_two} failures of projection size."
    );
}

#[test]
fn test_cholesky_decomposition() {
    #[rustfmt::skip]
    let tmp: [[Real; 11]; 11] = [
        [6.4e-05, 5.28e-05, 2.28e-05, 0.00032, 0.00036, 6.4e-05,
         6.3968010664e-06, 7.2e-05, 7.19460269899e-06, 1.2e-05,
         1.19970004999e-06],
        [5.28e-05, 0.000121, 1.045e-05, 0.00044, 0.000165, 2.2e-05,
         2.19890036657e-06, 1.65e-05, 1.64876311852e-06, 1.1e-05,
         1.09972504583e-06],
        [2.28e-05, 1.045e-05, 9.025e-05, 0.0, 0.0001425, 9.5e-06,
         9.49525158294e-07, 2.85e-05, 2.84786356835e-06, 4.75e-06,
         4.74881269789e-07],
        [0.00032, 0.00044, 0.0, 0.04, 0.009, 0.0008, 7.996001333e-05, 0.0006,
         5.99550224916e-05, 0.0001, 9.99750041661e-06],
        [0.00036, 0.000165, 0.0001425, 0.009, 0.0225, 0.0003, 2.99850049987e-05,
         0.001125, 0.000112415667172, 0.000225, 2.24943759374e-05],
        [6.4e-05, 2.2e-05, 9.5e-06, 0.0008, 0.0003, 0.0001, 9.99500166625e-06,
         7.5e-05, 7.49437781145e-06, 2e-05, 1.99950008332e-06],
        [6.3968010664e-06, 2.19890036657e-06, 9.49525158294e-07,
         7.996001333e-05, 2.99850049987e-05, 9.99500166625e-06,
         9.99000583083e-07, 7.49625124969e-06, 7.49063187129e-07,
         1.99900033325e-06, 1.99850066645e-07],
        [7.2e-05, 1.65e-05, 2.85e-05, 0.0006, 0.001125, 7.5e-05,
         7.49625124969e-06, 0.000225, 2.24831334343e-05, 1.5e-05,
         1.49962506249e-06],
        [7.19460269899e-06, 1.64876311852e-06, 2.84786356835e-06,
         5.99550224916e-05, 0.000112415667172, 7.49437781145e-06,
         7.49063187129e-07, 2.24831334343e-05, 2.24662795123e-06,
         1.49887556229e-06, 1.49850090584e-07],
        [1.2e-05, 1.1e-05, 4.75e-06, 0.0001, 0.000225, 2e-05, 1.99900033325e-06,
         1.5e-05, 1.49887556229e-06, 2.5e-05, 2.49937510415e-06],
        [1.19970004999e-06, 1.09972504583e-06, 4.74881269789e-07,
         9.99750041661e-06, 2.24943759374e-05, 1.99950008332e-06,
         1.99850066645e-07, 1.49962506249e-06, 1.49850090584e-07,
         2.49937510415e-06, 2.49875036451e-07],
    ];

    let mut m = Matrix::zeros(11, 11);
    for (i, row) in tmp.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            m[(i, j)] = val;
        }
    }

    let c = cholesky_decomposition(&m, true).unwrap();
    let m2 = &c * transpose(&c);

    let tol = 1.0e-12;
    for i in 0..11 {
        for j in 0..11 {
            assert!(
                !m2[(i, j)].is_nan(),
                "Failed to verify Cholesky decomposition at (i,j)=({i},{j}), replicated value is nan"
            );
            assert!(
                (m[(i, j)] - m2[(i, j)]).abs() <= tol,
                "Failed to verify Cholesky decomposition at (i,j)=({i},{j}), original={}, replicated={}",
                m[(i, j)],
                m2[(i, j)]
            );
        }
    }
}

#[test]
fn test_moore_penrose_inverse() {
    #[rustfmt::skip]
    let tmp: [[Real; 6]; 8] = [
        [64.0,  2.0,  3.0, 61.0, 60.0,  6.0],
        [ 9.0, 55.0, 54.0, 12.0, 13.0, 51.0],
        [17.0, 47.0, 46.0, 20.0, 21.0, 43.0],
        [40.0, 26.0, 27.0, 37.0, 36.0, 30.0],
        [32.0, 34.0, 35.0, 29.0, 28.0, 38.0],
        [41.0, 23.0, 22.0, 44.0, 45.0, 19.0],
        [49.0, 15.0, 14.0, 52.0, 53.0, 11.0],
        [ 8.0, 58.0, 59.0,  5.0,  4.0, 62.0],
    ];
    let mut a = Matrix::zeros(8, 6);
    for (i, row) in tmp.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            a[(i, j)] = val;
        }
    }

    let p = moore_penrose_inverse(&a, None);
    let b = Array::from_elem(8, 260.0);
    let x = &p * &b;

    let cached: [Real; 6] = [
        1.153846153846152,
        1.461538461538463,
        1.384615384615384,
        1.384615384615385,
        1.461538461538462,
        1.153846153846152,
    ];
    let tol = 500.0 * QL_EPSILON;

    for i in 0..6 {
        assert!(
            (x[i] - cached[i]).abs() <= tol,
            "Failed to verify minimal norm solution: component {i} is {}, expected {}",
            x[i],
            cached[i]
        );
    }

    let y = &a * &x;
    let tol2 = 2000.0 * QL_EPSILON;
    for i in 0..6 {
        assert!(
            (y[i] - 260.0).abs() <= tol2,
            "Failed to verify minimal norm solution when back-substituting: rhs component {i} is {}, expected 260.0",
            y[i]
        );
    }
}

#[test]
fn test_iterative_solvers() {
    let f = setup();
    let b = Array::from_slice(&[1.0, 0.5, 3.0]);
    let rel_tol = 1e4 * QL_EPSILON;

    let x = BiCGstab::new(|v| &f.m1 * v, 3, rel_tol)
        .solve(&b, None)
        .unwrap()
        .x;
    let bicg_err = norm2(&(&(&f.m1 * &x) - &b)) / norm2(&b);
    assert!(
        bicg_err <= rel_tol,
        "Failed to calculate inverse using BiCGstab: rel_error={bicg_err}, rel_tolerance={rel_tol}"
    );

    let u = GMRES::new(|v| &f.m1 * v, 3, rel_tol)
        .unwrap()
        .solve(&b, Some(&b))
        .unwrap();
    let gmres_err = norm2(&(&(&f.m1 * &u.x) - &b)) / norm2(&b);
    assert!(
        gmres_err <= rel_tol,
        "Failed to calculate inverse using gmres: rel_error={gmres_err}, rel_tolerance={rel_tol}"
    );

    for &error in &u.errors {
        let x = GMRES::new(|v| &f.m1 * v, 10, 1.01 * error)
            .unwrap()
            .solve(&b, Some(&b))
            .unwrap()
            .x;
        let calculated = norm2(&(&(&f.m1 * &x) - &b)) / norm2(&b);
        assert!(
            (calculated - error).abs() <= rel_tol,
            "Failed to calculate solution error: calculated={calculated}, expected={error}"
        );
    }

    let inv_m1 = inverse(&f.m1).unwrap();
    let v = GMRES::with_preconditioner(|x| &f.m1 * x, 1, rel_tol, |x| &inv_m1 * x)
        .unwrap()
        .solve(&b, Some(&b))
        .unwrap()
        .x;
    let exact_prec_err = norm2(&(&(&f.m1 * &v) - &b)) / norm2(&b);
    assert!(
        exact_prec_err <= rel_tol,
        "Failed to calculate inverse using gmres with exact preconditioning: rel_error={exact_prec_err}"
    );

    let w = GMRES::with_preconditioner(|x| &f.m1 * x, 3, rel_tol, |x| &f.m1 * x)
        .unwrap()
        .solve(&b, Some(&b))
        .unwrap()
        .x;
    let nonsense_prec_err = norm2(&(&(&f.m1 * &w) - &b)) / norm2(&b);
    assert!(
        nonsense_prec_err <= rel_tol,
        "Failed to calculate inverse using gmres with nonsense preconditioning: rel_error={nonsense_prec_err}"
    );
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "exact reference comparison in QuantLib test"
)]
fn test_initializers() {
    let m1 = Matrix::default();
    assert_eq!(m1.rows(), 0);
    assert_eq!(m1.columns(), 0);

    let m2 = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    assert_eq!(m2.rows(), 2);
    assert_eq!(m2.columns(), 3);
    assert_eq!(m2[(0, 0)], 1.0);
    assert_eq!(m2[(0, 1)], 2.0);
    assert_eq!(m2[(0, 2)], 3.0);
    assert_eq!(m2[(1, 0)], 4.0);
    assert_eq!(m2[(1, 1)], 5.0);
    assert_eq!(m2[(1, 2)], 6.0);
}

fn sparse_matrix_to_coordinate_tuple(m: &SparseMatrix) -> (Vec<Size>, Vec<Size>, Vec<Real>) {
    let mut row_idx = Vec::new();
    let mut col_idx = Vec::new();
    let mut data = Vec::new();
    for (r, c, v) in m.iter_entries() {
        row_idx.push(r);
        col_idx.push(c);
        data.push(v);
    }
    (row_idx, col_idx, data)
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "exact reference comparison in QuantLib test"
)]
fn test_sparse_matrix_memory() {
    let mut m = SparseMatrix::new(8, 4);
    assert_eq!(m.size1(), 8);
    assert_eq!(m.size2(), 4);
    assert_eq!(m.rows(), m.size1());

    let coords = sparse_matrix_to_coordinate_tuple(&m);
    assert_eq!(coords.0.len(), 0);

    m.set(3, 1, 42.0);
    let coords = sparse_matrix_to_coordinate_tuple(&m);
    assert_eq!(m.rows(), m.size1());
    assert_eq!(coords.0.len(), 1);
    assert_eq!(coords.0[0], 3);
    assert_eq!(coords.1[0], 1);
    assert_eq!(coords.2[0], 42.0);

    m.set(1, 2, 6.0);
    let coords = sparse_matrix_to_coordinate_tuple(&m);
    assert_eq!(coords.0.len(), 2);
    assert_eq!(coords.0[0], 1);
    assert_eq!(coords.1[0], 2);
    assert_eq!(coords.2[0], 6.0);

    let x = Array::from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let y = prod(&m, &x).unwrap();
    assert_eq!(
        y,
        Array::from_slice(&[0.0, 18.0, 0.0, 84.0, 0.0, 0.0, 0.0, 0.0])
    );

    m.set(3, 2, 43.0);
    let coords = sparse_matrix_to_coordinate_tuple(&m);
    assert_eq!(coords.0.len(), 3);
    assert_eq!(coords.0[2], 3);
    assert_eq!(coords.1[2], 2);
    assert_eq!(coords.2[2], 43.0);

    m.set(7, 3, 44.0);
    let coords = sparse_matrix_to_coordinate_tuple(&m);
    assert_eq!(coords.0.len(), 4);
    assert_eq!(coords.0[3], 7);
    assert_eq!(coords.1[3], 3);
    assert_eq!(coords.2[3], 44.0);

    let entries: Size = (0..m.rows()).map(|r| m.iter_row(r).count()).sum();
    assert_eq!(entries, 4);
    assert_eq!(m.nnz(), 4);
}

#[test]
fn test_operators() {
    let get_matrix = || Matrix::from_elem(2, 3, 4.0);
    let m = get_matrix();

    let negative = Matrix::from_elem(2, 3, -4.0);
    let lvalue_negative = -&m;
    let rvalue_negative = -get_matrix();
    check_close_matrix(&lvalue_negative, &negative);
    check_close_matrix(&rvalue_negative, &negative);

    let matrix_sum = Matrix::from_elem(2, 3, 8.0);
    check_close_matrix(&(&m + &m), &matrix_sum);
    check_close_matrix(&(&m + get_matrix()), &matrix_sum);
    check_close_matrix(&(get_matrix() + &m), &matrix_sum);
    check_close_matrix(&(get_matrix() + get_matrix()), &matrix_sum);

    let matrix_difference = Matrix::from_elem(2, 3, 0.0);
    check_close_matrix(&(&m - &m), &matrix_difference);
    check_close_matrix(&(&m - get_matrix()), &matrix_difference);
    check_close_matrix(&(get_matrix() - &m), &matrix_difference);
    check_close_matrix(&(get_matrix() - get_matrix()), &matrix_difference);

    let scalar_product = Matrix::from_elem(2, 3, 6.0);
    check_close_matrix(&(&m * 1.5), &scalar_product);
    check_close_matrix(&(get_matrix() * 1.5), &scalar_product);
    check_close_matrix(&(1.5 * &m), &scalar_product);
    check_close_matrix(&(1.5 * get_matrix()), &scalar_product);

    let scalar_quotient = Matrix::from_elem(2, 3, 2.0);
    check_close_matrix(&(&m / 2.0), &scalar_quotient);
    check_close_matrix(&(get_matrix() / 2.0), &scalar_quotient);
}

#[test]
fn test_principal_matrix_sqrt() {
    let dims: [Size; 4] = [1, 4, 10, 40];
    for n in dims {
        let rho = create_test_correlation_matrix(n);
        let sqrt_rho = pseudo_sqrt(&rho, SalvagingAlgorithm::Principal).unwrap();

        // matrix is symmetric
        check_close_matrix_tol(&sqrt_rho, &transpose(&sqrt_rho), 1e3 * QL_EPSILON);

        // matrix is square root of original matrix
        check_close_matrix_tol(&(&sqrt_rho * &sqrt_rho), &rho, 1e5 * QL_EPSILON);
    }
}

#[test]
fn test_cholesky_solver_for() {
    let mut rng = MersenneTwisterUniformRng::new(1234);

    let dims: [Size; 5] = [1, 4, 10, 25, 50];
    for n in dims {
        let mut b = Array::new(n);
        for i in 0..n {
            b[i] = rng.next_real();
        }

        let rho = create_test_correlation_matrix(n);
        let chol = cholesky_decomposition(&rho, false).unwrap();
        let x = cholesky_solve_for(&chol, &b).unwrap();

        let diff = (&(&rho * &x) - &b).abs();
        let err = dot_product(&diff, &diff).sqrt();
        let tol = 20.0 * (n as Real).sqrt() * QL_EPSILON;
        assert!(err <= tol, "CholeskySolveFor dim={n}: err={err}, tol={tol}");
    }
}

#[test]
fn test_cholesky_solver_for_incomplete() {
    let n: Size = 4;
    let mut rho = Matrix::zeros(n, n);
    rho[(0, 0)] = 1.0;
    rho[(1, 1)] = 1.0;
    rho[(0, 1)] = 0.9;
    rho[(1, 0)] = 0.9;

    let l = cholesky_decomposition(&rho, true).unwrap();
    check_close_matrix(&(&l * transpose(&l)), &rho);
}

#[test]
fn test_householder_transformation() {
    let mut rng = MersenneTwisterUniformRng::new(1234);

    for i in 1..10 {
        let mut v = Array::new(i);
        let mut x = Array::new(i);
        for j in 0..i {
            v[j] = rng.next_real() - 0.5;
            x[j] = rng.next_real() - 0.5;
        }

        let expected = (Matrix::identity(i) - 2.0 * outer_product(&v, &v)) * &x;
        let calculated = HouseholderTransformation::new(v).apply(&x);
        check_close_array_tol(&calculated, &expected, 1e4 * QL_EPSILON);
    }
}

#[test]
fn test_householder_reflection() {
    let tol = 1e4 * QL_EPSILON;

    let e = |n: Size, m: Size| -> Array {
        let mut arr = Array::new(n);
        arr[m] = 1.0;
        arr
    };

    for i in 0..5 {
        check_close_array_tol(
            &HouseholderReflection::new(e(5, 0)).apply(&e(5, i)).unwrap(),
            &e(5, 0),
            tol,
        );
        check_close_array_tol(
            &HouseholderReflection::new(e(5, 0))
                .apply(&(PI * e(5, i)))
                .unwrap(),
            &(PI * e(5, 0)),
            tol,
        );
        let scale = if i == 0 { 2.0 } else { SQRT_2 };
        check_close_array_tol(
            &HouseholderReflection::new(e(5, 0))
                .apply(&(e(5, i) + e(5, 0)))
                .unwrap(),
            &(scale * e(5, 0)),
            tol,
        );
    }

    // limits
    let mut x = 10.0;
    while x > 1e-50 {
        check_close_array_tol(
            &HouseholderReflection::new(e(3, 0))
                .apply(&Array::from_slice(&[10.0, x, 0.0]))
                .unwrap(),
            &((10.0_f64 * 10.0 + x * x).sqrt() * e(3, 0)),
            tol,
        );
        check_close_array_tol(
            &HouseholderReflection::new(e(3, 0))
                .apply(&Array::from_slice(&[10.0, x, 1e-3]))
                .unwrap(),
            &((10.0_f64 * 10.0 + x * x + 1e-3 * 1e-3).sqrt() * e(3, 0)),
            tol,
        );
        x *= 0.1;
    }

    let mut rng = MersenneTwisterUniformRng::new(1234);

    for i in 0..100 {
        let v = Array::from_slice(&[rng.next_real(), rng.next_real(), rng.next_real()]) - 0.5;
        let u = HouseholderTransformation::new(&v / norm2(&v)).get_matrix();

        let eu = &u * &e(3, i % 3);
        let a = Array::from_slice(&[rng.next_real(), rng.next_real(), rng.next_real()]) - 0.5;

        let refl_vec = HouseholderReflection::new(eu)
            .reflection_vector(&a)
            .unwrap();
        let h = HouseholderTransformation::new(refl_vec).get_matrix();

        check_close_array_tol(&((&u * &h) * &a), &(norm2(&a) * e(3, i % 3)), tol);
    }
}
