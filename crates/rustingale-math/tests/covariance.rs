//! Port of `test-suite/covariance.cpp` (QuantLib v1.44).

use rustingale_core::{Real, Size};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::{
    CovarianceDecomposition, SalvagingAlgorithm, get_covariance, pseudo_sqrt, rank_reduced_sqrt,
};
use rustingale_math::statistics::SequenceStatistics;

fn norm(m: &Matrix) -> Real {
    let mut sum = 0.0;
    for i in 0..m.rows() {
        for j in 0..m.columns() {
            sum += m[(i, j)] * m[(i, j)];
        }
    }
    sum.sqrt()
}

#[test]
fn test_rank_reduction() {
    let n: Size = 3;

    #[rustfmt::skip]
    let bad_corr = Matrix::from_row_slice(n, n, &[
        1.0, 0.9, 0.7,
        0.9, 1.0, 0.3,
        0.7, 0.3, 1.0,
    ]);

    #[rustfmt::skip]
    let good_corr = Matrix::from_row_slice(n, n, &[
        1.00000000000,     0.894024408508599, 0.696319066114392,
        0.894024408508599, 1.00000000000,     0.300969036104592,
        0.696319066114392, 0.300969036104592, 1.00000000000,
    ]);

    let b = rank_reduced_sqrt(&bad_corr, 3, 1.0, SalvagingAlgorithm::Spectral).unwrap();
    let calc_corr = &b * b.transpose();

    for i in 0..n {
        for j in 0..n {
            let expected = good_corr[(i, j)];
            let calculated = calc_corr[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "Salvaging correlation with spectral alg through rankReducedSqrt cor[{i}][{j}]: calculated={calculated:.10}, expected={expected:.10}"
            );
        }
    }

    #[rustfmt::skip]
    let bad_cov = Matrix::from_row_slice(n, n, &[
        0.04000, 0.03240, 0.02240,
        0.03240, 0.03240, 0.00864,
        0.02240, 0.00864, 0.02560,
    ]);

    let _b_pseudo = pseudo_sqrt(&bad_cov, SalvagingAlgorithm::Spectral).unwrap();
    let b = rank_reduced_sqrt(&bad_cov, 3, 1.0, SalvagingAlgorithm::Spectral).unwrap();
    let good_cov = &b * b.transpose();

    let error = norm(&(&good_cov - &bad_cov));
    assert!(
        error <= 4.0e-4,
        "{error:e} error while salvaging covariance matrix with spectral alg through rankReducedSqrt"
    );
}

#[test]
fn test_salvaging_matrix() {
    let n: Size = 3;

    #[rustfmt::skip]
    let bad_corr = Matrix::from_row_slice(n, n, &[
        1.0, 0.9, 0.7,
        0.9, 1.0, 0.3,
        0.7, 0.3, 1.0,
    ]);

    #[rustfmt::skip]
    let good_corr = Matrix::from_row_slice(n, n, &[
        1.00000000000,     0.894024408508599, 0.696319066114392,
        0.894024408508599, 1.00000000000,     0.300969036104592,
        0.696319066114392, 0.300969036104592, 1.00000000000,
    ]);

    let b = pseudo_sqrt(&bad_corr, SalvagingAlgorithm::Spectral).unwrap();
    let calc_corr = &b * b.transpose();

    for i in 0..n {
        for j in 0..n {
            let expected = good_corr[(i, j)];
            let calculated = calc_corr[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "SalvagingCorrelation with spectral alg cor[{i}][{j}]: calculated={calculated:.10}, expected={expected:.10}"
            );
        }
    }

    #[rustfmt::skip]
    let bad_cov = Matrix::from_row_slice(n, n, &[
        0.04000, 0.03240, 0.02240,
        0.03240, 0.03240, 0.00864,
        0.02240, 0.00864, 0.02560,
    ]);

    let b = pseudo_sqrt(&bad_cov, SalvagingAlgorithm::Spectral).unwrap();
    let good_cov = &b * b.transpose();

    let error = norm(&(&good_cov - &bad_cov));
    assert!(
        error <= 4.0e-4,
        "{error:e} error while salvaging covariance matrix with spectral alg"
    );
}

#[test]
fn test_covariance() {
    let data: [[Real; 2]; 5] = [
        [3.0, 9.0],
        [2.0, 7.0],
        [4.0, 12.0],
        [5.0, 15.0],
        [6.0, 17.0],
    ];
    let weights = [1.0; 5];
    let n = data[0].len();

    #[rustfmt::skip]
    let exp_cor = Matrix::from_row_slice(n, n, &[
        1.0000000000000000, 0.9970544855015813,
        0.9970544855015813, 1.0000000000000000,
    ]);

    let mut s = SequenceStatistics::new(n);
    for (row, &w) in data.iter().zip(weights.iter()) {
        s.add_weighted(row, w).unwrap();
    }

    let std_devs = s.standard_deviation().unwrap();
    let calc_cov = s.covariance().unwrap();
    let calc_cor = s.correlation().unwrap();

    let mut exp_cov = Matrix::zeros(n, n);
    for i in 0..n {
        exp_cov[(i, i)] = std_devs[i] * std_devs[i];
        for j in 0..i {
            let val = exp_cor[(i, j)] * std_devs[i] * std_devs[j];
            exp_cov[(i, j)] = val;
            exp_cov[(j, i)] = val;
        }
    }

    for i in 0..n {
        for j in 0..n {
            let expected = exp_cor[(i, j)];
            let calculated = calc_cor[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "SequenceStatistics cor[{i}][{j}]: calculated={calculated:.10}, expected={expected:.10}"
            );

            let expected = exp_cov[(i, j)];
            let calculated = calc_cov[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "SequenceStatistics cov[{i}][{j}]: calculated={calculated:.10}, expected={expected:.10}"
            );
        }
    }

    let calc_cov = get_covariance(&std_devs, &exp_cor).unwrap();
    for i in 0..n {
        for j in 0..n {
            let calculated = calc_cov[(i, j)];
            let expected = exp_cov[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "getCovariance cov[{i}][{j}]: calculated={calculated:.10}, expected={expected:.10}"
            );
        }
    }

    let cov_decomposition = CovarianceDecomposition::new(&exp_cov).unwrap();
    let calc_cor = cov_decomposition.correlation_matrix();
    let calc_std = cov_decomposition.standard_deviations();

    for i in 0..n {
        let calculated = calc_std[i];
        let expected = std_devs[i];
        assert!(
            (calculated - expected).abs() <= 1.0e-16,
            "CovarianceDecomposition standardDev[{i}]: calculated={calculated:.16e}, expected={expected:.16e}"
        );
        for j in 0..n {
            let calculated = calc_cor[(i, j)];
            let expected = exp_cor[(i, j)];
            assert!(
                (calculated - expected).abs() <= 1.0e-14,
                "CovarianceDecomposition corr[{i}][{j}]: calculated={calculated:.14e}, expected={expected:.14e}"
            );
        }
    }
}
