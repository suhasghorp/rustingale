//! Port of `test-suite/stats.cpp` (QuantLib v1.44).

use rustingale_core::{Real, Size, close_enough};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{InverseCumulativeRng, MersenneTwisterUniformRng};
use rustingale_math::statistics::{
    ConvergenceStatistics, GenericSequenceStatistics, IncrementalStatistics, Statistics,
    UnivariateStatistics,
};

const DATA: [Real; 10] = [3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 7.0];
const WEIGHTS: [Real; 10] = [1.0; 10];

fn check_univariate<S: UnivariateStatistics>(name: &str) {
    let mut s = S::default();
    for (&d, &w) in DATA.iter().zip(WEIGHTS.iter()) {
        s.add_weighted(d, w).unwrap();
    }

    assert_eq!(s.samples(), DATA.len(), "{name}: wrong number of samples");

    let expected_weight_sum: Real = WEIGHTS.iter().sum();
    assert_eq!(
        s.weight_sum(),
        expected_weight_sum,
        "{name}: wrong sum of weights"
    );

    let expected_min = DATA.iter().copied().fold(Real::INFINITY, Real::min);
    assert_eq!(s.min().unwrap(), expected_min, "{name}: wrong min");

    let expected_max = DATA.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    assert_eq!(s.max().unwrap(), expected_max, "{name}: wrong max");

    let tol = 1.0e-9;

    let expected = 4.3;
    let calc = s.mean().unwrap();
    assert!(
        (calc - expected).abs() <= tol,
        "{name}: mean {calc} != {expected}"
    );

    let expected = 2.233_333_333_33;
    let calc = s.variance().unwrap();
    assert!(
        (calc - expected).abs() <= tol,
        "{name}: variance {calc} != {expected}"
    );

    let expected = 1.494_434_118_1;
    let calc = s.standard_deviation().unwrap();
    assert!(
        (calc - expected).abs() <= tol,
        "{name}: std dev {calc} != {expected}"
    );

    let expected = 0.359_543_071_407;
    let calc = s.skewness().unwrap();
    assert!(
        (calc - expected).abs() <= tol,
        "{name}: skewness {calc} != {expected}"
    );

    let expected = -0.151_799_637_209;
    let calc = s.kurtosis().unwrap();
    assert!(
        (calc - expected).abs() <= tol,
        "{name}: kurtosis {calc} != {expected}"
    );
}

fn check_sequence<S: UnivariateStatistics>(name: &str, dimension: Size) {
    let mut ss = GenericSequenceStatistics::<S>::new(dimension);
    for (&d, &w) in DATA.iter().zip(WEIGHTS.iter()) {
        let temp = vec![d; dimension];
        ss.add_weighted(&temp, w).unwrap();
    }

    assert_eq!(
        ss.samples(),
        DATA.len(),
        "SequenceStatistics<{name}>: wrong samples"
    );
    let expected_weight_sum: Real = WEIGHTS.iter().sum();
    assert_eq!(ss.weight_sum(), expected_weight_sum);

    let expected_min = DATA.iter().copied().fold(Real::INFINITY, Real::min);
    for (i, &c) in ss.min().unwrap().iter().enumerate() {
        assert_eq!(c, expected_min, "dim {i}: min mismatch");
    }

    let expected_max = DATA.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    for (i, &c) in ss.max().unwrap().iter().enumerate() {
        assert_eq!(c, expected_max, "dim {i}: max mismatch");
    }

    let tol = 1.0e-9;

    let expected = 4.3;
    for (i, &c) in ss.mean().unwrap().iter().enumerate() {
        assert!(
            (c - expected).abs() <= tol,
            "dim {i}: mean {c} != {expected}"
        );
    }

    let expected = 2.233_333_333_33;
    for (i, &c) in ss.variance().unwrap().iter().enumerate() {
        assert!(
            (c - expected).abs() <= tol,
            "dim {i}: variance {c} != {expected}"
        );
    }

    let expected = 1.494_434_118_1;
    for (i, &c) in ss.standard_deviation().unwrap().iter().enumerate() {
        assert!(
            (c - expected).abs() <= tol,
            "dim {i}: std dev {c} != {expected}"
        );
    }

    let expected = 0.359_543_071_407;
    for (i, &c) in ss.skewness().unwrap().iter().enumerate() {
        assert!(
            (c - expected).abs() <= tol,
            "dim {i}: skewness {c} != {expected}"
        );
    }

    let expected = -0.151_799_637_209;
    for (i, &c) in ss.kurtosis().unwrap().iter().enumerate() {
        assert!(
            (c - expected).abs() <= tol,
            "dim {i}: kurtosis {c} != {expected}"
        );
    }
}

fn check_convergence<S: UnivariateStatistics>(name: &str) {
    let mut stats = ConvergenceStatistics::<S>::new();
    for x in 1..=8 {
        stats.add(Real::from(x));
    }

    assert_eq!(
        stats.convergence_table().len(),
        3,
        "ConvergenceStatistics<{name}> size1"
    );
    let tol = 1.0e-9;
    let last = stats.convergence_table().last().unwrap();
    assert!((last.1 - 4.0).abs() <= tol);
    assert_eq!(last.0, 7);

    stats.reset();
    for x in 1..=4 {
        stats.add(Real::from(x));
    }
    assert_eq!(
        stats.convergence_table().len(),
        2,
        "ConvergenceStatistics<{name}> size2"
    );
    let last = stats.convergence_table().last().unwrap();
    assert!((last.1 - 2.0).abs() <= tol);
    assert_eq!(last.0, 3);
}

#[test]
fn test_statistics() {
    check_univariate::<IncrementalStatistics>("IncrementalStatistics");
    check_univariate::<Statistics>("Statistics");
}

#[test]
fn test_sequence_statistics() {
    check_sequence::<IncrementalStatistics>("IncrementalStatistics", 5);
    check_sequence::<Statistics>("Statistics", 5);
}

#[test]
fn test_convergence_statistics() {
    check_convergence::<IncrementalStatistics>("IncrementalStatistics");
    check_convergence::<Statistics>("Statistics");
}

#[test]
fn test_incremental_statistics() {
    let mut mt = MersenneTwisterUniformRng::new(42);
    let mut stat = IncrementalStatistics::new();

    for _ in 0..500_000 {
        let x = 2.0 * (mt.next_real() - 0.5) * 1234.0;
        let w = mt.next_real();
        stat.add_weighted(x, w).unwrap();
    }

    assert_eq!(stat.samples(), 500_000);
    let mut failures = Vec::new();
    let mut check_inc = |name: &str, actual: Real, expected: Real| {
        if !close_enough(actual, expected) {
            failures.push(format!(
                "{name}: actual={actual:.17e}, expected={expected:.17e}, rel_err={:.3e}",
                (actual - expected).abs() / expected.abs()
            ));
        }
    };
    check_inc("weight_sum", stat.weight_sum(), 2.500_362_360_067_674_9e+05);
    check_inc("mean", stat.mean().unwrap(), 4.912_232_596_429_384_5e-01);
    check_inc(
        "variance",
        stat.variance().unwrap(),
        5.070_650_395_968_332_9e+05,
    );
    check_inc(
        "standard_deviation",
        stat.standard_deviation().unwrap(),
        7.120_849_946_437_807_6e+02,
    );
    check_inc(
        "error_estimate",
        stat.error_estimate().unwrap(),
        1.007_040_256_987_607_6e+00,
    );
    check_inc(
        "skewness",
        stat.skewness().unwrap(),
        -1.736_016_932_672_003_8e-03,
    );
    check_inc(
        "kurtosis",
        stat.kurtosis().unwrap(),
        -1.199_074_256_208_539_5e+00,
    );
    check_inc("min", stat.min().unwrap(), -1.233_994_504_563_976_1e+03);
    check_inc("max", stat.max().unwrap(), 1.233_995_830_800_849_9e+03);
    check_inc(
        "downside_variance",
        stat.downside_variance().unwrap(),
        5.078_677_614_697_524_7e+05,
    );
    check_inc(
        "downside_deviation",
        stat.downside_deviation().unwrap(),
        7.126_484_136_443_106_1e+02,
    );
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));

    // Numerical stability test with huge mean
    let mut normal_gen =
        InverseCumulativeRng::<MersenneTwisterUniformRng, InverseCumulativeNormal>::new(mt);
    let mut stat2 = IncrementalStatistics::new();

    for _ in 0..500_000 {
        let x = normal_gen.next().value * 1e-1 + 1e8;
        stat2.add_weighted(x, 1.0).unwrap();
    }

    let tol = 1e-5;
    let var = stat2.variance().unwrap();
    assert!(
        (var - 1e-2).abs() <= tol,
        "variance {var} out of range 1e-2 +- {tol}"
    );
}
