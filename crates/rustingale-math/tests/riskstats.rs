//! Port of `test-suite/riskstats.cpp` (QuantLib v1.44).

use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, Real, close};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal, NormalDistribution,
};
use rustingale_math::randomnumbers::SobolRsg;
use rustingale_math::statistics::{
    DownsideStatistics, GenericGaussianStatistics, IncrementalStatistics, MeanAndStdDev,
    RiskStatistics, StatsHolder, UnivariateStatistics,
};
use std::f64::consts::PI;

#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
#[test]
fn test_results() {
    let mut igs = GenericGaussianStatistics::<IncrementalStatistics>::new();
    let mut s = RiskStatistics::new();

    let averages = [-100.0, -1.0, 0.0, 1.0, 100.0];
    let sigmas = [0.1, 1.0, 100.0];
    let n: usize = (1usize << 16) - 1;
    let mut data = vec![0.0; n];
    let weights = vec![1.0; n];

    for &avg in &averages {
        for &sigma in &sigmas {
            let normal = NormalDistribution::new(avg, sigma).unwrap();
            let cumulative = CumulativeNormalDistribution::new(avg, sigma).unwrap();
            let inverse_cum = InverseCumulativeNormal::new(avg, sigma).unwrap();

            let mut rng = SobolRsg::with_seed(1, 0).unwrap();
            let mut data_min = QL_MAX_REAL;
            let mut data_max = QL_MIN_REAL;
            for item in &mut data {
                let val = inverse_cum.value(rng.next_sequence().value[0]);
                *item = val;
                data_min = data_min.min(val);
                data_max = data_max.max(val);
            }

            igs.add_weighted_sequence(&data, &weights).unwrap();
            s.add_weighted_sequence(&data, &weights).unwrap();

            assert_eq!(igs.samples(), n);
            assert_eq!(s.samples(), n);

            let expected_weight_sum: Real = weights.iter().sum();
            let tol = 1e-10;
            assert!((igs.weight_sum() - expected_weight_sum).abs() <= tol);
            assert!((s.weight_sum() - expected_weight_sum).abs() <= tol);

            let tol = 1e-12;
            assert!((igs.min().unwrap() - data_min).abs() <= tol);
            assert!((s.min().unwrap() - data_min).abs() <= tol);
            assert!((igs.max().unwrap() - data_max).abs() <= tol);
            assert!((s.max().unwrap() - data_max).abs() <= tol);

            // mean
            let expected = avg;
            let tol = if expected == 0.0 {
                1.0e-13
            } else {
                expected.abs() * 1.0e-13
            };
            assert!((igs.mean().unwrap() - expected).abs() <= tol);
            assert!((s.mean().unwrap() - expected).abs() <= tol);

            // variance
            let expected = sigma * sigma;
            let tol = expected * 1.0e-1;
            assert!((igs.variance().unwrap() - expected).abs() <= tol);
            assert!((s.variance().unwrap() - expected).abs() <= tol);

            // standardDeviation
            let expected = sigma;
            let tol = expected * 1.0e-1;
            assert!((igs.standard_deviation().unwrap() - expected).abs() <= tol);
            assert!((s.standard_deviation().unwrap() - expected).abs() <= tol);

            // skewness
            let expected = 0.0;
            let tol = 1.0e-4;
            assert!((igs.skewness().unwrap() - expected).abs() <= tol);
            assert!((s.skewness().unwrap() - expected).abs() <= tol);

            // kurtosis
            let expected = 0.0;
            let tol = 1.0e-1;
            assert!((igs.kurtosis().unwrap() - expected).abs() <= tol);
            assert!((s.kurtosis().unwrap() - expected).abs() <= tol);

            // percentile
            let expected = avg;
            let tol = if expected == 0.0 {
                1.0e-3
            } else {
                expected.abs() * 1.0e-3
            };
            assert!((igs.gaussian_percentile(0.5).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_percentile(0.5).unwrap() - expected).abs() <= tol);
            assert!((s.percentile(0.5).unwrap() - expected).abs() <= tol);

            // potential upside
            let upper_tail = avg + 2.0 * sigma;
            let lower_tail = avg - 2.0 * sigma;
            let two_sigma = cumulative.value(upper_tail);

            let expected = upper_tail.max(0.0);
            let tol = if expected == 0.0 {
                1.0e-3
            } else {
                expected.abs() * 1.0e-3
            };
            assert!((igs.gaussian_potential_upside(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_potential_upside(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.potential_upside(two_sigma).unwrap() - expected).abs() <= tol);

            // GenericGaussianStatistics<StatsHolder>
            let h = StatsHolder::new(s.mean().unwrap(), s.standard_deviation().unwrap());
            let test = GenericGaussianStatistics::from_stats(h);
            let expected_pu = s.gaussian_potential_upside(two_sigma).unwrap();
            let calc_pu = test.gaussian_potential_upside(two_sigma).unwrap();
            assert!(close(calc_pu, expected_pu));

            // value-at-risk
            let expected = -(lower_tail.min(0.0));
            let tol = if expected == 0.0 {
                1.0e-3
            } else {
                expected.abs() * 1.0e-3
            };
            assert!((igs.gaussian_value_at_risk(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_value_at_risk(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.value_at_risk(two_sigma).unwrap() - expected).abs() <= tol);

            if avg > 0.0 && sigma < avg {
                igs.reset();
                s.reset();
                continue;
            }

            // expected shortfall
            let expected =
                -(avg - sigma * sigma * normal.value(lower_tail) / (1.0 - two_sigma)).min(0.0);
            let tol = if expected == 0.0 {
                1.0e-4
            } else {
                expected.abs() * 1.0e-2
            };
            assert!((igs.gaussian_expected_shortfall(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_expected_shortfall(two_sigma).unwrap() - expected).abs() <= tol);
            assert!((s.expected_shortfall(two_sigma).unwrap() - expected).abs() <= tol);

            // shortfall
            let expected: Real = 0.5;
            let tol = expected.abs() * 1.0e-3;
            assert!((igs.gaussian_shortfall(avg).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_shortfall(avg).unwrap() - expected).abs() <= tol);
            assert!((s.shortfall(avg).unwrap() - expected).abs() <= tol);

            // average shortfall
            let expected = sigma / (2.0 * PI).sqrt() * 2.0;
            let tol = expected * 1.0e-3;
            assert!((igs.gaussian_average_shortfall(avg).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_average_shortfall(avg).unwrap() - expected).abs() <= tol);
            assert!((s.average_shortfall(avg).unwrap() - expected).abs() <= tol);

            // regret
            let expected = sigma * sigma;
            let tol = expected * 1.0e-1;
            assert!((igs.gaussian_regret(avg).unwrap() - expected).abs() <= tol);
            assert!((s.gaussian_regret(avg).unwrap() - expected).abs() <= tol);
            assert!((s.regret(avg).unwrap() - expected).abs() <= tol);

            // downsideVariance
            let expected = s.downside_variance().unwrap();
            let tol = if expected == 0.0 {
                1.0e-3
            } else {
                expected.abs() * 1.0e-3
            };
            assert!((igs.downside_variance().unwrap() - expected).abs() <= tol);
            assert!((igs.gaussian_downside_variance().unwrap() - expected).abs() <= tol);

            if avg == 0.0 {
                let expected = sigma * sigma;
                let tol = expected * 1.0e-3;
                assert!((igs.downside_variance().unwrap() - expected).abs() <= tol);
                assert!((igs.gaussian_downside_variance().unwrap() - expected).abs() <= tol);
                assert!((s.downside_variance().unwrap() - expected).abs() <= tol);
                assert!((s.gaussian_downside_variance().unwrap() - expected).abs() <= tol);
            }

            igs.reset();
            s.reset();
        }
    }
}
