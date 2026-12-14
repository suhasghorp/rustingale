//! Port of `test-suite/lowdiscrepancysequences.cpp` (QuantLib v1.44).

use rustingale_core::{BigNatural, Real, Size};
use rustingale_math::randomnumbers::{
    Burley2020SobolRsg, DirectionIntegers, FaureRsg, HaltonRsg, LatticeRsg, LatticeRule,
    LatticeRuleType, MersenneTwisterUniformRng, PPMT_MAX_DIM, PRIMITIVE_POLYNOMIALS,
    RandomSequenceGenerator, RandomizedLDS, SeedGenerator, SequenceGenerator, SobolRsg,
};
use rustingale_math::statistics::{DiscrepancyStatistics, SequenceStatistics};

#[test]
fn test_seed_generator() {
    let _ = SeedGenerator::get();
}

#[test]
fn test_polynomials_modulo_two() {
    const JJ: [Size; 27] = [
        1, 1, 2, 2, 6, 6, 18, 16, 48, 60, 176, 144, 630, 756, 1800, 2048, 7710, 7776, 27594, 24000,
        84672, 120_032, 356_960, 276_480, 1_296_000, 1_719_900, 4_202_496,
    ];

    let mut i = 0usize;
    let mut j = 0usize;
    let mut n = 0usize;
    let mut polynomial = 0i64;
    while n < PPMT_MAX_DIM || polynomial != -1 {
        if polynomial == -1 {
            i += 1;
            j = 0;
        }
        polynomial = PRIMITIVE_POLYNOMIALS[i][j];
        if polynomial == -1 {
            n -= 1;
            assert_eq!(
                j,
                JJ[i],
                "Only {j} polynomials in degree {} instead of {}",
                i + 1,
                JJ[i]
            );
        }
        j += 1;
        n += 1;
    }
}

#[test]
fn test_randomized_low_discrepancy_sequence() {
    let mut rldsg = RandomizedLDS::<SobolRsg>::with_seeds(PPMT_MAX_DIM, 0, 0).unwrap();
    rldsg.next_sequence();
    rldsg.last_sequence();
    rldsg.next_randomizer();

    let t1 = SobolRsg::default_for_dim(PPMT_MAX_DIM).unwrap();
    let t2 =
        RandomSequenceGenerator::<MersenneTwisterUniformRng>::from_seed(PPMT_MAX_DIM, 0).unwrap();
    let mut rldsg2 = RandomizedLDS::new(t1.clone(), t2).unwrap();
    rldsg2.next_sequence();
    rldsg2.last_sequence();
    rldsg2.next_randomizer();

    let mut rldsg3 = RandomizedLDS::from_lds(t1).unwrap();
    rldsg3.next_sequence();
    rldsg3.last_sequence();
    rldsg3.next_randomizer();
}

fn check_randomized_lattice_rule(name: LatticeRuleType, name_str: &str) {
    let max_dim = 30;
    let n = 1024;
    let number_batches = 32;

    let z = LatticeRule::get_rule(name, n as i32).unwrap();
    let lattice_generator = LatticeRsg::new(max_dim, z, n).unwrap();

    let seed = 12_345_678;
    let rng = MersenneTwisterUniformRng::new(seed);
    let rsg = RandomSequenceGenerator::new(max_dim, rng).unwrap();
    let mut rldsg = RandomizedLDS::new(lattice_generator, rsg).unwrap();

    let mut outer_stats = SequenceStatistics::new(max_dim);
    for _ in 0..number_batches {
        let mut inner_stats = SequenceStatistics::new(max_dim);
        for _ in 0..n {
            inner_stats.add(&rldsg.next_sequence().value).unwrap();
        }
        outer_stats.add(&inner_stats.mean().unwrap()).unwrap();
        rldsg.next_randomizer();
    }

    let means = outer_stats.mean().unwrap();
    let sds = outer_stats.error_estimate().unwrap();

    let tolerance = 4.0;
    for i in 0..max_dim {
        let error_in_sds = (means[i] - 0.5) / sds[i];
        assert!(
            error_in_sds.abs() <= tolerance,
            "Lattice generator {name_str} returns a mean of {} with error equal to {error_in_sds} standard deviations in dimension {i}",
            means[i]
        );
    }
}

#[test]
fn test_randomized_lattices() {
    check_randomized_lattice_rule(LatticeRuleType::A, "A");
    check_randomized_lattice_rule(LatticeRuleType::B, "B");
    check_randomized_lattice_rule(LatticeRuleType::C, "C");
    check_randomized_lattice_rule(LatticeRuleType::D, "D");
}

#[test]
#[allow(
    clippy::items_after_statements,
    reason = "QuantLib test helper table next to assertions"
)]
fn test_sobol() {
    let tolerance = 1.0e-15;

    // testing max dimensionality
    let dimensionality = PPMT_MAX_DIM;
    let seed = 123_456;
    let mut rsg = SobolRsg::with_seed(dimensionality, seed).unwrap();
    let points = 100;
    for _ in 0..points {
        let point = &rsg.next_sequence().value;
        assert_eq!(
            point.len(),
            dimensionality,
            "Sobol sequence generator returns wrong dimensionality"
        );
    }

    // testing homogeneity properties
    let dimensionality = 33;
    let mut rsg = SobolRsg::with_seed(dimensionality, seed).unwrap();
    let mut stat = SequenceStatistics::new(dimensionality);
    let mut k = 0;
    for j in 1..5u32 {
        let points = (1usize << j) - 1;
        while k < points {
            stat.add(&rsg.next_sequence().value).unwrap();
            k += 1;
        }
        let mean = stat.mean().unwrap();
        for (i, &m) in mean.iter().enumerate() {
            let error = (m - 0.5).abs();
            assert!(
                error <= tolerance,
                "dim {}: mean ({m}) at end of cycle {} is not 0.5 (error = {error})",
                i + 1,
                j + 1
            );
        }
    }

    // testing first dimension (van der Corput sequence)
    const VAN_DER_CORPUT_MOD_2: [Real; 31] = [
        0.50000, 0.75000, 0.25000, 0.37500, 0.87500, 0.62500, 0.12500, 0.18750, 0.68750, 0.93750,
        0.43750, 0.31250, 0.81250, 0.56250, 0.06250, 0.09375, 0.59375, 0.84375, 0.34375, 0.46875,
        0.96875, 0.71875, 0.21875, 0.15625, 0.65625, 0.90625, 0.40625, 0.28125, 0.78125, 0.53125,
        0.03125,
    ];

    let mut rsg = SobolRsg::default_for_dim(1).unwrap();
    for (i, &expected) in VAN_DER_CORPUT_MOD_2.iter().enumerate() {
        let point = &rsg.next_sequence().value;
        let error = (point[0] - expected).abs();
        assert!(
            error <= tolerance,
            "draw {} ({}) in 1-D Sobol sequence != {expected} (error = {error})",
            i + 1,
            point[0]
        );
    }
}

#[test]
#[allow(
    clippy::items_after_statements,
    reason = "QuantLib test helper table next to assertions"
)]
fn test_faure() {
    let tolerance = 1.0e-15;

    // testing "high" dimensionality
    let dimensionality = PPMT_MAX_DIM;
    let mut rsg = FaureRsg::new(dimensionality).unwrap();
    for _ in 0..100 {
        let point = &rsg.next_sequence().value;
        assert_eq!(point.len(), dimensionality);
    }

    // 1-dimension Faure (van der Corput sequence base 2)
    const VAN_DER_CORPUT_MOD_2: [Real; 31] = [
        0.50000, 0.75000, 0.25000, 0.37500, 0.87500, 0.62500, 0.12500, 0.18750, 0.68750, 0.93750,
        0.43750, 0.31250, 0.81250, 0.56250, 0.06250, 0.09375, 0.59375, 0.84375, 0.34375, 0.46875,
        0.96875, 0.71875, 0.21875, 0.15625, 0.65625, 0.90625, 0.40625, 0.28125, 0.78125, 0.53125,
        0.03125,
    ];
    let mut rsg = FaureRsg::new(1).unwrap();
    for (i, &expected) in VAN_DER_CORPUT_MOD_2.iter().enumerate() {
        let point = &rsg.next_sequence().value;
        let error = (point[0] - expected).abs();
        assert!(error <= tolerance, "draw {} dim 1: error = {error}", i + 1);
    }

    // 2nd dimension of 2-D Faure sequence
    const FAURE_DIM_TWO_OF_TWO: [Real; 31] = [
        0.50000, 0.25000, 0.75000, 0.37500, 0.87500, 0.12500, 0.62500, 0.31250, 0.81250, 0.06250,
        0.56250, 0.18750, 0.68750, 0.43750, 0.93750, 0.46875, 0.96875, 0.21875, 0.71875, 0.09375,
        0.59375, 0.34375, 0.84375, 0.15625, 0.65625, 0.40625, 0.90625, 0.28125, 0.78125, 0.03125,
        0.53125,
    ];
    let mut rsg = FaureRsg::new(2).unwrap();
    for i in 0..31 {
        let point = &rsg.next_sequence().value;
        assert!((point[0] - VAN_DER_CORPUT_MOD_2[i]).abs() <= tolerance);
        assert!((point[1] - FAURE_DIM_TWO_OF_TWO[i]).abs() <= tolerance);
    }

    // 3-dimension Faure sequence (base 3)
    const FAURE_D1_OF_3: [Real; 8] = [
        1.0 / 3.0,
        2.0 / 3.0,
        7.0 / 9.0,
        1.0 / 9.0,
        4.0 / 9.0,
        5.0 / 9.0,
        8.0 / 9.0,
        2.0 / 9.0,
    ];
    const FAURE_D2_OF_3: [Real; 8] = [
        1.0 / 3.0,
        2.0 / 3.0,
        1.0 / 9.0,
        4.0 / 9.0,
        7.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
        8.0 / 9.0,
    ];
    const FAURE_D3_OF_3: [Real; 8] = [
        1.0 / 3.0,
        2.0 / 3.0,
        4.0 / 9.0,
        7.0 / 9.0,
        1.0 / 9.0,
        8.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
    ];
    let mut rsg = FaureRsg::new(3).unwrap();
    for i in 0..8 {
        let point = &rsg.next_sequence().value;
        assert!((point[0] - FAURE_D1_OF_3[i]).abs() <= tolerance);
        assert!((point[1] - FAURE_D2_OF_3[i]).abs() <= tolerance);
        assert!((point[2] - FAURE_D3_OF_3[i]).abs() <= tolerance);
    }
}

#[test]
#[allow(
    clippy::items_after_statements,
    reason = "QuantLib test helper table next to assertions"
)]
fn test_halton() {
    let tolerance = 1.0e-15;

    let mut rsg = HaltonRsg::new(PPMT_MAX_DIM, 0, false, false).unwrap();
    for _ in 0..100 {
        assert_eq!(rsg.next_sequence().value.len(), PPMT_MAX_DIM);
    }

    const VAN_DER_CORPUT_MOD_2: [Real; 31] = [
        0.50000, 0.25000, 0.75000, 0.12500, 0.62500, 0.37500, 0.87500, 0.06250, 0.56250, 0.31250,
        0.81250, 0.18750, 0.68750, 0.43750, 0.93750, 0.03125, 0.53125, 0.28125, 0.78125, 0.15625,
        0.65625, 0.40625, 0.90625, 0.09375, 0.59375, 0.34375, 0.84375, 0.21875, 0.71875, 0.46875,
        0.96875,
    ];
    let mut rsg = HaltonRsg::new(1, 0, false, false).unwrap();
    for &expected in &VAN_DER_CORPUT_MOD_2 {
        let point = &rsg.next_sequence().value;
        assert!((point[0] - expected).abs() <= tolerance);
    }

    const VAN_DER_CORPUT_MOD_3: [Real; 26] = [
        1.0 / 3.0,
        2.0 / 3.0,
        1.0 / 9.0,
        4.0 / 9.0,
        7.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
        8.0 / 9.0,
        1.0 / 27.0,
        10.0 / 27.0,
        19.0 / 27.0,
        4.0 / 27.0,
        13.0 / 27.0,
        22.0 / 27.0,
        7.0 / 27.0,
        16.0 / 27.0,
        25.0 / 27.0,
        2.0 / 27.0,
        11.0 / 27.0,
        20.0 / 27.0,
        5.0 / 27.0,
        14.0 / 27.0,
        23.0 / 27.0,
        8.0 / 27.0,
        17.0 / 27.0,
        26.0 / 27.0,
    ];
    let mut rsg = HaltonRsg::new(2, 0, false, false).unwrap();
    for i in 0..26 {
        let point = &rsg.next_sequence().value;
        assert!((point[0] - VAN_DER_CORPUT_MOD_2[i]).abs() <= tolerance);
        assert!((point[1] - VAN_DER_CORPUT_MOD_3[i]).abs() <= tolerance);
    }

    // testing homogeneity properties
    let dimensionality = 33;
    let mut rsg = HaltonRsg::new(dimensionality, 0, false, false).unwrap();
    let mut stat = SequenceStatistics::new(dimensionality);
    let mut k = 0;
    for j in 1..5u32 {
        let points = (1usize << j) - 1;
        while k < points {
            stat.add(&rsg.next_sequence().value).unwrap();
            k += 1;
        }
        let mean = stat.mean().unwrap();
        assert!((mean[0] - 0.5).abs() <= tolerance);
    }

    let mut rsg = HaltonRsg::new(dimensionality, 0, false, false).unwrap();
    stat.reset(dimensionality);
    k = 0;
    for j in 1..3u32 {
        let points = 3usize.pow(j) - 1;
        while k < points {
            stat.add(&rsg.next_sequence().value).unwrap();
            k += 1;
        }
        let mean = stat.mean().unwrap();
        assert!((mean[1] - 0.5).abs() <= tolerance);
    }
}

const DIMENSIONALITY: [Size; 8] = [2, 3, 5, 10, 15, 30, 50, 100];

const DIM002_DISCR_SOBOL: [Real; 6] = [8.33e-4, 4.32e-4, 2.24e-4, 1.12e-4, 5.69e-5, 2.14e-5];
const DIM002_DISCR_MT: [Real; 7] = [
    8.84e-3, 5.42e-3, 5.23e-3, 4.47e-3, 4.75e-3, 3.11e-3, 2.97e-3,
];
const DIM002_DISCR_PLAIN_HALTON: [Real; 7] = [
    1.26e-3, 6.73e-4, 3.35e-4, 1.91e-4, 1.11e-4, 5.05e-5, 2.42e-5,
];
const DIM002_DISCR_RSHIFT_HALTON: [Real; 2] = [1.32e-3, 7.25e-4];
const DIM002_DISCR_RSTRSH_HALTON: [Real; 2] = [1.35e-3, 9.43e-4];
const DIM002_DISCR_RSTART_HALTON: [Real; 2] = [1.08e-3, 6.40e-4];
const DIM002_DISCR_UNIT_SOBOL: [Real; 6] = [8.33e-4, 4.32e-4, 2.24e-4, 1.12e-4, 5.69e-5, 2.14e-5];

const DIM003_DISCR_SOBOL: [Real; 7] = [
    1.21e-3, 6.37e-4, 3.40e-4, 1.75e-4, 9.21e-5, 4.79e-5, 2.56e-5,
];
const DIM003_DISCR_MT: [Real; 7] = [
    7.02e-3, 4.94e-3, 4.82e-3, 4.91e-3, 3.33e-3, 2.80e-3, 2.62e-3,
];
const DIM003_DISCR_PLAIN_HALTON: [Real; 7] = [
    1.63e-3, 9.62e-4, 4.83e-4, 2.67e-4, 1.41e-4, 7.64e-5, 3.93e-5,
];
const DIM003_DISCR_RSHIFT_HALTON: [Real; 2] = [1.96e-3, 1.03e-3];
const DIM003_DISCR_RSTRSH_HALTON: [Real; 2] = [2.17e-3, 1.54e-3];
const DIM003_DISCR_RSTART_HALTON: [Real; 2] = [1.48e-3, 7.77e-4];
const DIM003_DISCR_UNIT_SOBOL: [Real; 7] = [
    1.21e-3, 6.37e-4, 3.40e-4, 1.75e-4, 9.21e-5, 4.79e-5, 2.56e-5,
];

const DIM005_DISCR_SOBOL: [Real; 7] = [
    1.59e-3, 9.55e-4, 5.33e-4, 3.22e-4, 1.63e-4, 9.41e-5, 5.19e-5,
];
const DIM005_DISCR_MT: [Real; 7] = [
    4.28e-3, 3.48e-3, 2.48e-3, 1.98e-3, 1.57e-3, 1.39e-3, 6.33e-4,
];
const DIM005_DISCR_PLAIN_HALTON: [Real; 7] = [
    1.93e-3, 1.23e-3, 6.89e-4, 4.22e-4, 2.13e-4, 1.25e-4, 7.17e-5,
];
const DIM005_DISCR_RSHIFT_HALTON: [Real; 2] = [2.02e-3, 1.36e-3];
const DIM005_DISCR_RSTRSH_HALTON: [Real; 2] = [2.11e-3, 1.25e-3];
const DIM005_DISCR_RSTART_HALTON: [Real; 2] = [1.74e-3, 1.08e-3];
const DIM005_DISCR_UNIT_SOBOL: [Real; 7] = [
    1.85e-3, 9.39e-4, 5.19e-4, 2.99e-4, 1.75e-4, 9.51e-5, 5.55e-5,
];

const DIM010_DISCR_JAECKEL_SOBOL: [Real; 7] = [
    7.08e-4, 5.31e-4, 3.60e-4, 2.18e-4, 1.57e-4, 1.12e-4, 6.39e-5,
];
const DIM010_DISCR_SOBLEV_SOBOL: [Real; 7] = [
    7.01e-4, 5.10e-4, 3.28e-4, 2.21e-4, 1.57e-4, 1.08e-4, 6.38e-5,
];
const DIM010_DISCR_MT: [Real; 7] = [
    8.83e-4, 6.56e-4, 4.87e-4, 3.37e-4, 3.06e-4, 1.73e-4, 1.43e-4,
];
const DIM010_DISCR_PLAIN_HALTON: [Real; 7] = [
    1.23e-3, 6.89e-4, 4.03e-4, 2.83e-4, 1.61e-4, 1.08e-4, 6.69e-5,
];
const DIM010_DISCR_RSHIFT_HALTON: [Real; 2] = [9.25e-4, 6.40e-4];
const DIM010_DISCR_RSTRSH_HALTON: [Real; 2] = [8.41e-4, 5.42e-4];
const DIM010_DISCR_RSTART_HALTON: [Real; 2] = [7.89e-4, 5.33e-4];
const DIM010_DISCR_UNIT_SOBOL: [Real; 7] = [
    7.67e-4, 4.92e-4, 3.47e-4, 2.34e-4, 1.39e-4, 9.47e-5, 5.72e-5,
];

const DIM015_DISCR_JAECKEL_SOBOL: [Real; 7] = [
    1.59e-4, 1.23e-4, 7.73e-5, 5.51e-5, 3.91e-5, 2.73e-5, 1.96e-5,
];
const DIM015_DISCR_SOBLEV_SOBOL: [Real; 7] = [
    1.48e-4, 1.06e-4, 8.19e-5, 6.29e-5, 4.16e-5, 2.54e-5, 1.73e-5,
];
const DIM015_DISCR_MT: [Real; 7] = [
    1.63e-4, 1.12e-4, 8.36e-5, 6.09e-5, 4.34e-5, 2.95e-5, 2.10e-5,
];
const DIM015_DISCR_PLAIN_HALTON: [Real; 7] = [
    5.75e-4, 3.12e-4, 1.70e-4, 9.89e-5, 5.33e-5, 3.45e-5, 2.11e-5,
];
const DIM015_DISCR_RSHIFT_HALTON: [Real; 2] = [1.75e-4, 1.19e-4];
const DIM015_DISCR_RSTRSH_HALTON: [Real; 2] = [1.66e-4, 1.34e-4];
const DIM015_DISCR_RSTART_HALTON: [Real; 2] = [2.09e-4, 1.30e-4];
const DIM015_DISCR_UNIT_SOBOL: [Real; 7] = [
    2.24e-4, 1.39e-4, 9.86e-5, 6.02e-5, 4.39e-5, 3.06e-5, 2.32e-5,
];

const DIM030_DISCR_JAECKEL_SOBOL: [Real; 7] = [
    6.43e-7, 5.28e-7, 3.88e-7, 2.49e-7, 2.09e-7, 1.55e-7, 1.07e-7,
];
const DIM030_DISCR_SOBLEV_SOBOL: [Real; 7] = [
    1.03e-6, 6.06e-7, 3.81e-7, 2.71e-7, 2.68e-7, 1.73e-7, 1.21e-7,
];
const DIM030_DISCR_MT: [Real; 7] = [
    4.38e-7, 3.25e-7, 4.47e-7, 2.85e-7, 2.03e-7, 1.50e-7, 1.17e-7,
];
const DIM030_DISCR_PLAIN_HALTON: [Real; 7] = [
    4.45e-4, 2.23e-4, 1.11e-4, 5.56e-5, 2.78e-5, 1.39e-5, 6.95e-6,
];
const DIM030_DISCR_RSHIFT_HALTON: [Real; 2] = [8.11e-7, 6.05e-7];
const DIM030_DISCR_RSTRSH_HALTON: [Real; 2] = [1.85e-6, 1.03e-6];
const DIM030_DISCR_RSTART_HALTON: [Real; 2] = [4.42e-7, 4.64e-7];
const DIM030_DISCR_UNIT_SOBOL: [Real; 7] = [
    4.35e-5, 2.17e-5, 1.09e-5, 5.43e-6, 2.73e-6, 1.37e-6, 6.90e-7,
];

const DIM050_DISCR_JAECKEL_SOBOL: [Real; 7] = [
    2.98e-10, 2.91e-10, 2.62e-10, 1.53e-10, 1.48e-10, 1.15e-10, 8.41e-11,
];
const DIM050_DISCR_SOBLEV_SOBOL: [Real; 7] = [
    3.11e-10, 2.52e-10, 1.61e-10, 1.54e-10, 1.11e-10, 8.60e-11, 1.17e-10,
];
const DIM050_DISCR_SOBLEM_SOBOL: [Real; 7] = [
    4.57e-10, 6.84e-10, 3.68e-10, 2.20e-10, 1.81e-10, 1.14e-10, 8.31e-11,
];
const DIM050_DISCR_MT: [Real; 7] = [
    3.27e-10, 2.42e-10, 1.47e-10, 1.98e-10, 2.31e-10, 1.30e-10, 8.09e-11,
];
const DIM050_DISCR_PLAIN_HALTON: [Real; 7] = [
    4.04e-4, 2.02e-4, 1.01e-4, 5.05e-5, 2.52e-5, 1.26e-5, 6.31e-6,
];
const DIM050_DISCR_RSHIFT_HALTON: [Real; 2] = [1.14e-10, 1.25e-10];
const DIM050_DISCR_RSTRSH_HALTON: [Real; 2] = [2.92e-10, 5.02e-10];
const DIM050_DISCR_RSTART_HALTON: [Real; 2] = [1.93e-10, 6.82e-10];
const DIM050_DISCR_UNIT_SOBOL: [Real; 7] = [
    1.63e-5, 8.14e-6, 4.07e-6, 2.04e-6, 1.02e-6, 5.09e-7, 2.54e-7,
];

const DIM100_DISCR_JAECKEL_SOBOL: [Real; 7] = [
    1.26e-18, 1.55e-18, 8.46e-19, 4.43e-19, 4.04e-19, 2.44e-19, 4.86e-19,
];
const DIM100_DISCR_SOBLEV_SOBOL: [Real; 7] = [
    1.17e-18, 2.65e-18, 1.45e-18, 7.28e-19, 6.33e-19, 3.36e-19, 3.43e-19,
];
const DIM100_DISCR_SOBLEM_SOBOL: [Real; 7] = [
    8.79e-19, 4.60e-19, 6.69e-19, 7.17e-19, 5.81e-19, 2.97e-19, 2.64e-19,
];
const DIM100_DISCR_MT: [Real; 7] = [
    5.30e-19, 7.29e-19, 3.71e-19, 3.33e-19, 1.33e-17, 6.70e-18, 3.36e-18,
];
const DIM100_DISCR_PLAIN_HALTON: [Real; 7] = [
    3.63e-4, 1.81e-4, 9.07e-5, 4.53e-5, 2.27e-5, 1.13e-5, 5.66e-6,
];
const DIM100_DISCR_RSHIFT_HALTON: [Real; 2] = [3.36e-19, 2.19e-19];
const DIM100_DISCR_RSTRSH_HALTON: [Real; 2] = [4.44e-19, 2.24e-19];
const DIM100_DISCR_RSTART_HALTON: [Real; 2] = [9.85e-20, 8.34e-19];
const DIM100_DISCR_UNIT_SOBOL: [Real; 7] = [
    4.97e-6, 2.48e-6, 1.24e-6, 6.20e-7, 3.10e-7, 1.55e-7, 7.76e-8,
];

fn check_generator_discrepancy<G, F>(factory_name: &str, make_gen: F, discrepancy: [&[Real]; 8])
where
    G: SequenceGenerator,
    F: Fn(Size, BigNatural) -> G,
{
    let tolerance = 1.0e-2;
    let seed = 123_456;
    let sample_loops = 1usize;

    for (i, &dim) in DIMENSIONALITY.iter().enumerate() {
        let mut stat = DiscrepancyStatistics::new(dim).unwrap();
        let mut rsg = make_gen(dim, seed);

        let mut k = 0;
        let j_min = 10u32;
        stat.reset(0).unwrap();
        for j in j_min..(j_min + sample_loops as u32) {
            let points = (1usize << j) - 1;
            while k < points {
                stat.add(&rsg.next_sequence().value).unwrap();
                k += 1;
            }
            let discr = stat.discrepancy().unwrap();
            let expected = discrepancy[i][(j - j_min) as usize];
            assert!(
                (discr - expected).abs() <= tolerance * discr,
                "{factory_name} discrepancy dimension {dim} at {points} samples is {discr} instead of {expected}"
            );
        }
    }
}

#[test]
fn test_mersenne_twister_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_MT,
        &DIM003_DISCR_MT,
        &DIM005_DISCR_MT,
        &DIM010_DISCR_MT,
        &DIM015_DISCR_MT,
        &DIM030_DISCR_MT,
        &DIM050_DISCR_MT,
        &DIM100_DISCR_MT,
    ];
    check_generator_discrepancy(
        "Mersenne Twister",
        |dim, seed| {
            RandomSequenceGenerator::<MersenneTwisterUniformRng>::from_seed(dim, seed).unwrap()
        },
        discrepancy,
    );
}

#[test]
fn test_plain_halton_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_PLAIN_HALTON,
        &DIM003_DISCR_PLAIN_HALTON,
        &DIM005_DISCR_PLAIN_HALTON,
        &DIM010_DISCR_PLAIN_HALTON,
        &DIM015_DISCR_PLAIN_HALTON,
        &DIM030_DISCR_PLAIN_HALTON,
        &DIM050_DISCR_PLAIN_HALTON,
        &DIM100_DISCR_PLAIN_HALTON,
    ];
    check_generator_discrepancy(
        "Halton",
        |dim, seed| HaltonRsg::new(dim, seed, false, false).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_random_start_halton_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_RSTART_HALTON,
        &DIM003_DISCR_RSTART_HALTON,
        &DIM005_DISCR_RSTART_HALTON,
        &DIM010_DISCR_RSTART_HALTON,
        &DIM015_DISCR_RSTART_HALTON,
        &DIM030_DISCR_RSTART_HALTON,
        &DIM050_DISCR_RSTART_HALTON,
        &DIM100_DISCR_RSTART_HALTON,
    ];
    check_generator_discrepancy(
        "random-start Halton",
        |dim, seed| HaltonRsg::new(dim, seed, true, false).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_random_shift_halton_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_RSHIFT_HALTON,
        &DIM003_DISCR_RSHIFT_HALTON,
        &DIM005_DISCR_RSHIFT_HALTON,
        &DIM010_DISCR_RSHIFT_HALTON,
        &DIM015_DISCR_RSHIFT_HALTON,
        &DIM030_DISCR_RSHIFT_HALTON,
        &DIM050_DISCR_RSHIFT_HALTON,
        &DIM100_DISCR_RSHIFT_HALTON,
    ];
    check_generator_discrepancy(
        "random-shift Halton",
        |dim, seed| HaltonRsg::new(dim, seed, false, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_random_start_random_shift_halton_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_RSTRSH_HALTON,
        &DIM003_DISCR_RSTRSH_HALTON,
        &DIM005_DISCR_RSTRSH_HALTON,
        &DIM010_DISCR_RSTRSH_HALTON,
        &DIM015_DISCR_RSTRSH_HALTON,
        &DIM030_DISCR_RSTRSH_HALTON,
        &DIM050_DISCR_RSTRSH_HALTON,
        &DIM100_DISCR_RSTRSH_HALTON,
    ];
    check_generator_discrepancy(
        "random-start random-shift Halton",
        |dim, seed| HaltonRsg::new(dim, seed, true, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_jackel_sobol_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_SOBOL,
        &DIM003_DISCR_SOBOL,
        &DIM005_DISCR_SOBOL,
        &DIM010_DISCR_JAECKEL_SOBOL,
        &DIM015_DISCR_JAECKEL_SOBOL,
        &DIM030_DISCR_JAECKEL_SOBOL,
        &DIM050_DISCR_JAECKEL_SOBOL,
        &DIM100_DISCR_JAECKEL_SOBOL,
    ];
    check_generator_discrepancy(
        "Jaeckel-initialized Sobol sequences",
        |dim, seed| SobolRsg::new(dim, seed, DirectionIntegers::Jaeckel, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_sobol_levitan_sobol_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_SOBOL,
        &DIM003_DISCR_SOBOL,
        &DIM005_DISCR_SOBOL,
        &DIM010_DISCR_SOBLEV_SOBOL,
        &DIM015_DISCR_SOBLEV_SOBOL,
        &DIM030_DISCR_SOBLEV_SOBOL,
        &DIM050_DISCR_SOBLEV_SOBOL,
        &DIM100_DISCR_SOBLEV_SOBOL,
    ];
    check_generator_discrepancy(
        "SobolLevitan-initialized Sobol sequences",
        |dim, seed| SobolRsg::new(dim, seed, DirectionIntegers::SobolLevitan, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_sobol_levitan_lemieux_sobol_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_SOBOL,
        &DIM003_DISCR_SOBOL,
        &DIM005_DISCR_SOBOL,
        &DIM010_DISCR_SOBLEV_SOBOL,
        &DIM015_DISCR_SOBLEV_SOBOL,
        &DIM030_DISCR_SOBLEV_SOBOL,
        &DIM050_DISCR_SOBLEM_SOBOL,
        &DIM100_DISCR_SOBLEM_SOBOL,
    ];
    check_generator_discrepancy(
        "SobolLevitanLemieux-initialized Sobol sequences",
        |dim, seed| SobolRsg::new(dim, seed, DirectionIntegers::SobolLevitanLemieux, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_unit_sobol_discrepancy() {
    let discrepancy: [&[Real]; 8] = [
        &DIM002_DISCR_UNIT_SOBOL,
        &DIM003_DISCR_UNIT_SOBOL,
        &DIM005_DISCR_UNIT_SOBOL,
        &DIM010_DISCR_UNIT_SOBOL,
        &DIM015_DISCR_UNIT_SOBOL,
        &DIM030_DISCR_UNIT_SOBOL,
        &DIM050_DISCR_UNIT_SOBOL,
        &DIM100_DISCR_UNIT_SOBOL,
    ];
    check_generator_discrepancy(
        "unit-initialized Sobol sequences",
        |dim, seed| SobolRsg::new(dim, seed, DirectionIntegers::Unit, true).unwrap(),
        discrepancy,
    );
}

#[test]
fn test_sobol_skipping() {
    let seed = 42;
    let dimensionalities = [1, 10, 100, 1000];
    let skips = [0u32, 1, 42, 512, 100_000];
    let integers = [
        DirectionIntegers::Unit,
        DirectionIntegers::Jaeckel,
        DirectionIntegers::SobolLevitan,
        DirectionIntegers::SobolLevitanLemieux,
    ];

    for &integer in &integers {
        for &dim in &dimensionalities {
            for &k in &skips {
                let mut rsg1 = SobolRsg::new(dim, seed, integer, true).unwrap();
                for _ in 0..k {
                    rsg1.next_int32_sequence();
                }

                let mut rsg2 = SobolRsg::new(dim, seed, integer, true).unwrap();
                rsg2.skip_to(k);

                for _ in 0..100 {
                    let s1 = rsg1.next_int32_sequence().to_vec();
                    let s2 = rsg2.next_int32_sequence();
                    assert_eq!(
                        s1.as_slice(),
                        s2,
                        "Mismatch after skipping: dim={dim}, integers={integer:?}, skipped={k}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_sobol_burley_skipping() {
    let seed = 42;
    let scrambling_seed = 43;
    let dimensionalities = [1, 10, 100, 1000];
    let skips = [0u32, 1, 42, 512, 10_000];
    let integers = [
        DirectionIntegers::Jaeckel,
        DirectionIntegers::SobolLevitan,
        DirectionIntegers::SobolLevitanLemieux,
    ];

    for &integer in &integers {
        for &dim in &dimensionalities {
            for &k in &skips {
                let mut rsg1 =
                    Burley2020SobolRsg::new(dim, seed, integer, scrambling_seed).unwrap();
                for _ in 0..k {
                    rsg1.next_int32_sequence();
                }

                let mut rsg2 =
                    Burley2020SobolRsg::new(dim, seed, integer, scrambling_seed).unwrap();
                rsg2.skip_to(k);

                for _ in 0..100 {
                    let s1 = rsg1.next_int32_sequence().to_vec();
                    let s2 = rsg2.next_int32_sequence();
                    assert_eq!(
                        s1.as_slice(),
                        s2,
                        "Mismatch after skipping: dim={dim}, integers={integer:?}, skipped={k}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_high_dimensional_integrals() {
    let integrand = |c: &[Real], x: &[Real]| -> Real {
        let mut p = 1.0;
        for (&ci, &xi) in c.iter().zip(x.iter()) {
            p *= 1.0 + ci * (xi - 0.5);
        }
        p
    };

    let n = 30_031;
    let dimensions = [1000usize, 2000, 5000];
    let expected_order_of_error = [[-3.0, -3.0, -4.5], [-2.5, -2.5, -4.0], [-2.0, -2.0, -4.0]];

    for (d, &dim) in dimensions.iter().enumerate() {
        let c1 = vec![0.01; dim];

        let mut s1 = SobolRsg::new(dim, 42, DirectionIntegers::Kuo, true).unwrap();
        let mut s2 = SobolRsg::new(dim, 42, DirectionIntegers::Kuo, false).unwrap();
        let mut s3 = Burley2020SobolRsg::new(dim, 42, DirectionIntegers::Kuo, 43).unwrap();

        let (mut i1, mut i2, mut i3) = (0.0, 0.0, 0.0);
        let nf = Real::from(n);
        for _ in 0..n {
            i1 += integrand(&c1, &s1.next_sequence().value) / nf;
            i2 += integrand(&c1, &s2.next_sequence().value) / nf;
            i3 += integrand(&c1, &s3.next_sequence().value) / nf;
        }

        let err_order1 = (i1 - 1.0).abs().log10();
        let err_order2 = (i2 - 1.0).abs().log10();
        let err_order3 = (i3 - 1.0).abs().log10();

        assert!(
            err_order1 < expected_order_of_error[d][0],
            "order of error for dim {dim} (Gray) is {err_order1}, expected < {}",
            expected_order_of_error[d][0]
        );
        assert!(
            err_order2 < expected_order_of_error[d][1],
            "order of error for dim {dim} (non-Gray) is {err_order2}, expected < {}",
            expected_order_of_error[d][1]
        );
        assert!(
            err_order3 < expected_order_of_error[d][2],
            "order of error for dim {dim} (Burley2020) is {err_order3}, expected < {}",
            expected_order_of_error[d][2]
        );
    }
}

#[test]
fn test_burley2020_sobol_rsg_output_bounds() {
    let mut rsg = Burley2020SobolRsg::new(1551, 42, DirectionIntegers::JoeKuoD7, 43).unwrap();
    for i in 0..100_000 {
        let seq = rsg.next_sequence();
        for (j, &v) in seq.value.iter().enumerate() {
            assert!(v > 0.0 && v < 1.0, "output {v} at sample {i}, dim {j}");
        }
    }
}
