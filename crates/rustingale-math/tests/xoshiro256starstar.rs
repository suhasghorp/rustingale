//! Port of `test-suite/xoshiro256starstar.cpp` (QuantLib v1.44).

use rustingale_core::Real;
use rustingale_math::randomnumbers::Xoshiro256StarStarUniformRng;

fn ref_next(s: &mut [u64; 4]) -> u64 {
    let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
    let t = s[1] << 17;

    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];

    s[2] ^= t;
    s[3] = s[3].rotate_left(45);

    result
}

#[test]
fn test_mean_and_std_dev_of_next_real() {
    let mut random = Xoshiro256StarStarUniformRng::new(1);
    let iterations = 10_000_000;
    let mut randoms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let next = random.next_real();
        assert!(next > 0.0 && next < 1.0, "next {next} not in range");
        randoms.push(next);
    }

    let sum: Real = randoms.iter().sum();
    let mean = sum / (randoms.len() as Real);
    let mean_error = (0.5 - mean).abs();
    assert!(
        mean_error <= 0.005,
        "Mean {mean} for seed 1 is not close to 0.5."
    );

    let variance: Real = randoms
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<Real>()
        / (randoms.len() as Real);
    let std_dev_error = (1.0 / 12.0 - variance).abs();
    assert!(
        std_dev_error <= 0.00005,
        "Standard deviation {variance} for seed 1 is not close to 1/12."
    );
}

#[test]
fn test_against_reference_implementation_in_c() {
    let seed = 10_108_360_646_465_513_120_u64;

    let s0 = 18_274_946_675_476_036_270_u64;
    let s1 = 6_043_068_446_171_522_962_u64;
    let s2 = 96_311_065_249_897_859_u64;
    let s3 = 16_504_445_955_133_574_805_u64;

    let mut s = [s0, s1, s2, s3];

    let mut rng_from_seed = Xoshiro256StarStarUniformRng::new(seed);
    let mut rng_from_state = Xoshiro256StarStarUniformRng::from_state(s0, s1, s2, s3);
    for i in 0..1_000 {
        let next_ref = ref_next(&mut s);
        let next_from_seed = rng_from_seed.next_int64();
        let next_from_state = rng_from_state.next_int64();
        assert_eq!(
            next_ref, next_from_seed,
            "Test failed at index {i} (expected {next_ref}, from seed({seed}): {next_from_seed})"
        );
        assert_eq!(
            next_from_state, next_from_seed,
            "Test failed at index {i} (from state: {next_from_state}, from seed({seed}): {next_from_seed})"
        );
    }
}

#[test]
fn test_absence_of_interaction_between_instances() {
    let seed = 16_880_566_536_755_896_171_u64;
    let mut rng = Xoshiro256StarStarUniformRng::new(seed);
    for _ in 0..999 {
        rng.next_int64();
    }
    let reference_value = rng.next_int64();

    // sequential use
    let mut rng1 = Xoshiro256StarStarUniformRng::new(seed);
    let mut rng2 = Xoshiro256StarStarUniformRng::new(seed);
    for _ in 0..1_000 {
        rng1.next_int64();
    }
    for _ in 0..999 {
        rng2.next_int64();
    }
    assert_eq!(
        reference_value,
        rng2.next_int64(),
        "Detected interaction between Xoshiro256StarStarUniformRng instances during sequential computation"
    );

    // parallel use
    let mut rng3 = Xoshiro256StarStarUniformRng::new(seed);
    let mut rng4 = Xoshiro256StarStarUniformRng::new(seed);
    for _ in 0..999 {
        rng3.next_int64();
        rng4.next_int64();
    }
    assert!(
        reference_value == rng3.next_int64() && reference_value == rng4.next_int64(),
        "Detected interaction between Xoshiro256StarStarUniformRng instances during parallel computation"
    );
}
