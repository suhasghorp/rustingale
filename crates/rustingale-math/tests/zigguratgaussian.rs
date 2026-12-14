//! Port of `test-suite/zigguratgaussian.cpp` (QuantLib v1.44).

use rustingale_core::Real;
use rustingale_math::randomnumbers::{
    UniformInt64Rng, UniformRng, Xoshiro256StarStarUniformRng, ZigguratGaussianRng,
};
use rustingale_math::statistics::{IncrementalStatistics, Sample};

struct ScriptedRng {
    ints: Vec<u64>,
    reals: Vec<Real>,
    int_pos: usize,
    real_pos: usize,
}

impl ScriptedRng {
    const fn new(ints: Vec<u64>, reals: Vec<Real>) -> Self {
        Self {
            ints,
            reals,
            int_pos: 0,
            real_pos: 0,
        }
    }
}

impl UniformRng for ScriptedRng {
    fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }

    fn next_real(&mut self) -> Real {
        assert!(
            self.real_pos < self.reals.len(),
            "scripted nextReal() exhausted"
        );
        let v = self.reals[self.real_pos];
        self.real_pos += 1;
        v
    }
}

impl UniformInt64Rng for ScriptedRng {
    fn next_int64(&mut self) -> u64 {
        assert!(
            self.int_pos < self.ints.len(),
            "scripted nextInt64() exhausted"
        );
        let v = self.ints[self.int_pos];
        self.int_pos += 1;
        v
    }
}

fn draw_for(layer: u8, u: Real) -> u64 {
    assert!((-1.0..1.0).contains(&u), "u {u} outside [-1, 1)");
    let two_pow_53 = f64::from(1u32) * ((1u64 << 53) as Real);
    let bucket = (f64::midpoint(u, 1.0) * two_pow_53 - 0.5).round() as u64;
    assert!(
        bucket < (1u64 << 53),
        "bucket {bucket} overflows for u = {u}"
    );
    (bucket << 11) | u64::from(layer)
}

#[test]
fn test_statistics_of_next_real() {
    let seed = 42;
    let uniform_random = Xoshiro256StarStarUniformRng::new(seed);
    let mut random = ZigguratGaussianRng::new(uniform_random);

    let mut randoms = IncrementalStatistics::new();
    let iterations = 10_000_000;
    for _ in 0..iterations {
        let next = random.next().value;
        randoms.add(next);
    }

    let mean = randoms.mean().unwrap();
    let variance = randoms.variance().unwrap();
    let skewness = randoms.skewness().unwrap();
    let kurtosis = randoms.kurtosis().unwrap();

    assert!(
        mean.abs() <= 0.001,
        "Mean {mean} for seed {seed} is not close to 0."
    );
    assert!(
        (1.0 - variance).abs() <= 0.005,
        "Variance {variance} for seed {seed} is not close to 1."
    );
    assert!(
        skewness.abs() <= 0.001,
        "Skewness {skewness} for seed {seed} is not close to 0."
    );
    assert!(
        kurtosis.abs() <= 0.03,
        "Kurtosis {kurtosis} for seed {seed} is not close to 0."
    );
}

#[test]
fn test_wedge_draw_is_accepted() {
    let wedge_layer = 1u8;
    let norm_x1 = 3.654_152_885_361_008_796;
    let wedge_x = 3.5;

    let fast_path_layer = 200u8;
    let fast_path_u = 0.1;

    let scripted = ScriptedRng::new(
        vec![
            draw_for(wedge_layer, wedge_x / norm_x1),
            draw_for(fast_path_layer, fast_path_u),
        ],
        vec![0.5],
    );
    let mut random = ZigguratGaussianRng::new(scripted);

    let sample = random.next().value;
    assert!(
        (sample - wedge_x).abs() <= 1.0e-12,
        "ZigguratGaussianRng rejected a wedge draw: expected {wedge_x}, returned {sample}"
    );
}
