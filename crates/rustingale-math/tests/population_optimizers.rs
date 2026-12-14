//! Particle swarm and firefly optimizers, the random numbers they use, and integrals over
//! several dimensions, none of which have a C++ test.
//!
//! Reference values come from QuantLib 1.44 (`tools/quantlib-defects/optimizers.cpp`). Where
//! QuantLib has a fault (103 to 119 in `QUANTLIB_DEFECTS.md`), the tests check the documented
//! behaviour instead.

use std::sync::{Arc, Mutex};

use rustingale_core::{Real, Result, Size};
use rustingale_math::Array;
use rustingale_math::distributions::{
    CumulativeStudentDistribution, LevyFlightDistribution, NormalDistribution,
};
use rustingale_math::integrals::{
    DefaultPolicy, GaussianQuadMultidimIntegrator, Integrator, MidPointPolicy, MultidimIntegral,
    SimpsonIntegral, TrapezoidIntegral,
};
use rustingale_math::optimization::{
    AdaptiveInertia, ClubsTopology, DecreasingGaussianWalk, DecreasingInertia, EndCriteria,
    EndCriteriaType, ExponentialIntensity, FireflyAlgorithm, FireflyIntensity, FireflyWalk,
    GaussianWalk, GlobalTopology, InverseLawSquareIntensity, KNeighbors, LevyFlightInertia,
    LevyFlightWalk, NoConstraint, NonhomogeneousBoundaryConstraint, OptimizationMethod,
    ParticleSwarmOptimization, Problem, SimpleCostFunction, SimpleRandomInertia, SwarmInertia,
    SwarmStart, SwarmTopology, TrivialInertia,
};
use rustingale_math::randomnumbers::{
    IsotropicRandomWalk, MersenneTwisterUniformRng, PolarStudentTRng, StepLength, ZigguratRng,
};

fn assert_all_close(actual: &[Real], expected: &[Real], tolerance: Real) {
    assert!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, e)| (a - e).abs() <= tolerance),
        "{actual:?}, expected {expected:?}"
    );
}

fn rosenbrock(x: &Array) -> Array {
    let value = x
        .as_slice()
        .windows(2)
        .map(|w| (w[0] - 1.0).powi(2) + 100.0 * (w[1] - w[0] * w[0]).powi(2))
        .sum();
    Array::from_elem(1, value)
}

fn bounds(n: Size, low: Real, high: Real) -> NonhomogeneousBoundaryConstraint {
    NonhomogeneousBoundaryConstraint::new(Array::from_elem(n, low), Array::from_elem(n, high))
        .unwrap()
}

fn iterations(max: Size, stationary: Size) -> EndCriteria {
    EndCriteria::with_all(max, stationary, 1e-8, 1e-8, 1e-8).unwrap()
}

// ---- integrals ----

fn damped_cosines(x: &[Real]) -> Real {
    x.iter().map(|x| (-x * x).exp() * x.cos()).product()
}

#[test]
fn test_gaussian_quadrature_in_several_dimensions() {
    let expected = [
        1.380_388_447_043_38,
        1.905_472_264_730_82,
        2.630_291_900_396,
        3.630_824_551_658_41,
    ];
    for (dimension, expected) in (1..).zip(expected) {
        let quadrature = GaussianQuadMultidimIntegrator::new(dimension, 9, 0.0).unwrap();
        assert_eq!(quadrature.order(), 9);
        let value = quadrature.integrate(damped_cosines);
        assert!((value - expected).abs() < 1e-12, "{value}, not {expected}");

        // each component is integrated as it would be alone
        let values = quadrature.integrate_vector(|x| {
            let y = damped_cosines(x);
            vec![y, 2.0 * y]
        });
        assert_all_close(&values, &[value, 2.0 * value], 1e-12);
    }
    let quadrature = GaussianQuadMultidimIntegrator::new(2, 8, 0.3).unwrap();
    let value = quadrature.integrate(damped_cosines);
    assert!((value - 1.209_822_563_225_91).abs() < 1e-12, "{value}");

    assert!(GaussianQuadMultidimIntegrator::new(0, 8, 0.0).is_err());
    assert!(GaussianQuadMultidimIntegrator::new(2, 0, 0.0).is_err());
}

#[test]
fn test_integral_over_a_box() {
    let integrators: Vec<Box<dyn Integrator>> = vec![
        Box::new(TrapezoidIntegral::<DefaultPolicy>::new(1e-3, 20).unwrap()),
        Box::new(SimpsonIntegral::new(1e-5, 20).unwrap()),
        Box::new(TrapezoidIntegral::<MidPointPolicy>::new(1e-4, 20).unwrap()),
    ];
    let integral = MultidimIntegral::new(integrators).unwrap();
    let f = |x: &[Real]| x[0] * x[0] + x[1] * x[2].exp();
    let value = integral
        .integrate(&f, &[0.0, 1.0, -1.0], &[1.0, 3.0, 0.5])
        .unwrap();
    assert!((value - 6.123_512_707_862_57).abs() < 1e-11, "{value}");

    assert!(integral.integrate(&f, &[0.0], &[1.0]).is_err());
    assert!(MultidimIntegral::new(Vec::new()).is_err());
}

#[test]
fn test_error_in_an_inner_integral_is_reported() {
    // the inner integrator gives up at once; the outer one doesn't
    let integrators: Vec<Box<dyn Integrator>> = vec![
        Box::new(TrapezoidIntegral::<DefaultPolicy>::new(1e-12, 2).unwrap()),
        Box::new(TrapezoidIntegral::<DefaultPolicy>::new(1e-3, 20).unwrap()),
    ];
    let integral = MultidimIntegral::new(integrators).unwrap();
    let result = integral.integrate(&|x| x[0].exp() * x[1], &[0.0, 0.0], &[1.0, 1.0]);
    assert!(result.is_err(), "{result:?}");
}

// ---- random numbers ----

#[test]
fn test_polar_student_t() {
    let mut rng = PolarStudentTRng::new(4.0, MersenneTwisterUniformRng::new(42)).unwrap();
    let values: Vec<Real> = (0..6).map(|_| rng.next().value).collect();
    let expected = [
        1.369_539_109_326_79,
        0.943_863_346_509_541,
        2.266_362_868_567_77,
        -0.205_396_463_470_341,
        -0.065_358_620_186_637,
        -0.407_882_592_675_75,
    ];
    assert_all_close(&values, &expected, 1e-13);

    // the share of values below some quantiles
    let distribution = CumulativeStudentDistribution::new(4).unwrap();
    let n = 200_000;
    let sample: Vec<Real> = (0..n).map(|_| rng.next().value).collect();
    for x in [-3.0, -1.0, 0.0, 0.5, 2.0] {
        let p = distribution.value(x);
        let share = sample.iter().filter(|&&t| t < x).count() as Real / Real::from(n);
        let error = (p * (1.0 - p) / Real::from(n)).sqrt();
        assert!(
            (share - p).abs() < 4.0 * error,
            "{share} below {x}, not {p}"
        );
    }
    assert!(PolarStudentTRng::new(0.0, MersenneTwisterUniformRng::new(42)).is_err());
}

#[test]
fn test_ziggurat() {
    let mut rng = ZigguratRng::new(42);
    let values: Vec<Real> = (0..6).map(|_| rng.next_real()).collect();
    let expected = [
        -0.508_682_543_237_446,
        1.514_622_146_174_1,
        -1.226_943_939_173_32,
        -0.108_770_029_511_376,
        -1.013_824_041_917_07,
        0.886_110_887_503_963,
    ];
    assert_all_close(&values, &expected, 1e-13);

    // the same 4 million numbers as in C++, with every branch of the method
    let (mut m2, mut m4, mut tail) = (0.0, 0.0, 0);
    for _ in 0..4_000_000 {
        let x2 = rng.next_real().powi(2);
        m2 += x2;
        m4 += x2 * x2;
        tail += u32::from(x2.sqrt() > 3.442_619_855_899);
    }
    assert!((m2 / 4e6 - 0.999_226_701_370_801).abs() < 1e-9);
    assert!((m4 / 4e6 - 2.997_886_409_830_31).abs() < 1e-9);
    assert_eq!(tail, 2299);
}

#[test]
fn test_levy_flight_distribution() {
    let d = LevyFlightDistribution::new(0.5, 1.5).unwrap();
    assert!(d.value(0.499).abs() < Real::MIN_POSITIVE);
    assert!((d.value(0.5) - 3.0).abs() < 1e-14);
    let mut rng = MersenneTwisterUniformRng::new(42);
    let n = 100_000;
    let above = (0..n).filter(|_| d.sample(&mut rng) > 2.0).count() as Real / Real::from(n);
    // (0.5 / 2)^1.5
    assert!((above - 0.125).abs() < 4.0 * (0.125 * 0.875 / Real::from(n)).sqrt());
    assert!(LevyFlightDistribution::new(1.0, 0.0).is_err());
    assert!(LevyFlightDistribution::new(0.0, 1.0).is_err());
}

struct Unit;

impl StepLength for Unit {
    fn draw(&self, _rng: &mut MersenneTwisterUniformRng) -> Real {
        1.0
    }
}

#[test]
fn test_random_walk_goes_in_any_direction() {
    let n = 100_000;
    for dimension in [1, 2, 3, 5] {
        let weights = Array::from_elem(dimension, 1.0);
        let mut walk = IsotropicRandomWalk::new(Unit, weights, MersenneTwisterUniformRng::new(7));
        let mut mean = Array::new(dimension);
        let mut squares = Array::new(dimension);
        for _ in 0..n {
            let x = walk.next_step();
            assert!((x.norm2() - 1.0).abs() < 1e-14);
            mean += &x;
            squares += &(&x * &x);
        }
        let expected = 1.0 / dimension as Real;
        for i in 0..dimension {
            assert!((mean[i] / Real::from(n)).abs() < 4.0 / Real::from(n).sqrt());
            let square = squares[i] / Real::from(n);
            assert!(
                (square - expected).abs() < 5e-3,
                "dimension {dimension}, component {i}: {square}"
            );
        }
    }
}

#[test]
fn test_random_walk_direction_does_not_depend_on_length() {
    let mut walk = IsotropicRandomWalk::new(
        LevyFlightDistribution::new(1.0, 1.5).unwrap(),
        Array::from_elem(3, 1.0),
        MersenneTwisterUniformRng::new(7),
    );
    let long: Vec<Array> = (0..100_000)
        .map(|_| walk.next_step())
        .filter(|x| x.norm2() > 4.0)
        .collect();
    for i in 0..3 {
        let positive = long.iter().filter(|x| x[i] > 0.0).count() as Real / long.len() as Real;
        assert!((positive - 0.5).abs() < 0.02, "component {i}: {positive}");
    }
}

#[test]
fn test_random_walk_weights() {
    let normal = NormalDistribution::new(0.0, 1.0).unwrap();
    let rng = MersenneTwisterUniformRng::new(7);
    let mut walk = IsotropicRandomWalk::new(normal, Array::default(), rng);
    let (lower, upper) = (Array::from([0.0, 0.0]), Array::from([1.0, 4.0]));
    walk.set_bounds(&lower, &upper).unwrap();
    assert_eq!(walk.dimension(), 2);
    let mut squares = Array::new(2);
    for _ in 0..100_000 {
        let x = walk.next_step();
        squares += &(&x * &x);
    }
    assert!((squares[0] / squares[1] - 0.0625).abs() < 2e-3);

    assert!(walk.set_bounds(&lower, &lower).is_err());
    assert!(walk.set_bounds(&lower, &Array::from([1.0])).is_err());
}

// ---- particle swarm ----

/// Best values of eight particles, as in the C++ program.
const VALUES: [Real; 8] = [5.0, 3.0, 8.0, 1.0, 9.0, 7.0, 2.0, 6.0];

#[test]
fn test_global_topology() {
    assert_eq!(GlobalTopology.leaders(&VALUES), [3; 8]);
}

#[test]
fn test_neighbors_topology() {
    let leaders = |k| KNeighbors::new(k).unwrap().leaders(&VALUES);
    assert_eq!(leaders(1), [1, 1, 3, 3, 3, 6, 6, 6]);
    assert_eq!(leaders(2), [6, 3, 3, 3, 3, 3, 6, 6]);
    assert_eq!(leaders(7), [3; 8]);
    assert!(KNeighbors::new(0).is_err());
    assert!(KNeighbors::new(8).unwrap().start(8).is_err());
}

#[test]
fn test_clubs_topology() {
    // everybody in every club
    let mut clubs = ClubsTopology::new(3, 3, 3, 3, 100, 42).unwrap();
    clubs.start(8).unwrap();
    assert_eq!(clubs.leaders(&VALUES), [3; 8]);

    // with fewer clubs each, nobody follows a worse particle, and those that are first in all
    // their clubs lead themselves
    let mut clubs = ClubsTopology::new(2, 5, 4, 1, 3, 42).unwrap();
    clubs.start(8).unwrap();
    for _ in 0..200 {
        let leaders = clubs.leaders(&VALUES);
        assert!(
            (0..8).all(|i| VALUES[leaders[i]] <= VALUES[i]),
            "{leaders:?}"
        );
        assert_eq!(leaders[3], 3);
    }
    for (default, total, max, min) in [(1, 1, 1, 0), (1, 3, 3, 2), (3, 3, 2, 1), (1, 2, 3, 1)] {
        assert!(ClubsTopology::new(default, total, max, min, 5, 42).is_err());
    }
}

/// The factors by which the inertia multiplies the velocities, for the best value at each step.
fn factors(mut inertia: impl SwarmInertia, best: &[Real], max_iterations: Size) -> Vec<Real> {
    let (lower, upper) = (Array::from([0.0]), Array::from([1.0]));
    inertia
        .start(&SwarmStart {
            best_values: &[10.0, 10.0],
            inertia: 1.0,
            lower: &lower,
            upper: &upper,
            max_iterations,
        })
        .unwrap();
    best.iter()
        .map(|&b| {
            let mut velocities = vec![Array::from([1.0]); 2];
            inertia.apply(&mut velocities, &[b, b]);
            velocities[1][0]
        })
        .collect()
}

#[test]
fn test_inertias() {
    let adaptive = || AdaptiveInertia::new(0.1, 3.0, 5, 2).unwrap();
    let improving = factors(adaptive(), &[5.0, 4.0, 3.0, 2.0], 10);
    assert_all_close(&improving, &[1.0, 2.0, 3.0, 3.0], 0.0);
    // as in C++, but for the maximum
    let stuck = factors(adaptive(), &[5.0; 9], 10);
    let expected = [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.5, 0.25];
    assert_all_close(&stuck, &expected, 0.0);

    let decreasing = factors(DecreasingInertia::new(0.5).unwrap(), &[5.0; 4], 4);
    assert_all_close(&decreasing, &[1.0, 0.875, 0.75, 0.625], 1e-15);

    for threshold in [-0.1, 1.0] {
        assert!(DecreasingInertia::new(threshold).is_err());
        assert!(SimpleRandomInertia::new(threshold, 42).is_err());
    }
    assert!(AdaptiveInertia::new(2.0, 1.0, 5, 2).is_err());
}

#[test]
fn test_levy_flight_inertia_starts_flights_when_stuck() {
    let inertia = || LevyFlightInertia::new(1.5, 2, 42).unwrap();
    let stuck = factors(inertia(), &[10.0; 6], 10);
    assert!(
        stuck[..2].iter().all(|f| (0.5..1.0).contains(f)),
        "{stuck:?}"
    );
    // flights are at least 1 long
    assert!(stuck[2..].iter().all(|f| f.abs() >= 1.0), "{stuck:?}");
    let improving = factors(inertia(), &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0], 10);
    assert!(improving.iter().all(|f| (0.5..1.0).contains(f)));
}

/// The solution, its value, the reason to stop and the number of evaluations.
fn minimize(
    method: &mut dyn OptimizationMethod,
    n: Size,
    end_criteria: &EndCriteria,
) -> (Vec<Real>, Real, EndCriteriaType, Size) {
    let cost = SimpleCostFunction::new(|x: &Array| Ok(rosenbrock(x)));
    let constraint = bounds(n, -1.0, 4.0);
    let mut problem = Problem::new(&cost, &constraint, Array::new(n));
    let reason = method.minimize(&mut problem, end_criteria).unwrap();
    (
        problem.current_value().as_slice().to_vec(),
        problem.function_value(),
        reason,
        problem.function_evaluation(),
    )
}

#[test]
fn test_swarm_against_quantlib() {
    // the C++ program gives QuantLib's optimizer a topology without its faults
    let inertias: [(Box<dyn SwarmInertia>, [Real; 4]); 3] = [
        (
            Box::new(TrivialInertia::new()),
            [
                0.753_453_577_624_089,
                0.557_914_423_847_345,
                0.316_563_403_538_829,
                0.268_589_064_541_964,
            ],
        ),
        (
            Box::new(SimpleRandomInertia::new(0.4, 7).unwrap()),
            [
                0.591_290_004_219_643,
                0.343_206_873_327_012,
                0.115_772_111_689_38,
                0.602_946_429_359_734,
            ],
        ),
        (
            Box::new(LevyFlightInertia::new(1.5, 1000, 7).unwrap()),
            [
                0.795_393_177_805_033,
                0.634_285_549_075_195,
                0.400_890_608_710_043,
                0.176_082_202_501_293,
            ],
        ),
    ];
    for (inertia, expected) in inertias {
        let topology = Box::new(GlobalTopology);
        let mut pso =
            ParticleSwarmOptimization::new(15, topology, inertia, 2.05, 2.05, 42).unwrap();
        let (x, value, reason, evaluations) = minimize(&mut pso, 3, &iterations(40, 39));
        assert_all_close(&x, &expected[..3], 1e-11);
        assert!((value - expected[3]).abs() < 1e-11, "{value}");
        assert_eq!(reason, EndCriteriaType::MaxIterations);
        assert_eq!(evaluations, 15 * 41);
    }

    let mut pso = ParticleSwarmOptimization::with_inertia(
        15,
        Box::new(GlobalTopology),
        Box::new(TrivialInertia::new()),
        0.6,
        1.4,
        1.3,
        42,
    )
    .unwrap();
    let (x, value, reason, evaluations) = minimize(&mut pso, 3, &iterations(1000, 5));
    let expected = [
        0.899_968_413_915_978,
        0.810_141_771_620_629,
        0.656_329_647_432_517,
    ];
    assert_all_close(&x, &expected, 1e-11);
    assert!((value - 0.046_056_410_309_892_8).abs() < 1e-11, "{value}");
    assert_eq!(reason, EndCriteriaType::StationaryPoint);
    assert_eq!(evaluations, 7560);
}

#[test]
fn test_swarm_finds_minimum() {
    let topologies: [fn() -> Box<dyn SwarmTopology>; 3] = [
        || Box::new(GlobalTopology),
        || Box::new(KNeighbors::new(5).unwrap()),
        || Box::new(ClubsTopology::new(3, 10, 5, 1, 10, 7).unwrap()),
    ];
    let inertias: [fn() -> Box<dyn SwarmInertia>; 5] = [
        || Box::new(TrivialInertia::new()),
        || Box::new(SimpleRandomInertia::new(0.5, 7).unwrap()),
        || Box::new(DecreasingInertia::new(0.5).unwrap()),
        || Box::new(AdaptiveInertia::new(0.3, 0.8, 5, 2).unwrap()),
        || Box::new(LevyFlightInertia::new(1.5, 500, 7).unwrap()),
    ];
    for topology in topologies {
        for inertia in inertias {
            let mut pso =
                ParticleSwarmOptimization::new(50, topology(), inertia(), 2.05, 2.05, 42).unwrap();
            let (x, value, ..) = minimize(&mut pso, 3, &iterations(3000, 500));
            assert!(value < 1e-6, "{value} at {x:?}");
            // it can be used again
            let (x, value, ..) = minimize(&mut pso, 2, &iterations(3000, 500));
            assert!(value < 1e-6, "{value} at {x:?}");
        }
    }
}

#[test]
fn test_swarm_errors() {
    let swarm = |particles, c| {
        ParticleSwarmOptimization::new(
            particles,
            Box::new(KNeighbors::new(2).unwrap()),
            Box::new(TrivialInertia::new()),
            c,
            c,
            42,
        )
    };
    assert!(swarm(20, 1.5).is_err());
    assert!(swarm(0, 2.05).is_err());
    let cost = SimpleCostFunction::new(|x: &Array| Ok(rosenbrock(x)));
    let mut problem = Problem::new(&cost, &NoConstraint, Array::new(3));
    let end_criteria = iterations(10, 5);
    let mut minimize =
        |mut pso: ParticleSwarmOptimization| pso.minimize(&mut problem, &end_criteria);
    assert!(minimize(swarm(20, 2.05).unwrap()).is_err(), "no bounds");
    assert!(swarm(20, 2.0).is_ok(), "4 is the least sum");
}

// ---- fireflies ----

/// No random steps; counts the iterations.
struct Still(Arc<Mutex<Size>>);

impl FireflyWalk for Still {
    fn start(&mut self, _lower: &Array, _upper: &Array) -> Result<()> {
        Ok(())
    }

    fn steps(&mut self, fireflies: Size) -> Vec<Array> {
        *self.0.lock().unwrap() += 1;
        vec![Array::new(1); fireflies]
    }
}

/// Goes a tenth of the way.
struct Tenth;

impl FireflyIntensity for Tenth {
    fn intensity(&self, value: Real, brighter_value: Real, _squared_distance: Real) -> Real {
        assert!(brighter_value <= value);
        0.1
    }
}

#[test]
fn test_fireflies_move_towards_all_the_better_ones() {
    // Sobol' points 0.5, 0.75 and 0.25 of a function that increases
    let visited = Mutex::new(Vec::new());
    let cost = SimpleCostFunction::new(|x: &Array| {
        visited.lock().unwrap().push(x[0]);
        Ok(x.clone())
    });
    let constraint = bounds(1, 0.0, 1.0);
    let mut problem = Problem::new(&cost, &constraint, Array::new(1));
    let count = Arc::new(Mutex::new(0));
    let walk = Box::new(Still(Arc::clone(&count)));
    let mut method = FireflyAlgorithm::new(3, Box::new(Tenth), walk, 42).unwrap();
    let reason = method.minimize(&mut problem, &iterations(10, 2)).unwrap();

    assert_eq!(reason, EndCriteriaType::StationaryPoint);
    assert_eq!(*count.lock().unwrap(), 2);
    assert!((problem.current_value()[0] - 0.25).abs() < 1e-15);
    // from the best to the worst: 0.5 - 0.025, then 0.75 - 0.05 - 0.025
    let expected = [0.5, 0.75, 0.25, 0.25, 0.475, 0.675, 0.25, 0.4525, 0.6125];
    assert_all_close(&visited.lock().unwrap(), &expected, 1e-15);
}

#[test]
fn test_intensities() {
    let exponential = ExponentialIntensity {
        beta0: 2.0,
        beta_min: 0.5,
        gamma: 0.1,
    };
    let expected = 1.5 * (-0.4_f64).exp() + 0.5;
    assert!((exponential.intensity(2.0, 1.0, 4.0) - expected).abs() < 1e-15);
    let inverse = InverseLawSquareIntensity {
        beta0: 2.0,
        beta_min: 0.5,
    };
    assert!((inverse.intensity(2.0, 1.0, 4.0) - 0.875).abs() < 1e-14);
}

#[test]
fn test_decreasing_walk() {
    let (lower, upper) = (Array::from([0.0]), Array::from([1.0]));
    let mut constant = GaussianWalk::gaussian(0.3, 0.9, 42).unwrap();
    let mut decreasing = DecreasingGaussianWalk::new(0.3, 0.9, 42).unwrap();
    constant.start(&lower, &upper).unwrap();
    decreasing.start(&lower, &upper).unwrap();
    for factor in [1.0, 0.9, 0.9_f64.powi(3), 0.9_f64.powi(7)] {
        for (a, b) in constant.steps(4).iter().zip(decreasing.steps(4)) {
            assert!((a[0] * factor - b[0]).abs() < 1e-15);
        }
    }
    // and from the start again
    decreasing.start(&lower, &upper).unwrap();
    let (a, b) = (constant.steps(1), decreasing.steps(1));
    assert!((a[0][0] - b[0][0]).abs() < 1e-15);
}

#[test]
fn test_fireflies_find_minimum() {
    let intensity = || {
        Box::new(ExponentialIntensity {
            beta0: 1.0,
            beta_min: 0.1,
            gamma: 1.0,
        })
    };
    for (evolving, tolerance) in [(0, 0.05), (20, 0.05), (50, 1e-12)] {
        for seed in 1..=5 {
            let walk = Box::new(GaussianWalk::gaussian(0.1, 0.9, seed).unwrap());
            let mut method = FireflyAlgorithm::new(50, intensity(), walk, seed).unwrap();
            if evolving > 0 {
                method = method
                    .with_differential_evolution(evolving, 0.6, 0.5)
                    .unwrap();
            }
            let (x, value, ..) = minimize(&mut method, 3, &iterations(2000, 1999));
            assert!(value < tolerance, "{evolving} evolving: {value} at {x:?}");
        }
    }
}

#[test]
fn test_fireflies_avoid_points_without_value() {
    // not a number in half of the box
    let cost =
        SimpleCostFunction::new(|x: &Array| Ok(Array::from([(x[0] - 0.2).sqrt() + x[1] * x[1]])));
    let constraint = bounds(2, -1.0, 1.0);
    let mut problem = Problem::new(&cost, &constraint, Array::new(2));
    let walk = Box::new(LevyFlightWalk::levy_flight(1.5, 0.01, 1.0, 42).unwrap());
    let mut method = FireflyAlgorithm::new(20, Box::new(Tenth), walk, 42).unwrap();
    method
        .minimize(&mut problem, &iterations(500, 499))
        .unwrap();
    assert!(
        problem.function_value() < 0.1,
        "{}",
        problem.function_value()
    );
}

#[test]
fn test_firefly_errors() {
    let fireflies = |n| {
        let walk = Box::new(GaussianWalk::gaussian(0.1, 0.9, 42).unwrap());
        FireflyAlgorithm::new(n, Box::new(Tenth), walk, 42)
    };
    assert!(fireflies(0).is_err());
    for (total, evolving) in [(10, 11), (10, 1), (2, 2)] {
        let method = fireflies(total).unwrap();
        assert!(
            method
                .with_differential_evolution(evolving, 1.0, 0.5)
                .is_err()
        );
    }
    let cost = SimpleCostFunction::new(|x: &Array| Ok(rosenbrock(x)));
    let mut problem = Problem::new(&cost, &NoConstraint, Array::new(3));
    let result = fireflies(10)
        .unwrap()
        .minimize(&mut problem, &iterations(10, 5));
    assert!(result.is_err());
}

#[test]
fn test_same_seed_same_result_with_many_parameters() {
    // the Sobol' sequence of the first positions needs a seed beyond 32 dimensions
    let swarm = || {
        let inertia = Box::new(TrivialInertia::new());
        let topology = Box::new(GlobalTopology);
        let mut method =
            ParticleSwarmOptimization::new(10, topology, inertia, 2.05, 2.05, 42).unwrap();
        minimize(&mut method, 20, &iterations(5, 4)).0
    };
    assert_all_close(&swarm(), &swarm(), 0.0);
    let fireflies = || {
        let walk = Box::new(GaussianWalk::gaussian(0.1, 0.9, 42).unwrap());
        let mut method = FireflyAlgorithm::new(10, Box::new(Tenth), walk, 42).unwrap();
        minimize(&mut method, 40, &iterations(5, 4)).0
    };
    assert_all_close(&fireflies(), &fireflies(), 0.0);
}
