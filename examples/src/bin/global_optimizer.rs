//! Looks for the lowest value of some difficult functions with the global optimizers
//! (QuantLib's `GlobalOptimizer` example).
//!
//! The functions are from <https://en.wikipedia.org/wiki/Test_functions_for_optimization>.
//! These optimizers have many parameters, which usually have to be tuned to each problem.

use std::f64::consts::{E, TAU};

use rustingale::math::Array;
use rustingale::math::optimization::{Constraint, EndCriteria};
use rustingale::math::optimization::{
    CostFunction, DifferentialEvolution, DifferentialEvolutionConfiguration, ExponentialIntensity,
    FireflyAlgorithm, GaussianSimulatedAnnealing, KNeighbors, LevenbergMarquardt,
    LevyFlightInertia, LevyFlightWalk, LocalOptimizeScheme, NonhomogeneousBoundaryConstraint,
    OptimizationMethod, ParticleSwarmOptimization, ProbabilityBoltzmannDownhill, Problem,
    ReannealingTrivial, ResetScheme, SamplerGaussian, SimulatedAnnealing, Strategy,
    TemperatureExponential,
};
use rustingale::math::randomnumbers::MersenneTwisterUniformRng;
use rustingale::{QlError, Result};

const SEED: u64 = 127;

/// Has many local minima, in a symmetric pattern. The global one is at 0.
fn ackley(x: &Array) -> f64 {
    let squares: f64 = x.iter().map(|x| x * x).sum();
    let cosines: f64 = x.iter().map(|x| (TAU * x).cos()).sum();
    E + 20.0 - 20.0 * (-0.2 * (0.5 * squares).sqrt()).exp() - (0.5 * cosines).exp()
}

fn ackley_values(x: &Array) -> Array {
    x.iter().map(|&x| ackley(&Array::from([x]))).collect()
}

/// Has its minimum at 1, at the end of a narrow curved valley, and a local one near -1.
fn rosenbrock(x: &Array) -> f64 {
    x.as_slice()
        .windows(2)
        .map(|w| {
            let distance = w[1] - w[0] * w[0];
            (w[0] - 1.0) * (w[0] - 1.0) + 100.0 * distance * distance
        })
        .sum()
}

/// Has many local minima, in no pattern. The global one is at (512, 404.2319).
fn eggholder(x: &Array) -> f64 {
    let p = x[1] + 47.0;
    -p * (0.5 * x[0] + p).abs().sqrt().sin() - x[0] * (x[0] - p).abs().sqrt().sin()
}

struct TestFunction {
    value: fn(&Array) -> f64,
    values: Option<fn(&Array) -> Array>,
}

impl CostFunction for TestFunction {
    fn value(&self, x: &Array) -> Result<f64> {
        Ok((self.value)(x))
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let values = self
            .values
            .ok_or_else(|| QlError::InvalidOperation("invalid function".to_owned()))?;
        Ok(values(x))
    }
}

/// `x` with six significant digits, as C++ prints it.
fn six_digits(x: f64) -> String {
    let scientific = format!("{x:.5e}");
    let exponent: i32 = scientific
        .split_once('e')
        .and_then(|(_, exponent)| exponent.parse().ok())
        .unwrap_or(0);
    let trim = |digits: &str| {
        digits
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    };
    if x == 0.0 {
        "0".to_owned()
    } else if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        let text = format!("{x:.decimals$}");
        if decimals == 0 { text } else { trim(&text) }
    } else {
        let mantissa = scientific.split('e').next().unwrap_or(&scientific);
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    }
}

fn print_point(name: &str, function: &TestFunction, x: &Array) {
    let coordinates: Vec<String> = x.iter().map(|&x| six_digits(x)).collect();
    let value = six_digits((function.value)(x));
    println!("{name}: f({}) = {value}", coordinates.join(", "));
}

fn test(
    method: &mut dyn OptimizationMethod,
    function: &TestFunction,
    end_criteria: &EndCriteria,
    start: &Array,
    constraint: &dyn Constraint,
    optimum: &Array,
) -> Result<()> {
    print_point("Starting point", function, start);
    let mut problem = Problem::new(function, constraint, start.clone());
    method.minimize(&mut problem, end_criteria)?;
    print_point("End point", function, problem.current_value());
    print_point("Global optimum", function, optimum);
    println!("{}", "=".repeat(64));
    Ok(())
}

fn print_title(title: &str) {
    println!("{}", "+".repeat(64));
    println!("{title}");
    println!("{}", "-".repeat(64));
}

fn box_constraint(n: usize, low: f64, high: f64) -> Result<NonhomogeneousBoundaryConstraint> {
    NonhomogeneousBoundaryConstraint::new(Array::from_elem(n, low), Array::from_elem(n, high))
}

fn end_criteria(iterations: usize, stationary: usize) -> Result<EndCriteria> {
    EndCriteria::with_all(iterations, stationary, 1e-8, 1e-8, 1e-8)
}

fn test_firefly() -> Result<()> {
    let agents = 150;
    let vola = 1.5;
    let intense = 1.0;
    println!("Function eggholder, Agents: {agents}, Vola: {vola}, Intensity: {intense}");
    let intensity = ExponentialIntensity {
        beta0: 10.0,
        beta_min: 1e-8,
        gamma: intense,
    };
    let walk = LevyFlightWalk::levy_flight(vola, 0.5, 1.0, SEED)?;
    let mut method = FireflyAlgorithm::new(agents, Box::new(intensity), Box::new(walk), SEED)?
        .with_differential_evolution(40, 1.0, 0.5)?;
    test(
        &mut method,
        &TestFunction {
            value: eggholder,
            values: None,
        },
        &end_criteria(5000, 1000)?,
        &Array::new(2),
        &box_constraint(2, -512.0, 512.0)?,
        &Array::from([512.0, 404.2319]),
    )
}

fn test_gaussian_annealing(n: usize, final_temperature: f64, reset_steps: usize) -> Result<()> {
    let initial = 1000.0;
    println!(
        "Function: ackley, Dimensions: {n}, Initial temp:{initial}, \
         Final temp:{final_temperature}, Reset scheme:1, Reset steps:{reset_steps}"
    );
    let mut method = GaussianSimulatedAnnealing::new(
        SamplerGaussian::new(SEED),
        ProbabilityBoltzmannDownhill::new(SEED),
        TemperatureExponential::new(initial, n, 0.95),
        ReannealingTrivial,
        initial,
        final_temperature,
        50,
        ResetScheme::ResetToBestPoint,
        reset_steps,
        Some(Box::new(LevenbergMarquardt::default())),
        LocalOptimizeScheme::EveryNewPoint,
    );
    test(
        &mut method,
        &TestFunction {
            value: ackley,
            values: Some(ackley_values),
        },
        &end_criteria(500, 200)?,
        &Array::from_elem(n, 1.5),
        &box_constraint(n, -5.0, 5.0)?,
        &Array::new(n),
    )
}

fn test_particle_swarm(n: usize) -> Result<()> {
    let agents = 100;
    let neighbors = 25;
    let threshold = 500;
    println!(
        "Function: rosenbrock, Dimensions: {n}, Agents: {agents}, \
         K-neighbors: {neighbors}, Threshold: {threshold}"
    );
    let mut method = ParticleSwarmOptimization::new(
        agents,
        Box::new(KNeighbors::new(neighbors)?),
        Box::new(LevyFlightInertia::new(1.5, threshold, SEED)?),
        2.05,
        2.05,
        SEED,
    )?;
    test(
        &mut method,
        &TestFunction {
            value: rosenbrock,
            values: None,
        },
        &end_criteria(10000, 1000)?,
        &Array::new(n),
        &box_constraint(n, -1.0, 4.0)?,
        &Array::from_elem(n, 1.0),
    )
}

/// The author of the original found no parameters with which this works.
fn test_simulated_annealing(n: usize) -> Result<()> {
    let lambda = 0.1;
    let temperature = 350.0;
    let epsilon = 0.99;
    let moves = 1000;
    println!(
        "Function ackley, Lambda: {lambda}, Temperature: {temperature}, \
         Epsilon: {epsilon}, Iterations: {moves}"
    );
    let rng = MersenneTwisterUniformRng::new(SEED);
    let mut method =
        SimulatedAnnealing::new_constant_factor(lambda, temperature, epsilon, moves, rng);
    test(
        &mut method,
        &TestFunction {
            value: ackley,
            values: Some(ackley_values),
        },
        &end_criteria(10000, 4000)?,
        &Array::from_elem(n, 1.5),
        &box_constraint(n, -5.0, 5.0)?,
        &Array::new(n),
    )
}

fn test_differential_evolution(n: usize, agents: usize) -> Result<()> {
    let probability = 0.3;
    let stepsize_weight = 0.6;
    println!(
        "Function: rosenbrock, Dimensions: {n}, Agents: {agents}, Probability: {probability}, \
         StepsizeWeight: {stepsize_weight}, Strategy: BestMemberWithJitter"
    );
    let configuration = DifferentialEvolutionConfiguration::new()
        .with_bounds(true)
        .with_crossover_probability(probability)?
        .with_population_members(agents)?
        .with_stepsize_weight(stepsize_weight)?
        .with_strategy(Strategy::BestMemberWithJitter)
        .with_seed(SEED);
    test(
        &mut DifferentialEvolution::new(configuration),
        &TestFunction {
            value: rosenbrock,
            values: None,
        },
        &end_criteria(5000, 1000)?,
        &Array::new(n),
        &box_constraint(n, -4.0, 4.0)?,
        &Array::from_elem(n, 1.0),
    )
}

fn main() -> Result<()> {
    print_title("Firefly Algorithm Test");
    test_firefly()?;

    print_title("Hybrid Simulated Annealing Test");
    test_gaussian_annealing(3, 0.1, 150)?;
    test_gaussian_annealing(10, 0.001, 1500)?;
    test_gaussian_annealing(30, 0.001, 1500)?;

    print_title("Particle Swarm Optimization Test");
    for n in [3, 10, 30] {
        test_particle_swarm(n)?;
    }

    print_title("Simulated Annealing Test");
    for n in [3, 10, 30] {
        test_simulated_annealing(n)?;
    }

    print_title("Differential Evolution Test");
    for (n, agents) in [(3, 50), (10, 150), (30, 450)] {
        test_differential_evolution(n, agents)?;
    }
    Ok(())
}
