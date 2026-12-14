//! Performance benchmarks for `rustingale-math` hot paths.
//!
//! Run with `cargo bench -p rustingale-math`. Every benchmark reports wall time and,
//! through divan's [`AllocProfiler`](divan::AllocProfiler), the number and size of heap
//! allocations per iteration.

#![allow(missing_docs, reason = "benchmark harness")]

use divan::{AllocProfiler, Bencher, black_box};
use rustingale_core::{Real, Result};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{SabrInterpolation, VolatilityType, sabr_volatility};
use rustingale_math::matrix::Matrix;
use rustingale_math::matrix_utilities::qr_decomposition;
use rustingale_math::optimization::{
    BoundaryConstraint, CostFunction, DifferentialEvolution, DifferentialEvolutionConfiguration,
    EndCriteria, LevenbergMarquardt, NoConstraint, OptimizationMethod, Problem, Strategy,
};
use rustingale_math::randomnumbers::{DirectionIntegers, SobolRsg};
use std::sync::{Arc, Mutex};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

// ---------------------------------------------------------------------------
// Levenberg-Marquardt
// ---------------------------------------------------------------------------

/// Least-squares fit of `y = a * exp(-b t) + c` to `m` points.
struct ExpDecayFit {
    t: Vec<Real>,
    y: Vec<Real>,
}

impl ExpDecayFit {
    fn new(m: usize) -> Self {
        let t: Vec<Real> = (0..m).map(|i| i as Real * 0.1).collect();
        let y = t
            .iter()
            .enumerate()
            .map(|(i, &ti)| 2.0 * (-1.3 * ti).exp() + 0.5 + 1e-3 * (i as Real).sin())
            .collect();
        Self { t, y }
    }
}

impl CostFunction for ExpDecayFit {
    fn value(&self, x: &Array) -> Result<Real> {
        Ok(self.values(x)?.iter().map(|r| r * r).sum())
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let mut r = Array::new(self.t.len());
        for (i, (&ti, &yi)) in self.t.iter().zip(&self.y).enumerate() {
            r[i] = x[0] * (-x[1] * ti).exp() + x[2] - yi;
        }
        Ok(r)
    }
}

#[divan::bench(args = [20, 200])]
fn lm_exp_decay_fit(bencher: Bencher, m: usize) {
    let cost = ExpDecayFit::new(m);
    let constraint = NoConstraint;
    let end_criteria = EndCriteria::with_all(1000, 100, 1e-12, 1e-12, 1e-12).unwrap();
    bencher.bench_local(|| {
        let mut problem = Problem::new(&cost, &constraint, Array::from_slice(&[1.0, 1.0, 0.0]));
        let mut lm = LevenbergMarquardt::default();
        lm.minimize(&mut problem, &end_criteria).unwrap();
        black_box(problem.function_value())
    });
}

// ---------------------------------------------------------------------------
// SABR calibration (LM inside XABR interpolation)
// ---------------------------------------------------------------------------

#[divan::bench]
fn sabr_calibration_lm(bencher: Bencher) {
    let (forward, expiry) = (0.039, 1.0);
    let strikes: Vec<Real> = (0..31).map(|i| 0.03 + 0.001 * Real::from(i)).collect();
    let vols: Vec<Real> = strikes
        .iter()
        .map(|&k| {
            sabr_volatility(
                k,
                forward,
                expiry,
                0.3,
                0.6,
                0.02,
                0.01,
                VolatilityType::ShiftedLognormal,
            )
            .unwrap()
        })
        .collect();
    let end_criteria = EndCriteria::with_all(100_000, 100, 1e-8, 1e-8, 1e-8).unwrap();

    bencher.bench_local(|| {
        let method: Arc<Mutex<dyn OptimizationMethod>> =
            Arc::new(Mutex::new(LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false)));
        let mut interp = SabrInterpolation::new(
            strikes.clone(),
            vols.clone(),
            expiry,
            forward,
            Some(0.2_f64.sqrt()),
            Some(0.5),
            Some(0.4_f64.sqrt()),
            Some(0.0),
            false,
            false,
            false,
            false,
            false,
            Some(end_criteria),
            Some(method),
            1e-10,
            false,
            50,
            0.0,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap();
        interp.update().unwrap();
        black_box(interp.alpha())
    });
}

// ---------------------------------------------------------------------------
// QR decomposition
// ---------------------------------------------------------------------------

#[divan::bench(args = [(13, 4), (50, 10), (200, 20)])]
fn qr_decomposition_pivoted(bencher: Bencher, (m, n): (usize, usize)) {
    let mut a = Matrix::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            a[(i, j)] = ((i * n + j) as Real * 0.37).sin() + if i == j { 2.0 } else { 0.0 };
        }
    }
    bencher.bench_local(|| black_box(qr_decomposition(black_box(&a), true)));
}

// ---------------------------------------------------------------------------
// Sobol low-discrepancy sequences
// ---------------------------------------------------------------------------

#[divan::bench(args = [10, 1000])]
fn sobol_1024_points(bencher: Bencher, dim: usize) {
    bencher
        .with_inputs(|| SobolRsg::new(dim, 42, DirectionIntegers::Kuo, true).unwrap())
        .bench_local_refs(|rsg| {
            let mut acc = 0.0;
            for _ in 0..1024 {
                acc += rsg.next_sequence().value[0];
            }
            black_box(acc)
        });
}

// ---------------------------------------------------------------------------
// Differential evolution
// ---------------------------------------------------------------------------

struct Griewangk;

impl CostFunction for Griewangk {
    fn value(&self, x: &Array) -> Result<Real> {
        let sum: Real = x.iter().map(|v| v * v / 4000.0).sum();
        let prod: Real = x
            .iter()
            .enumerate()
            .map(|(i, v)| (v / ((i + 1) as Real).sqrt()).cos())
            .product();
        Ok(sum - prod + 1.0)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }
}

/// Griewangk plus ~2000 extra `sin` evaluations, standing in for an expensive objective
/// (e.g. a pricing-based calibration error) at roughly 10-20 us per evaluation.
struct ExpensiveGriewangk;

impl CostFunction for ExpensiveGriewangk {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut extra = 0.0;
        for &v in x {
            for k in 0..200 {
                extra += (v * Real::from(k) * 1e-3).sin();
            }
        }
        Ok(Griewangk.value(x)? + 1e-12 * extra)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }
}

fn run_differential_evolution(bencher: Bencher, cost: &dyn CostFunction, parallel: bool) {
    let conf = DifferentialEvolutionConfiguration::new()
        .with_stepsize_weight(0.4)
        .unwrap()
        .with_bounds(true)
        .with_crossover_probability(0.35)
        .unwrap()
        .with_population_members(100)
        .unwrap()
        .with_strategy(Strategy::BestMemberWithJitter)
        .with_adaptive_crossover(true)
        .with_seed(3242)
        .with_parallel_evaluation(parallel);
    let constraint = BoundaryConstraint::new(-600.0, 600.0);
    let end_criteria = EndCriteria::new(200, Some(100), 1e-12, 1e-10, None).unwrap();
    bencher.bench_local(|| {
        let mut de = DifferentialEvolution::new(conf.clone());
        let mut problem = Problem::new(cost, &constraint, Array::from_elem(10, 100.0));
        de.minimize(&mut problem, &end_criteria).unwrap();
        black_box(problem.function_value())
    });
}

/// Cheap objective (~0.1 us): parallel scheduling overhead dominates.
#[divan::bench(args = [false, true])]
fn differential_evolution_griewangk_10d(bencher: Bencher, parallel: bool) {
    run_differential_evolution(bencher, &Griewangk, parallel);
}

/// Expensive objective: where parallel evaluation pays off. Thread count follows rayon's
/// default (all available CPUs); set `RAYON_NUM_THREADS` to measure scaling.
#[divan::bench(args = [false, true], sample_count = 10)]
fn differential_evolution_expensive_10d(bencher: Bencher, parallel: bool) {
    run_differential_evolution(bencher, &ExpensiveGriewangk, parallel);
}
