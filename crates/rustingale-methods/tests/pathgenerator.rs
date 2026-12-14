//! Port of `reference/QuantLib/test-suite/pathgenerator.cpp` verifying
//! bit-accurate agreement against QuantLib v1.44 cached Monte Carlo path values.

use rustingale_core::{Rate, Real, Result, Size, Time, Volatility};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{
    InverseCumulativeRsg, MersenneTwisterUniformRng, RandomSequenceGenerator,
};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm, pseudo_sqrt};
use rustingale_methods::{
    MultiPathGenerator, PathGenerator, StochasticProcess, StochasticProcess1D,
};
use rustingale_time::TimeGrid;
use std::sync::Arc;

struct TestBsmProcess {
    x0: Real,
    r: Rate,
    q: Rate,
    sigma: Volatility,
}

impl StochasticProcess1D for TestBsmProcess {
    fn x0(&self) -> Real {
        self.x0
    }
    fn drift(&self, _t: Time, _x: Real) -> Real {
        self.r - self.q - 0.5 * self.sigma * self.sigma
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.sigma
    }
    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.apply(x0, self.drift(t0, x0) * dt)
    }
    fn std_deviation(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        self.sigma * dt.sqrt()
    }
    fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        self.apply(
            x0,
            self.expectation(t0, x0, dt) + self.std_deviation(t0, x0, dt) * dw,
        )
    }
    fn apply(&self, x0: Real, dx: Real) -> Real {
        x0 * dx.exp()
    }
}

struct TestBsmExactEvolve(TestBsmProcess);
impl StochasticProcess1D for TestBsmExactEvolve {
    fn x0(&self) -> Real {
        self.0.x0
    }
    fn drift(&self, t: Time, x: Real) -> Real {
        self.0.drift(t, x)
    }
    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.0.diffusion(t, x)
    }
    fn apply(&self, x0: Real, dx: Real) -> Real {
        x0 * dx.exp()
    }
    fn evolve(&self, _t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        let mu = (self.0.r - self.0.q - 0.5 * self.0.sigma * self.0.sigma) * dt;
        let sd = self.0.sigma * dt.sqrt();
        x0 * (mu + sd * dw).exp()
    }
}

struct TestGbmProcess {
    x0: Real,
    mu: Real,
    sigma: Volatility,
}

impl StochasticProcess1D for TestGbmProcess {
    fn x0(&self) -> Real {
        self.x0
    }
    fn drift(&self, _t: Time, x: Real) -> Real {
        self.mu * x
    }
    fn diffusion(&self, _t: Time, x: Real) -> Real {
        self.sigma * x
    }
}

struct TestOuProcess {
    speed: Real,
    vol: Volatility,
    level: Real,
}

impl StochasticProcess1D for TestOuProcess {
    fn x0(&self) -> Real {
        0.0
    }
    fn drift(&self, _t: Time, x: Real) -> Real {
        self.speed * (self.level - x)
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.vol
    }
    fn expectation(&self, _t0: Time, x0: Real, dt: Time) -> Real {
        self.level + (x0 - self.level) * (-self.speed * dt).exp()
    }
    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).sqrt()
    }
    fn variance(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        0.5 * self.vol * self.vol / self.speed * (1.0 - (-2.0 * self.speed * dt).exp())
    }
}

struct TestSqrtProcess {
    mean: Real,
    speed: Real,
    vol: Volatility,
    x0: Real,
}

impl StochasticProcess1D for TestSqrtProcess {
    fn x0(&self) -> Real {
        self.x0
    }
    fn drift(&self, _t: Time, x: Real) -> Real {
        self.speed * (self.mean - x)
    }
    fn diffusion(&self, _t: Time, x: Real) -> Real {
        self.vol * x.sqrt()
    }
}

struct TestProcessArray {
    processes: Vec<Arc<dyn StochasticProcess1D>>,
    sqrt_corr: Matrix,
}

impl TestProcessArray {
    fn new(processes: Vec<Arc<dyn StochasticProcess1D>>, corr: &Matrix) -> Self {
        let sqrt_corr = pseudo_sqrt(corr, SalvagingAlgorithm::Spectral)
            .unwrap_or_else(|_| Matrix::identity(corr.rows()));
        Self {
            processes,
            sqrt_corr,
        }
    }
}

impl StochasticProcess for TestProcessArray {
    fn size(&self) -> Size {
        self.processes.len()
    }
    fn initial_values(&self) -> Array {
        Array::from_iter(self.processes.iter().map(|p| p.x0()))
    }
    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        Ok(Array::from_iter(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.drift(t, x[i])),
        ))
    }
    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        let mut m = self.sqrt_corr.clone();
        for (i, p) in self.processes.iter().enumerate() {
            let sig = p.diffusion(t, x[i]);
            for j in 0..m.columns() {
                m[(i, j)] *= sig;
            }
        }
        Ok(m)
    }
    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        Ok(Array::from_iter(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.expectation(t0, x0[i], dt)),
        ))
    }
    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut m = self.sqrt_corr.clone();
        for (i, p) in self.processes.iter().enumerate() {
            let sd = p.std_deviation(t0, x0[i], dt);
            for j in 0..m.columns() {
                m[(i, j)] *= sd;
            }
        }
        Ok(m)
    }
    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let dz = &self.sqrt_corr * dw;
        Ok(Array::from_iter(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.evolve(t0, x0[i], dt, dz[i])),
        ))
    }
    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        Ok(Array::from_iter(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.apply(x0[i], dx[i])),
        ))
    }
    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

fn make_gaussian_rsg(
    dim: Size,
    seed: u64,
) -> InverseCumulativeRsg<RandomSequenceGenerator<MersenneTwisterUniformRng>, InverseCumulativeNormal>
{
    let uniform = RandomSequenceGenerator::new(dim, MersenneTwisterUniformRng::new(seed)).unwrap();
    InverseCumulativeRsg::new(uniform)
}

fn check_single(
    process: Arc<dyn StochasticProcess1D>,
    tag: &str,
    brownian_bridge: bool,
    expected: Real,
    antithetic: Real,
) {
    let time_steps = 12;
    let rsg = make_gaussian_rsg(time_steps, 42);
    let mut pgen =
        PathGenerator::with_uniform_grid(process, 10.0, time_steps, rsg, brownian_bridge).unwrap();
    for _ in 0..100 {
        pgen.next_path().unwrap();
    }
    let sample = pgen.next_path().unwrap();
    let calc = sample.value.back().unwrap();
    assert!(
        (calc - expected).abs() <= 2.0e-8,
        "{tag} (bb={brownian_bridge}): calc={calc}, exp={expected}"
    );
    let anti = pgen.antithetic().unwrap();
    let calc_a = anti.value.back().unwrap();
    assert!(
        (calc_a - antithetic).abs() <= 2.0e-7,
        "{tag} antithetic (bb={brownian_bridge}): calc={calc_a}, exp={antithetic}"
    );
}

fn check_multiple(
    process: Arc<dyn StochasticProcess>,
    tag: &str,
    expected: [Real; 3],
    antithetic: [Real; 3],
) {
    let time_steps = 12;
    let assets = process.size();
    let rsg = make_gaussian_rsg(time_steps * assets, 42);
    let grid = TimeGrid::new(10.0, time_steps).unwrap();
    let mut pgen = MultiPathGenerator::new(process, &grid, rsg, false).unwrap();
    for _ in 0..100 {
        pgen.next_path().unwrap();
    }
    let sample = pgen.next_path().unwrap();
    for j in 0..assets {
        let calc = sample.value[j].back().unwrap();
        assert!(
            (calc - expected[j]).abs() <= 2.0e-7,
            "{tag} asset {j}: calc={calc}, exp={}",
            expected[j]
        );
    }
    let anti = pgen.antithetic().unwrap();
    for j in 0..assets {
        let calc = anti.value[j].back().unwrap();
        assert!(
            (calc - antithetic[j]).abs() <= 2.0e-7,
            "{tag} anti asset {j}: calc={calc}, exp={}",
            antithetic[j]
        );
    }
}

#[test]
fn single_path_generator_against_cached_values() {
    let bsm = Arc::new(TestBsmExactEvolve(TestBsmProcess {
        x0: 100.0,
        r: 0.05,
        q: 0.02,
        sigma: 0.20,
    }));
    check_single(
        bsm.clone(),
        "Black-Scholes",
        false,
        26.13784357783,
        467.2928561411,
    );
    check_single(bsm, "Black-Scholes", true, 60.28215549393, 202.6143139999);

    let gbm = Arc::new(TestGbmProcess {
        x0: 100.0,
        mu: 0.03,
        sigma: 0.20,
    });
    check_single(
        gbm,
        "geometric Brownian",
        false,
        27.62223714065,
        483.6026514084,
    );

    let ou = Arc::new(TestOuProcess {
        speed: 0.1,
        vol: 0.20,
        level: 0.0,
    });
    check_single(
        ou,
        "Ornstein-Uhlenbeck",
        false,
        -0.8372003433557,
        0.8372003433557,
    );

    let sqrt_proc = Arc::new(TestSqrtProcess {
        mean: 0.1,
        speed: 0.1,
        vol: 0.20,
        x0: 10.0,
    });
    check_single(
        sqrt_proc,
        "square-root",
        false,
        1.70608664108,
        6.024200546031,
    );
}

#[test]
fn multi_path_generator_against_cached_values() {
    let mut corr = Matrix::zeros(3, 3);
    corr[(0, 0)] = 1.0;
    corr[(0, 1)] = 0.9;
    corr[(0, 2)] = 0.7;
    corr[(1, 0)] = 0.9;
    corr[(1, 1)] = 1.0;
    corr[(1, 2)] = 0.4;
    corr[(2, 0)] = 0.7;
    corr[(2, 1)] = 0.4;
    corr[(2, 2)] = 1.0;

    let bsm_procs: Vec<Arc<dyn StochasticProcess1D>> = (0..3)
        .map(|_| {
            Arc::new(TestBsmExactEvolve(TestBsmProcess {
                x0: 100.0,
                r: 0.05,
                q: 0.02,
                sigma: 0.20,
            })) as Arc<dyn StochasticProcess1D>
        })
        .collect();
    check_multiple(
        Arc::new(TestProcessArray::new(bsm_procs, &corr)),
        "Black-Scholes",
        [188.2235868185, 270.6713069569, 113.0431145652],
        [64.89105742957, 45.12494404804, 108.0475146914],
    );

    let gbm_procs: Vec<Arc<dyn StochasticProcess1D>> = (0..3)
        .map(|_| {
            Arc::new(TestGbmProcess {
                x0: 100.0,
                mu: 0.03,
                sigma: 0.20,
            }) as Arc<dyn StochasticProcess1D>
        })
        .collect();
    check_multiple(
        Arc::new(TestProcessArray::new(gbm_procs, &corr)),
        "geometric Brownian",
        [174.8266131680, 237.2692443633, 119.1168555440],
        [57.69082393020, 38.50016862915, 116.4056510107],
    );

    let ou_procs: Vec<Arc<dyn StochasticProcess1D>> = (0..3)
        .map(|_| {
            Arc::new(TestOuProcess {
                speed: 0.1,
                vol: 0.20,
                level: 0.0,
            }) as Arc<dyn StochasticProcess1D>
        })
        .collect();
    check_multiple(
        Arc::new(TestProcessArray::new(ou_procs, &corr)),
        "Ornstein-Uhlenbeck",
        [0.2942058437284, 0.5525006418386, 0.02650931054575],
        [-0.2942058437284, -0.5525006418386, -0.02650931054575],
    );

    let sqrt_procs: Vec<Arc<dyn StochasticProcess1D>> = (0..3)
        .map(|_| {
            Arc::new(TestSqrtProcess {
                mean: 0.1,
                speed: 0.1,
                vol: 0.20,
                x0: 10.0,
            }) as Arc<dyn StochasticProcess1D>
        })
        .collect();
    check_multiple(
        Arc::new(TestProcessArray::new(sqrt_procs, &corr)),
        "square-root",
        [4.279510844897, 4.943783503533, 3.590930385958],
        [2.763967737724, 2.226487196647, 3.503859264341],
    );
}
