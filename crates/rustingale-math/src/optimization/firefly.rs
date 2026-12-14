//! Firefly optimizer matching `ql/experimental/math/fireflyalgorithm.{hpp,cpp}`.

use crate::array::Array;
use crate::distributions::{LevyFlightDistribution, NormalDistribution};
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::population::{Population, finite_bounds};
use crate::optimization::problem::Problem;
use crate::randomnumbers::{IsotropicRandomWalk, MersenneTwisterUniformRng, SobolRsg, StepLength};
use rustingale_core::{BigNatural, QL_EPSILON, Real, Result, Size, ql_require};

/// How strongly a firefly is attracted to a brighter one
/// (`QuantLib::FireflyAlgorithm::Intensity`).
pub trait FireflyIntensity: Send + Sync {
    /// The share of the way to the other firefly to go, given the value of each and the square
    /// of the distance.
    fn intensity(&self, value: Real, brighter_value: Real, squared_distance: Real) -> Real;
}

/// Intensity that decreases exponentially with the squared distance $d$ (`QuantLib::ExponentialIntensity`):
/// $(\beta_0 - \beta_{min}) e^{-\gamma d} + \beta_{min}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialIntensity {
    /// Intensity at distance 0.
    pub beta0: Real,
    /// Intensity far away.
    pub beta_min: Real,
    /// Rate of decrease.
    pub gamma: Real,
}

impl FireflyIntensity for ExponentialIntensity {
    fn intensity(&self, _value: Real, _brighter_value: Real, d: Real) -> Real {
        (self.beta0 - self.beta_min) * (-self.gamma * d).exp() + self.beta_min
    }
}

/// Intensity that decreases with the squared distance $d$ (`QuantLib::InverseLawSquareIntensity`):
/// $(\beta_0 - \beta_{min}) / d + \beta_{min}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseLawSquareIntensity {
    /// Intensity at distance 1.
    pub beta0: Real,
    /// Intensity far away.
    pub beta_min: Real,
}

impl FireflyIntensity for InverseLawSquareIntensity {
    fn intensity(&self, _value: Real, _brighter_value: Real, d: Real) -> Real {
        (self.beta0 - self.beta_min) / (d + QL_EPSILON) + self.beta_min
    }
}

/// Random part of the fireflies' moves (`QuantLib::FireflyAlgorithm::RandomWalk`).
pub trait FireflyWalk: Send + Sync {
    /// Prepares for a new optimization in the box between these bounds.
    ///
    /// # Errors
    /// Returns an error if the walk can't be used in this box.
    fn start(&mut self, lower: &Array, upper: &Array) -> Result<()>;

    /// The steps of all the fireflies for one iteration.
    fn steps(&mut self, fireflies: Size) -> Vec<Array>;
}

/// Walk in any direction, with steps of random length (`QuantLib::DistributionRandomWalk`).
///
/// The steps are larger along the parameters with wider bounds.
#[derive(Debug, Clone)]
pub struct DistributionRandomWalk<D> {
    walk: IsotropicRandomWalk<D>,
    delta: Real,
}

impl<D: StepLength> DistributionRandomWalk<D> {
    /// Creates a walk whose steps have the given `length`, multiplied by `delta` (0.9 in C++).
    pub fn new(length: D, delta: Real, seed: BigNatural) -> Self {
        Self {
            walk: IsotropicRandomWalk::new(
                length,
                Array::default(),
                MersenneTwisterUniformRng::new(seed),
            ),
            delta,
        }
    }

    fn scaled_steps(&mut self, fireflies: Size, delta: Real) -> Vec<Array> {
        (0..fireflies)
            .map(|_| self.walk.next_step() * delta)
            .collect()
    }
}

impl<D: StepLength> FireflyWalk for DistributionRandomWalk<D> {
    fn start(&mut self, lower: &Array, upper: &Array) -> Result<()> {
        self.walk.set_bounds(lower, upper)
    }

    fn steps(&mut self, fireflies: Size) -> Vec<Array> {
        self.scaled_steps(fireflies, self.delta)
    }
}

/// Walk with normal steps (`QuantLib::GaussianWalk`).
pub type GaussianWalk = DistributionRandomWalk<NormalDistribution>;

impl GaussianWalk {
    /// Creates a walk with steps of standard deviation `sigma * delta`.
    ///
    /// # Errors
    /// Returns an error unless `sigma` is positive.
    pub fn gaussian(sigma: Real, delta: Real, seed: BigNatural) -> Result<Self> {
        Ok(Self::new(NormalDistribution::new(0.0, sigma)?, delta, seed))
    }
}

/// Lévy flight (`QuantLib::LevyFlightWalk`).
pub type LevyFlightWalk = DistributionRandomWalk<LevyFlightDistribution>;

impl LevyFlightWalk {
    /// Creates a flight with exponent `alpha` and a minimum step of `xm * delta` (`xm` is 0.5 in
    /// C++).
    ///
    /// # Errors
    /// Returns an error unless `alpha` and `xm` are positive.
    pub fn levy_flight(alpha: Real, xm: Real, delta: Real, seed: BigNatural) -> Result<Self> {
        Ok(Self::new(
            LevyFlightDistribution::new(xm, alpha)?,
            delta,
            seed,
        ))
    }
}

/// [`GaussianWalk`] whose `delta` is squared after each iteration
/// (`QuantLib::DecreasingGaussianWalk`).
#[derive(Debug, Clone)]
pub struct DecreasingGaussianWalk {
    walk: GaussianWalk,
    delta: Real,
}

impl DecreasingGaussianWalk {
    /// Creates a walk with steps of standard deviation `sigma * delta` at the first iteration.
    ///
    /// # Errors
    /// Returns an error unless `sigma` is positive.
    pub fn new(sigma: Real, delta: Real, seed: BigNatural) -> Result<Self> {
        Ok(Self {
            walk: GaussianWalk::gaussian(sigma, delta, seed)?,
            delta,
        })
    }
}

impl FireflyWalk for DecreasingGaussianWalk {
    fn start(&mut self, lower: &Array, upper: &Array) -> Result<()> {
        self.delta = self.walk.delta;
        self.walk.start(lower, upper)
    }

    fn steps(&mut self, fireflies: Size) -> Vec<Array> {
        let steps = self.walk.scaled_steps(fireflies, self.delta);
        self.delta *= self.delta;
        steps
    }
}

/// Part of the fireflies that move by differential evolution.
#[derive(Debug, Clone, Copy)]
struct Evolution {
    fireflies: Size,
    mutation: Real,
    crossover: Real,
}

/// Firefly optimizer (`QuantLib::FireflyAlgorithm`), after X.-S. Yang, *Firefly Algorithm, Lévy
/// Flights and Global Optimization* (2009).
///
/// Fireflies fly through the box given by the bounds of the constraint. At each iteration each
/// one moves towards all those with a lower value, and takes a random step.
///
/// The worst fireflies can move by differential evolution instead, after A. Abdullah et al.,
/// *A New Hybrid Firefly Algorithm for Complex and Nonlinear Problem* (2012); with all of them,
/// it is a plain differential evolution. Each mixes some of its parameters with those of
/// $b + F (x_1 - x_2)$, where $b$ is the best firefly, or a random one if all evolve, and $x_1$
/// and $x_2$ are random ones of this part. It stays there if it is better than before.
///
/// It stops after the maximum number of iterations, or after the maximum number of stationary
/// ones without a new best value. The tolerances of [`EndCriteria`] are not used.
pub struct FireflyAlgorithm {
    fireflies: Size,
    intensity: Box<dyn FireflyIntensity>,
    walk: Box<dyn FireflyWalk>,
    evolution: Option<Evolution>,
    rng: MersenneTwisterUniformRng,
    /// Also for the first positions, which depend on it beyond 32 dimensions.
    seed: BigNatural,
}

impl std::fmt::Debug for FireflyAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FireflyAlgorithm")
            .field("fireflies", &self.fireflies)
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

/// A position and its value.
struct Firefly {
    x: Array,
    value: Real,
}

impl FireflyAlgorithm {
    /// Creates an optimizer without differential evolution.
    ///
    /// # Errors
    /// Returns an error if there are no fireflies.
    pub fn new(
        fireflies: Size,
        intensity: Box<dyn FireflyIntensity>,
        walk: Box<dyn FireflyWalk>,
        seed: BigNatural,
    ) -> Result<Self> {
        ql_require!(fireflies > 0, "no fireflies given");
        Ok(Self {
            fireflies,
            intensity,
            walk,
            evolution: None,
            rng: MersenneTwisterUniformRng::new(seed),
            seed,
        })
    }

    /// Makes the worst `fireflies` move by differential evolution. The difference between two of
    /// them is multiplied by `mutation`, and each parameter changes with probability `crossover`
    /// (1 and 0.5 in C++).
    ///
    /// # Errors
    /// Returns an error if there are fewer fireflies than that, or too few to choose different
    /// ones: at least two must evolve, or three if all do.
    pub fn with_differential_evolution(
        mut self,
        fireflies: Size,
        mutation: Real,
        crossover: Real,
    ) -> Result<Self> {
        ql_require!(
            fireflies <= self.fireflies,
            "differential evolution subpopulation cannot be larger than total population"
        );
        let needed = if fireflies == self.fireflies { 3 } else { 2 };
        ql_require!(
            fireflies >= needed,
            "differential evolution needs at least {needed} fireflies, not {fireflies}"
        );
        self.evolution = Some(Evolution {
            fireflies,
            mutation,
            crossover,
        });
        Ok(self)
    }

    /// A random index in the range, different from `others`.
    fn pick(&mut self, range: std::ops::Range<Size>, others: &[Size]) -> Size {
        loop {
            let index = range.start + self.rng.next_int32() as Size % range.len();
            if !others.contains(&index) {
                return index;
            }
        }
    }

    /// The new position of firefly `i` by differential evolution among those from `first` on.
    fn evolve(
        &mut self,
        swarm: &[Firefly],
        i: Size,
        first: Size,
        evolution: Evolution,
        (lower, upper): (&Array, &Array),
    ) -> Array {
        let evolving = first..swarm.len();
        let base = if first == 0 {
            self.pick(evolving.clone(), &[])
        } else {
            0
        };
        let r1 = self.pick(evolving.clone(), &[base]);
        let r2 = self.pick(evolving, &[base, r1]);
        let n = lower.len();
        let always = self.pick(0..n, &[]);
        Array::from_fn(n, |j| {
            let z = if j == always || self.rng.next_real() <= evolution.crossover {
                swarm[base].x[j] + evolution.mutation * (swarm[r1].x[j] - swarm[r2].x[j])
            } else {
                swarm[i].x[j]
            };
            z.clamp(lower[j], upper[j])
        })
    }

    /// The moves of the `flying` first fireflies, which are sorted, towards the better ones.
    fn attractions(&self, swarm: &[Firefly], flying: Size) -> Vec<Array> {
        (0..flying)
            .map(|i| {
                let mut step = Array::new(swarm[i].x.len());
                for brighter in &swarm[..i] {
                    let way = &brighter.x - &swarm[i].x;
                    let intensity =
                        self.intensity
                            .intensity(swarm[i].value, brighter.value, way.dot(&way));
                    step += &(way * intensity);
                }
                step
            })
            .collect()
    }
}

impl OptimizationMethod for FireflyAlgorithm {
    /// # Errors
    /// Returns an error if the constraint gives no finite bounds, or if the cost function fails.
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        problem.reset();
        let (lower, upper) = finite_bounds(problem)?;
        let n = lower.len();
        self.walk.start(&lower, &upper)?;

        let mut sobol = SobolRsg::with_seed(n, self.seed)?;
        let mut population = Population::new(end_criteria);
        let mut swarm = Vec::with_capacity(self.fireflies);
        for _ in 0..self.fireflies {
            let sample = &sobol.next_sequence().value;
            let x = Array::from_fn(n, |j| lower[j] + (upper[j] - lower[j]) * sample[j]);
            let value = population.evaluate(problem, &x)?;
            swarm.push(Firefly { x, value });
        }
        let flying = self.fireflies - self.evolution.map_or(0, |e| e.fireflies);

        while population.next_iteration() {
            swarm.sort_by(|a, b| a.value.total_cmp(&b.value));

            if let Some(evolution) = self.evolution {
                for i in flying..swarm.len() {
                    let x = self.evolve(&swarm, i, flying, evolution, (&lower, &upper));
                    let value = population.evaluate(problem, &x)?;
                    if value < swarm[i].value {
                        swarm[i] = Firefly { x, value };
                    }
                }
            }

            let attractions = self.attractions(&swarm, flying);
            let steps = self.walk.steps(flying);
            for (firefly, (attraction, step)) in
                swarm.iter_mut().zip(attractions.iter().zip(&steps))
            {
                let moved = &(&firefly.x + attraction) + step;
                let x = Array::from_fn(n, |j| moved[j].clamp(lower[j], upper[j]));
                let value = population.evaluate(problem, &x)?;
                // where the function has no value, it stays where it was
                if value < Real::INFINITY {
                    *firefly = Firefly { x, value };
                }
            }
        }
        Ok(population.finish(problem))
    }
}
