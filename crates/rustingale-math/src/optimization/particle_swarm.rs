//! Particle swarm optimizer matching `ql/experimental/math/particleswarmoptimization.{hpp,cpp}`.

use crate::array::Array;
use crate::distributions::LevyFlightDistribution;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::population::{Population, finite_bounds};
use crate::optimization::problem::Problem;
use crate::randomnumbers::{IsotropicRandomWalk, MersenneTwisterUniformRng, SobolRsg};
use rustingale_core::{BigNatural, Real, Result, Size, ql_require};

/// Chooses whose best position each particle is drawn to, besides its own
/// (`QuantLib::ParticleSwarmOptimization::Topology`).
pub trait SwarmTopology: Send + Sync {
    /// Prepares for a new optimization with this number of particles.
    ///
    /// # Errors
    /// Returns an error if the topology needs more particles.
    fn start(&mut self, particles: Size) -> Result<()>;

    /// Returns, for each particle, the index of the one it follows, given the best (lowest)
    /// value that each has found.
    fn leaders(&mut self, best_values: &[Real]) -> Vec<Size>;
}

/// What an optimization tells its [`SwarmInertia`] at the start.
#[derive(Debug, Clone, Copy)]
pub struct SwarmStart<'a> {
    /// Value of each particle at its first position.
    pub best_values: &'a [Real],
    /// Inertia chosen for the optimizer.
    pub inertia: Real,
    /// Lower bounds of the parameters.
    pub lower: &'a Array,
    /// Upper bounds of the parameters.
    pub upper: &'a Array,
    /// Iterations after which the optimization stops.
    pub max_iterations: Size,
}

/// Changes the velocities of the particles before each iteration
/// (`QuantLib::ParticleSwarmOptimization::Inertia`).
pub trait SwarmInertia: Send + Sync {
    /// Prepares for a new optimization.
    ///
    /// # Errors
    /// Returns an error if the inertia can't be used for this problem.
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()>;

    /// Changes the velocities, given the best value that each particle has found.
    fn apply(&mut self, velocities: &mut [Array], best_values: &[Real]);
}

/// Particle swarm optimizer (`QuantLib::ParticleSwarmOptimization`), after Clerc and Kennedy,
/// *The particle swarm: explosion, stability and convergence in a multidimensional complex
/// space* (2002).
///
/// Particles move through the box given by the bounds of the constraint. At each iteration the
/// velocity of a particle becomes
///
/// $$ v \leftarrow \omega v + c_1 r (p - x) + c_2 R (g - x) $$
///
/// where $p$ is the best position it has found, $g$ that of the particle it follows, and $r$
/// and $R$ are uniform random numbers for each component. The [`SwarmInertia`] can do other
/// things than multiply by $\omega$. It stops after the maximum number of iterations, or after
/// the maximum number of stationary ones without a new best value. The tolerances of
/// [`EndCriteria`] are not used.
pub struct ParticleSwarmOptimization {
    particles: Size,
    topology: Box<dyn SwarmTopology>,
    inertia: Box<dyn SwarmInertia>,
    omega: Real,
    c1: Real,
    c2: Real,
    rng: MersenneTwisterUniformRng,
    /// Also for the first positions, which depend on it beyond 32 dimensions.
    seed: BigNatural,
}

impl std::fmt::Debug for ParticleSwarmOptimization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParticleSwarmOptimization")
            .field("particles", &self.particles)
            .field("omega", &self.omega)
            .field("c1", &self.c1)
            .field("c2", &self.c2)
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

impl ParticleSwarmOptimization {
    /// Creates the version with a constriction factor
    /// $\chi = 2 / |2 - \phi - \sqrt{\phi^2 - 4\phi}|$, where $\phi = c_1 + c_2$, which
    /// multiplies the whole velocity. Clerc and Kennedy recommend 2.05 for both coefficients.
    ///
    /// # Errors
    /// Returns an error if there are no particles or if $\phi$ is less than 4.
    pub fn new(
        particles: Size,
        topology: Box<dyn SwarmTopology>,
        inertia: Box<dyn SwarmInertia>,
        c1: Real,
        c2: Real,
        seed: BigNatural,
    ) -> Result<Self> {
        let phi = c1 + c2;
        ql_require!(phi >= 4.0, "c1 + c2 ({phi}) must be at least 4");
        let chi = 2.0 / (2.0 - phi - (phi * phi - 4.0 * phi).sqrt()).abs();
        Self::with_inertia(particles, topology, inertia, chi, chi * c1, chi * c2, seed)
    }

    /// Creates the version with a given inertia `omega`.
    ///
    /// # Errors
    /// Returns an error if there are no particles.
    pub fn with_inertia(
        particles: Size,
        topology: Box<dyn SwarmTopology>,
        inertia: Box<dyn SwarmInertia>,
        omega: Real,
        c1: Real,
        c2: Real,
        seed: BigNatural,
    ) -> Result<Self> {
        ql_require!(particles > 0, "no particles given");
        Ok(Self {
            particles,
            topology,
            inertia,
            omega,
            c1,
            c2,
            rng: MersenneTwisterUniformRng::new(seed),
            seed,
        })
    }
}

impl OptimizationMethod for ParticleSwarmOptimization {
    /// # Errors
    /// Returns an error if the constraint gives no finite bounds, if the topology or the inertia
    /// don't suit the problem, or if the cost function fails.
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        problem.reset();
        let (lower, upper) = finite_bounds(problem)?;
        let n = lower.len();
        self.topology.start(self.particles)?;

        let mut sobol = SobolRsg::with_seed(2 * n, self.seed)?;
        let mut positions = Vec::with_capacity(self.particles);
        let mut velocities = Vec::with_capacity(self.particles);
        let mut best_values = Vec::with_capacity(self.particles);
        let mut population = Population::new(end_criteria);
        for _ in 0..self.particles {
            let sample = &sobol.next_sequence().value;
            let width = |j: Size| upper[j] - lower[j];
            let x = Array::from_fn(n, |j| lower[j] + width(j) * sample[2 * j]);
            velocities.push(Array::from_fn(n, |j| {
                width(j) * (2.0 * sample[2 * j + 1] - 1.0)
            }));
            best_values.push(population.evaluate(problem, &x)?);
            positions.push(x);
        }
        let mut best_positions = positions.clone();
        self.inertia.start(&SwarmStart {
            best_values: &best_values,
            inertia: self.omega,
            lower: &lower,
            upper: &upper,
            max_iterations: end_criteria.max_iterations(),
        })?;

        while population.next_iteration() {
            let leaders = self.topology.leaders(&best_values);
            // the best positions at the start of the iteration
            let followed: Vec<Array> = leaders.iter().map(|&l| best_positions[l].clone()).collect();
            self.inertia.apply(&mut velocities, &best_values);

            for (i, (x, v)) in positions.iter_mut().zip(&mut velocities).enumerate() {
                for j in 0..n {
                    let own = self.rng.next_real() * (best_positions[i][j] - x[j]);
                    let social = self.rng.next_real() * (followed[i][j] - x[j]);
                    v[j] += self.c1 * own + self.c2 * social;
                    let moved = x[j] + v[j];
                    x[j] = moved.clamp(lower[j], upper[j]);
                    if moved < lower[j] || moved > upper[j] {
                        v[j] = 0.0;
                    }
                }
                let value = population.evaluate(problem, x)?;
                if value < best_values[i] {
                    best_values[i] = value;
                    best_positions[i].clone_from(x);
                }
            }
        }
        Ok(population.finish(problem))
    }
}

/// Constant inertia (`QuantLib::TrivialInertia`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TrivialInertia {
    inertia: Real,
}

impl TrivialInertia {
    /// Creates the inertia. Its value is that of the optimizer.
    pub fn new() -> Self {
        Self::default()
    }
}

impl SwarmInertia for TrivialInertia {
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()> {
        self.inertia = swarm.inertia;
        Ok(())
    }

    fn apply(&mut self, velocities: &mut [Array], _best_values: &[Real]) {
        scale_all(velocities, self.inertia);
    }
}

/// Inertia multiplied by a uniform random number between a threshold and 1 for each particle
/// (`QuantLib::SimpleRandomInertia`).
#[derive(Debug, Clone)]
pub struct SimpleRandomInertia {
    threshold: Real,
    rng: MersenneTwisterUniformRng,
    inertia: Real,
}

impl SimpleRandomInertia {
    /// Creates the inertia. A common `threshold` is 0.5.
    ///
    /// # Errors
    /// Returns an error unless `threshold` is in `[0, 1)`.
    pub fn new(threshold: Real, seed: BigNatural) -> Result<Self> {
        check_threshold(threshold)?;
        Ok(Self {
            threshold,
            rng: MersenneTwisterUniformRng::new(seed),
            inertia: 0.0,
        })
    }
}

impl SwarmInertia for SimpleRandomInertia {
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()> {
        self.inertia = swarm.inertia;
        Ok(())
    }

    fn apply(&mut self, velocities: &mut [Array], _best_values: &[Real]) {
        for v in velocities {
            let factor = self.threshold + (1.0 - self.threshold) * self.rng.next_real();
            *v *= self.inertia * factor;
        }
    }
}

/// Inertia that decreases linearly with the iterations, until it is multiplied by a threshold at
/// the last one allowed (`QuantLib::DecreasingInertia`).
#[derive(Debug, Clone, Copy)]
pub struct DecreasingInertia {
    threshold: Real,
    inertia: Real,
    iteration: Size,
    max_iterations: Size,
}

impl DecreasingInertia {
    /// Creates the inertia. A common `threshold` is 0.5.
    ///
    /// # Errors
    /// Returns an error unless `threshold` is in `[0, 1)`.
    pub fn new(threshold: Real) -> Result<Self> {
        check_threshold(threshold)?;
        Ok(Self {
            threshold,
            inertia: 0.0,
            iteration: 0,
            max_iterations: 1,
        })
    }
}

impl SwarmInertia for DecreasingInertia {
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()> {
        self.inertia = swarm.inertia;
        self.iteration = 0;
        self.max_iterations = swarm.max_iterations;
        Ok(())
    }

    fn apply(&mut self, velocities: &mut [Array], _best_values: &[Real]) {
        let left = self.max_iterations.saturating_sub(self.iteration) as Real
            / self.max_iterations as Real;
        self.iteration += 1;
        scale_all(
            velocities,
            self.inertia * (self.threshold + (1.0 - self.threshold) * left),
        );
    }
}

/// Inertia that doubles while the swarm keeps improving and halves when it doesn't, after
/// A. Lukic, *Approximating Kinetic Parameters Using Particle Swarm Optimization*
/// (`QuantLib::AdaptiveInertia`).
///
/// A counter goes up at each iteration without a new best value and down at each one with it.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveInertia {
    min_inertia: Real,
    max_inertia: Real,
    halve_above: Size,
    double_below: Size,
    inertia: Real,
    counter: Size,
    best: Option<Real>,
}

impl AdaptiveInertia {
    /// Creates an inertia between `min_inertia` and `max_inertia`, which halves when the counter
    /// is above `halve_above` and doubles when it is below `double_below` (5 and 2 in C++).
    ///
    /// # Errors
    /// Returns an error if `min_inertia` is above `max_inertia`.
    pub fn new(
        min_inertia: Real,
        max_inertia: Real,
        halve_above: Size,
        double_below: Size,
    ) -> Result<Self> {
        ql_require!(
            min_inertia <= max_inertia,
            "the minimum inertia ({min_inertia}) must not be above the maximum ({max_inertia})"
        );
        Ok(Self {
            min_inertia,
            max_inertia,
            halve_above,
            double_below,
            inertia: 0.0,
            counter: 0,
            best: None,
        })
    }
}

impl SwarmInertia for AdaptiveInertia {
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()> {
        self.inertia = swarm.inertia;
        self.counter = 0;
        self.best = None;
        Ok(())
    }

    fn apply(&mut self, velocities: &mut [Array], best_values: &[Real]) {
        let current = best_values.iter().copied().fold(Real::INFINITY, Real::min);
        // the first iteration leaves the inertia unchanged
        if let Some(best) = self.best {
            if current < best {
                self.counter = self.counter.saturating_sub(1);
            } else {
                self.counter += 1;
            }
            let factor = if self.counter > self.halve_above {
                Some(0.5)
            } else if self.counter < self.double_below {
                Some(2.0)
            } else {
                None
            };
            if let Some(factor) = factor {
                self.inertia = (self.inertia * factor).clamp(self.min_inertia, self.max_inertia);
            }
        }
        self.best = Some(current);
        scale_all(velocities, self.inertia);
    }
}

/// Like [`SimpleRandomInertia`] with a threshold of 0.5, but a particle that hasn't improved for
/// some iterations gets the step of a Lévy flight as its velocity
/// (`QuantLib::LevyFlightInertia`).
#[derive(Debug, Clone)]
pub struct LevyFlightInertia {
    threshold: Size,
    rng: MersenneTwisterUniformRng,
    flight: IsotropicRandomWalk<LevyFlightDistribution>,
    inertia: Real,
    best_values: Vec<Real>,
    stationary: Vec<Size>,
}

impl LevyFlightInertia {
    /// Creates the inertia, with flights of exponent `alpha` after more than `threshold`
    /// iterations without improvement.
    ///
    /// # Errors
    /// Returns an error unless `alpha` is positive.
    pub fn new(alpha: Real, threshold: Size, seed: BigNatural) -> Result<Self> {
        Ok(Self {
            threshold,
            rng: MersenneTwisterUniformRng::new(seed),
            flight: IsotropicRandomWalk::new(
                LevyFlightDistribution::new(1.0, alpha)?,
                Array::default(),
                independent_rng(seed),
            ),
            inertia: 0.0,
            best_values: Vec::new(),
            stationary: Vec::new(),
        })
    }
}

/// A generator whose numbers differ from those of `MersenneTwisterUniformRng::new(seed)`.
fn independent_rng(seed: BigNatural) -> MersenneTwisterUniformRng {
    if seed == 0 {
        MersenneTwisterUniformRng::new(0)
    } else {
        MersenneTwisterUniformRng::from_seeds(&[seed])
    }
}

impl SwarmInertia for LevyFlightInertia {
    fn start(&mut self, swarm: &SwarmStart<'_>) -> Result<()> {
        self.inertia = swarm.inertia;
        self.best_values = swarm.best_values.to_vec();
        self.stationary = vec![0; swarm.best_values.len()];
        self.flight.set_bounds(swarm.lower, swarm.upper)
    }

    fn apply(&mut self, velocities: &mut [Array], best_values: &[Real]) {
        for (i, v) in velocities.iter_mut().enumerate() {
            if best_values[i] < self.best_values[i] {
                self.best_values[i] = best_values[i];
                self.stationary[i] = 0;
            } else {
                self.stationary[i] += 1;
            }
            if self.stationary[i] <= self.threshold {
                *v *= self.inertia * (0.5 + 0.5 * self.rng.next_real());
            } else {
                *v = self.flight.next_step();
            }
        }
    }
}

fn check_threshold(threshold: Real) -> Result<()> {
    ql_require!(
        (0.0..1.0).contains(&threshold),
        "the threshold ({threshold}) must be in [0, 1)"
    );
    Ok(())
}

fn scale_all(velocities: &mut [Array], factor: Real) {
    for v in velocities {
        *v *= factor;
    }
}

/// The index of the lowest value among `candidates`, the first of them if several have it.
fn lowest(values: &[Real], candidates: impl Iterator<Item = Size>) -> Option<Size> {
    candidates.min_by(|&a, &b| values[a].total_cmp(&values[b]))
}

/// Every particle follows the best of all (`QuantLib::GlobalTopology`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobalTopology;

impl SwarmTopology for GlobalTopology {
    fn start(&mut self, _particles: Size) -> Result<()> {
        Ok(())
    }

    fn leaders(&mut self, best_values: &[Real]) -> Vec<Size> {
        let best = lowest(best_values, 0..best_values.len()).unwrap_or(0);
        vec![best; best_values.len()]
    }
}

/// Every particle follows the best among itself, the `k` before it and the `k` after it, where
/// the first particle comes after the last (`QuantLib::KNeighbors`).
#[derive(Debug, Clone, Copy)]
pub struct KNeighbors {
    k: Size,
}

impl KNeighbors {
    /// Creates the topology with `k` neighbours on each side.
    ///
    /// # Errors
    /// Returns an error if `k` is 0.
    pub fn new(k: Size) -> Result<Self> {
        ql_require!(k > 0, "the number of neighbors must be larger than 0");
        Ok(Self { k })
    }
}

impl SwarmTopology for KNeighbors {
    fn start(&mut self, particles: Size) -> Result<()> {
        ql_require!(
            self.k < particles,
            "the number of neighbors ({}) must be smaller than that of particles ({particles})",
            self.k
        );
        Ok(())
    }

    fn leaders(&mut self, best_values: &[Real]) -> Vec<Size> {
        let m = best_values.len();
        (0..m)
            .map(|i| {
                let neighbors = (1..=self.k).flat_map(|d| [(i + m - d) % m, (i + d) % m]);
                lowest(best_values, std::iter::once(i).chain(neighbors)).unwrap_or(i)
            })
            .collect()
    }
}

/// Every particle belongs to some clubs and follows the best member of any of them, after
/// H. M. Emara, *Adaptive Clubs-based Particle Swarm Optimization* (`QuantLib::ClubsTopology`).
///
/// At each iteration, a particle that is the best in all its clubs leaves one, so as to influence
/// fewer others, and one that is the worst in all of them joins another. Every
/// `reset_iteration` iterations, the others go one club back towards the default number.
#[derive(Debug, Clone)]
pub struct ClubsTopology {
    default_clubs: Size,
    total_clubs: Size,
    max_clubs: Size,
    min_clubs: Size,
    reset_iteration: Size,
    iteration: Size,
    /// For each particle, whether it belongs to each club.
    memberships: Vec<Vec<bool>>,
    rng: MersenneTwisterUniformRng,
}

impl ClubsTopology {
    /// Creates the topology: particles start in `default_clubs` of the `total_clubs`, and then
    /// belong to at least `min_clubs` and at most `max_clubs`.
    ///
    /// # Errors
    /// Returns an error unless `1 <= min_clubs <= default_clubs <= max_clubs <= total_clubs`.
    pub fn new(
        default_clubs: Size,
        total_clubs: Size,
        max_clubs: Size,
        min_clubs: Size,
        reset_iteration: Size,
        seed: BigNatural,
    ) -> Result<Self> {
        ql_require!(
            min_clubs > 0,
            "the minimum number of clubs must be positive"
        );
        ql_require!(
            default_clubs >= min_clubs,
            "the default number of clubs must not be less than the minimum"
        );
        ql_require!(
            max_clubs >= default_clubs,
            "the maximum number of clubs must not be less than the default"
        );
        ql_require!(
            total_clubs >= max_clubs,
            "the total number of clubs must not be less than the maximum"
        );
        Ok(Self {
            default_clubs,
            total_clubs,
            max_clubs,
            min_clubs,
            reset_iteration,
            iteration: 0,
            memberships: Vec::new(),
            rng: MersenneTwisterUniformRng::new(seed),
        })
    }

    /// Makes `particle` leave one of its clubs or join another, at random.
    fn toggle_club(&mut self, particle: Size, member: bool) {
        let clubs = &mut self.memberships[particle];
        let candidates: Vec<Size> = (0..clubs.len()).filter(|&c| clubs[c] == member).collect();
        if !candidates.is_empty() {
            let chosen = candidates[self.rng.next_int32() as Size % candidates.len()];
            clubs[chosen] = !member;
        }
    }
}

impl SwarmTopology for ClubsTopology {
    fn start(&mut self, particles: Size) -> Result<()> {
        self.iteration = 0;
        self.memberships = vec![vec![false; self.total_clubs]; particles];
        for particle in 0..particles {
            for _ in 0..self.default_clubs {
                self.toggle_club(particle, false);
            }
        }
        Ok(())
    }

    fn leaders(&mut self, best_values: &[Real]) -> Vec<Size> {
        self.iteration += 1;
        let reset = self.iteration == self.reset_iteration;
        if reset {
            self.iteration = 0;
        }
        let particles = best_values.len();
        let (best, worst): (Vec<_>, Vec<_>) = (0..self.total_clubs)
            .map(|club| {
                let members = || (0..particles).filter(|&i| self.memberships[i][club]);
                let worst = members().max_by(|&a, &b| best_values[a].total_cmp(&best_values[b]));
                (lowest(best_values, members()), worst)
            })
            .unzip();

        (0..particles)
            .map(|i| {
                let clubs: Vec<Size> = (0..self.total_clubs)
                    .filter(|&c| self.memberships[i][c])
                    .collect();
                let is_best = clubs.iter().all(|&c| best[c] == Some(i));
                let is_worst = clubs.iter().all(|&c| worst[c] == Some(i));
                if is_best {
                    if clubs.len() > self.min_clubs {
                        self.toggle_club(i, true);
                    }
                } else if is_worst {
                    if clubs.len() < self.max_clubs {
                        self.toggle_club(i, false);
                    }
                } else if reset && clubs.len() != self.default_clubs {
                    self.toggle_club(i, clubs.len() > self.default_clubs);
                }
                let followed = (0..self.total_clubs)
                    .filter(|&c| self.memberships[i][c])
                    .filter_map(|c| best[c]);
                lowest(best_values, followed).unwrap_or(i)
            })
            .collect()
    }
}
