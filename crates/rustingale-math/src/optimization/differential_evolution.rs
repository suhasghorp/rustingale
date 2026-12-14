//! Differential Evolution optimizer matching `ql/math/optimization/differentialevolution.{hpp,cpp}`.

use crate::array::Array;
use crate::optimization::cost_function::CostFunction;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use crate::randomnumbers::MersenneTwisterUniformRng;
use rayon::prelude::*;
use rustingale_core::{BigNatural, QL_MAX_REAL, Real, Result, Size, ql_require};

/// Mutation strategy for [`DifferentialEvolution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Strategy {
    /// Classic `DE/rand/1`.
    Rand1Standard,
    /// Best member with random jitter.
    BestMemberWithJitter,
    /// `DE/current-to-best/2`.
    CurrentToBest2Diffs,
    /// `DE/rand/1` with per-vector dither.
    Rand1DiffWithPerVectorDither,
    /// `DE/rand/1` with scalar dither.
    Rand1DiffWithDither,
    /// Either-or with optimal recombination.
    EitherOrWithOptimalRecombination,
    /// Self-adaptive `DE/rand/1` with rotation.
    Rand1SelfadaptiveWithRotation,
}

/// Crossover mask type for [`DifferentialEvolution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CrossoverType {
    /// Standard uniform crossover.
    Normal,
    /// Binomial crossover.
    Binomial,
    /// Exponential crossover.
    Exponential,
}

/// Candidate solution vector and its evaluated cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Parameter values.
    pub values: Array,
    /// Objective value.
    pub cost: Real,
}

impl Candidate {
    /// Creates a zeroed candidate of dimension `size`.
    pub fn new(size: Size) -> Self {
        Self {
            values: Array::new(size),
            cost: 0.0,
        }
    }
}

/// Configuration for [`DifferentialEvolution`].
#[derive(Debug, Clone, PartialEq)]
pub struct Configuration {
    /// Mutation strategy (default [`Strategy::BestMemberWithJitter`]).
    pub strategy: Strategy,
    /// Crossover type (default [`CrossoverType::Normal`]).
    pub crossover_type: CrossoverType,
    /// Population size (default `100`).
    pub population_members: Size,
    /// Stepsize weight $F \in [0, 2]$ (default `0.2`).
    pub stepsize_weight: Real,
    /// Crossover probability $CR \in [0, 1]$ (default `0.9`).
    pub crossover_probability: Real,
    /// RNG seed (`0` draws from [`SeedGenerator`](crate::randomnumbers::SeedGenerator)).
    pub seed: BigNatural,
    /// Whether to bounce out-of-bounds mutants back inside bounds (default `true`).
    pub apply_bounds: bool,
    /// Whether crossover probability adapts across generations (default `false`).
    pub crossover_is_adaptive: bool,
    /// Optional explicit initial population.
    pub initial_population: Vec<Array>,
    /// Optional explicit upper bounds.
    pub upper_bound: Array,
    /// Optional explicit lower bounds.
    pub lower_bound: Array,
    /// Whether to evaluate the population's costs in parallel (default `false`).
    ///
    /// See [`with_parallel_evaluation`](Self::with_parallel_evaluation) for the
    /// requirements this places on the cost function.
    pub parallel_evaluation: bool,
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            strategy: Strategy::BestMemberWithJitter,
            crossover_type: CrossoverType::Normal,
            population_members: 100,
            stepsize_weight: 0.2,
            crossover_probability: 0.9,
            seed: 0,
            apply_bounds: true,
            crossover_is_adaptive: false,
            initial_population: Vec::new(),
            upper_bound: Array::default(),
            lower_bound: Array::default(),
            parallel_evaluation: false,
        }
    }
}

impl Configuration {
    /// Creates a default `Configuration`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `apply_bounds`.
    pub fn with_bounds(mut self, b: bool) -> Self {
        self.apply_bounds = b;
        self
    }

    /// Sets `crossover_probability` (must lie in `[0, 1]`).
    pub fn with_crossover_probability(mut self, p: Real) -> Result<Self> {
        ql_require!(
            (0.0..=1.0).contains(&p),
            "Crossover probability ({p}) must be in [0,1] range"
        );
        self.crossover_probability = p;
        Ok(self)
    }

    /// Sets `population_members` (must be `> 0`) and clears `initial_population`.
    pub fn with_population_members(mut self, n: Size) -> Result<Self> {
        ql_require!(n > 0, "Positive number of population members required");
        self.population_members = n;
        self.initial_population.clear();
        Ok(self)
    }

    /// Sets `initial_population` and updates `population_members`.
    pub fn with_initial_population(mut self, c: Vec<Array>) -> Self {
        self.population_members = c.len();
        self.initial_population = c;
        self
    }

    /// Sets `upper_bound`.
    pub fn with_upper_bound(mut self, u: Array) -> Self {
        self.upper_bound = u;
        self
    }

    /// Sets `lower_bound`.
    pub fn with_lower_bound(mut self, l: Array) -> Self {
        self.lower_bound = l;
        self
    }

    /// Sets `seed`.
    pub fn with_seed(mut self, s: BigNatural) -> Self {
        self.seed = s;
        self
    }

    /// Sets `crossover_is_adaptive`.
    pub fn with_adaptive_crossover(mut self, b: bool) -> Self {
        self.crossover_is_adaptive = b;
        self
    }

    /// Sets `stepsize_weight` (must lie in `[0, 2]`).
    pub fn with_stepsize_weight(mut self, w: Real) -> Result<Self> {
        ql_require!(
            (0.0..=2.0).contains(&w),
            "Step size weight ({w}) must be in [0,2] range"
        );
        self.stepsize_weight = w;
        Ok(self)
    }

    /// Sets `crossover_type`.
    pub fn with_crossover_type(mut self, t: CrossoverType) -> Self {
        self.crossover_type = t;
        self
    }

    /// Sets `parallel_evaluation`: evaluate the cost of every population member of a
    /// generation concurrently on the current [rayon] thread pool. This is a Rust-only
    /// extension; QuantLib evaluates sequentially.
    ///
    /// The number of threads is not fixed here. By default rayon's global pool has one
    /// thread per available CPU (as reported by [`std::thread::available_parallelism`],
    /// which honours affinity masks and cgroup quotas), overridable with the
    /// `RAYON_NUM_THREADS` environment variable; to choose explicitly, call
    /// [`minimize`](OptimizationMethod::minimize) inside
    /// [`rayon::ThreadPool::install`]. With a single thread the evaluation runs
    /// sequentially.
    ///
    /// Only the cost evaluations run concurrently; all random draws stay sequential, so
    /// the result is identical to the sequential run whatever the thread count, **provided
    /// the cost function is a pure function of its argument**. Do not enable this for cost
    /// functions that write shared state before reading it back, such as model calibration
    /// (`CalibrationFunction` sets the model parameters, then prices the instruments):
    /// concurrent evaluations would interleave and price with each other's parameters.
    /// Cost functions that hold one lock for the whole evaluation are safe but gain
    /// nothing. Parallelism pays off when one evaluation is expensive relative to the
    /// scheduling overhead (roughly, more than a few microseconds).
    pub fn with_parallel_evaluation(mut self, b: bool) -> Self {
        self.parallel_evaluation = b;
        self
    }

    /// Sets `strategy`.
    pub fn with_strategy(mut self, s: Strategy) -> Self {
        self.strategy = s;
        self
    }
}

/// Differential Evolution global optimizer (`QuantLib::DifferentialEvolution`).
#[derive(Debug, Clone)]
pub struct DifferentialEvolution {
    configuration: Configuration,
    upper_bound: Array,
    lower_bound: Array,
    curr_gen_size_weights: Array,
    curr_gen_crossover: Array,
    best_member_ever: Candidate,
    rng: MersenneTwisterUniformRng,
}

impl Default for DifferentialEvolution {
    fn default() -> Self {
        Self::new(Configuration::default())
    }
}

impl DifferentialEvolution {
    /// Creates a `DifferentialEvolution` optimizer from a [`Configuration`].
    pub fn new(configuration: Configuration) -> Self {
        let rng = MersenneTwisterUniformRng::new(configuration.seed);
        Self {
            configuration,
            upper_bound: Array::default(),
            lower_bound: Array::default(),
            curr_gen_size_weights: Array::default(),
            curr_gen_crossover: Array::default(),
            best_member_ever: Candidate::new(0),
            rng,
        }
    }

    /// Returns a reference to the configuration.
    pub const fn configuration(&self) -> &Configuration {
        &self.configuration
    }

    fn randomize_slice<T>(slice: &mut [T], rng: &mut MersenneTwisterUniformRng) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = (rng.next_int32() as Size) % (i + 1);
            slice.swap(i, j);
        }
    }

    fn fill_initial_population(
        &mut self,
        population: &mut [Candidate],
        problem: &Problem<'_>,
    ) -> Result<()> {
        let dim = problem.current_value().len();
        population[0].values = problem.current_value().clone();
        population[0].cost = problem.cost_function().value(&population[0].values)?;
        for cand in population.iter_mut().skip(1) {
            for i in 0..dim {
                let l = self.lower_bound[i];
                let u = self.upper_bound[i];
                cand.values[i] = l + (u - l) * self.rng.next_real();
            }
        }
        self.evaluate_costs(&mut population[1..], problem.cost_function());
        Ok(())
    }

    /// Sets each member's cost to its cost-function value, or [`QL_MAX_REAL`] if the
    /// evaluation fails or is not finite. Runs in parallel when
    /// [`Configuration::parallel_evaluation`] is set and the current rayon pool has more
    /// than one thread. Draws no random numbers, so the outcome does not depend on the
    /// evaluation order.
    fn evaluate_costs(&self, members: &mut [Candidate], cost_function: &dyn CostFunction) {
        let evaluate = |cand: &mut Candidate| {
            let cost = cost_function.value(&cand.values).unwrap_or(QL_MAX_REAL);
            cand.cost = if cost.is_finite() { cost } else { QL_MAX_REAL };
        };
        if self.configuration.parallel_evaluation && rayon::current_num_threads() > 1 {
            members.par_iter_mut().for_each(evaluate);
        } else {
            members.iter_mut().for_each(evaluate);
        }
    }

    fn adapt_size_weights(&mut self) {
        let fl = 0.1;
        let fu = 0.9;
        let tau1 = 0.1;
        for w in &mut self.curr_gen_size_weights {
            if self.rng.next_real() < tau1 {
                *w = fl + self.rng.next_real() * fu;
            }
        }
    }

    fn adapt_crossover(&mut self) {
        let tau2 = 0.1;
        for cr in &mut self.curr_gen_crossover {
            if self.rng.next_real() < tau2 {
                *cr = self.rng.next_real();
            }
        }
    }

    /// Writes the per-member mutation probabilities for the configured crossover type.
    fn fill_mutation_probabilities(&self, probs: &mut [Real], dim: Size) {
        let cr = self.curr_gen_crossover.as_slice();
        let dim_r = dim as Real;
        match self.configuration.crossover_type {
            CrossoverType::Normal => probs.copy_from_slice(cr),
            CrossoverType::Binomial => {
                for (p, &c) in probs.iter_mut().zip(cr) {
                    *p = c * (1.0 - 1.0 / dim_r) + (1.0 / dim_r);
                }
            }
            CrossoverType::Exponential => {
                let dim_i = dim as i32;
                for (p, &c) in probs.iter_mut().zip(cr) {
                    *p = (1.0 - c.powi(dim_i)) / (dim_r * (1.0 - c));
                }
            }
        }
    }

    fn crossover(
        &mut self,
        ws: &mut Workspace,
        population: &mut [Candidate],
        mirror: Mirror,
        problem: &mut Problem<'_>,
    ) {
        if self.configuration.crossover_is_adaptive {
            self.adapt_crossover();
        }

        let pop_len = population.len();
        let dim = population[0].values.len();
        self.fill_mutation_probabilities(&mut ws.mutation_probabilities, dim);

        // Crossover masks (1.0 = take mutant, 0.0 = keep old), stored row-major
        // pop_len x dim. All mask draws happen before any bounds draws, as in QuantLib.
        ws.crossover_mask.fill(1.0);
        ws.inv_crossover_mask.fill(1.0);
        for (cm_iter, &mut_prob) in ws.mutation_probabilities.iter().enumerate() {
            for mem_iter in 0..dim {
                let idx = cm_iter * dim + mem_iter;
                if self.rng.next_real() < mut_prob {
                    ws.inv_crossover_mask[idx] = 0.0;
                } else {
                    ws.crossover_mask[idx] = 0.0;
                }
            }
        }

        for pop_iter in 0..pop_len {
            let old = ws.old_population[pop_iter].values.as_slice();
            let row = pop_iter * dim..(pop_iter + 1) * dim;
            let mask = &ws.crossover_mask[row.clone()];
            let inv_mask = &ws.inv_crossover_mask[row];
            let next_vals = population[pop_iter].values.as_mut_slice();
            for mem_iter in 0..dim {
                next_vals[mem_iter] =
                    old[mem_iter] * inv_mask[mem_iter] + next_vals[mem_iter] * mask[mem_iter];
            }

            if self.configuration.apply_bounds {
                let mirror_vals = match mirror {
                    Mirror::Shuffled1 => ws.shuffled_pop1[pop_iter].values.as_slice(),
                    Mirror::Best => self.best_member_ever.values.as_slice(),
                };
                for mem_iter in 0..dim {
                    let ub = self.upper_bound[mem_iter];
                    if next_vals[mem_iter] > ub {
                        next_vals[mem_iter] =
                            ub + self.rng.next_real() * (mirror_vals[mem_iter] - ub);
                    }
                    let lb = self.lower_bound[mem_iter];
                    if next_vals[mem_iter] < lb {
                        next_vals[mem_iter] =
                            lb + self.rng.next_real() * (mirror_vals[mem_iter] - lb);
                    }
                }
            }
        }

        // All random draws are done; the cost evaluations are independent.
        self.evaluate_costs(population, problem.cost_function());
        problem.add_function_evaluations(pop_len);
    }

    /// Shuffles `population` and snapshots it into `shuffled_pop1`, then shuffles again.
    /// With `shuffled_pop2`, also snapshots that second shuffle and shuffles a third time.
    fn shuffle_into(
        &mut self,
        population: &mut [Candidate],
        shuffled_pop1: &mut [Candidate],
        shuffled_pop2: Option<&mut [Candidate]>,
    ) {
        Self::randomize_slice(population, &mut self.rng);
        copy_population(shuffled_pop1, population);
        Self::randomize_slice(population, &mut self.rng);
        if let Some(shuffled_pop2) = shuffled_pop2 {
            copy_population(shuffled_pop2, population);
            Self::randomize_slice(population, &mut self.rng);
        }
    }

    /// Mutation step followed by crossover. All work buffers come from `ws`, so a
    /// generation performs no heap allocation; arithmetic and random-draw order match
    /// QuantLib's `calculateNextGeneration` exactly.
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn calculate_next_generation(
        &mut self,
        population: &mut [Candidate],
        ws: &mut Workspace,
        problem: &mut Problem<'_>,
    ) {
        copy_population(&mut ws.old_population, population);
        let pop_len = population.len();
        let f = self.configuration.stepsize_weight;
        let mirror;

        match self.configuration.strategy {
            Strategy::Rand1Standard => {
                self.shuffle_into(
                    population,
                    &mut ws.shuffled_pop1,
                    Some(&mut ws.shuffled_pop2),
                );
                mirror = Mirror::Shuffled1;
                for i in 0..pop_len {
                    let s1 = ws.shuffled_pop1[i].values.as_slice();
                    let s2 = ws.shuffled_pop2[i].values.as_slice();
                    for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                        *v += (s1[k] - s2[k]) * f;
                    }
                }
            }
            Strategy::BestMemberWithJitter => {
                self.shuffle_into(population, &mut ws.shuffled_pop1, None);
                mirror = Mirror::Best;
                let best = self.best_member_ever.values.as_slice();
                for i in 0..pop_len {
                    for j in &mut ws.jitter {
                        *j = self.rng.next_real();
                    }
                    let s1 = ws.shuffled_pop1[i].values.as_slice();
                    for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                        let diff = s1[k] - *v;
                        let scale = ws.jitter[k] * 0.0001 + f;
                        *v = best[k] + diff * scale;
                    }
                }
            }
            Strategy::CurrentToBest2Diffs => {
                self.shuffle_into(population, &mut ws.shuffled_pop1, None);
                mirror = Mirror::Shuffled1;
                let best = self.best_member_ever.values.as_slice();
                for i in 0..pop_len {
                    let old = ws.old_population[i].values.as_slice();
                    let s1 = ws.shuffled_pop1[i].values.as_slice();
                    for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                        *v = old[k] + (best[k] - old[k]) * f + (*v - s1[k]) * f;
                    }
                }
            }
            Strategy::Rand1DiffWithPerVectorDither => {
                self.shuffle_into(
                    population,
                    &mut ws.shuffled_pop1,
                    Some(&mut ws.shuffled_pop2),
                );
                mirror = Mirror::Shuffled1;
                for fw in &mut ws.f_weight {
                    *fw = (1.0 - f) * self.rng.next_real() + f;
                }
                for i in 0..pop_len {
                    let s1 = ws.shuffled_pop1[i].values.as_slice();
                    let s2 = ws.shuffled_pop2[i].values.as_slice();
                    for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                        *v += ws.f_weight[k] * (s1[k] - s2[k]);
                    }
                }
            }
            Strategy::Rand1DiffWithDither => {
                self.shuffle_into(
                    population,
                    &mut ws.shuffled_pop1,
                    Some(&mut ws.shuffled_pop2),
                );
                mirror = Mirror::Shuffled1;
                let f_weight = (1.0 - f) * self.rng.next_real() + f;
                for i in 0..pop_len {
                    let s1 = ws.shuffled_pop1[i].values.as_slice();
                    let s2 = ws.shuffled_pop2[i].values.as_slice();
                    for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                        *v += (s1[k] - s2[k]) * f_weight;
                    }
                }
            }
            Strategy::EitherOrWithOptimalRecombination => {
                self.shuffle_into(
                    population,
                    &mut ws.shuffled_pop1,
                    Some(&mut ws.shuffled_pop2),
                );
                mirror = Mirror::Shuffled1;
                let prob_f_weight = 0.5;
                if self.rng.next_real() < prob_f_weight {
                    for i in 0..pop_len {
                        let old = ws.old_population[i].values.as_slice();
                        let s1 = ws.shuffled_pop1[i].values.as_slice();
                        let s2 = ws.shuffled_pop2[i].values.as_slice();
                        for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                            *v = old[k] + (s1[k] - s2[k]) * f;
                        }
                    }
                } else {
                    let k_weight = f64::midpoint(f, 1.0);
                    for i in 0..pop_len {
                        let old = ws.old_population[i].values.as_slice();
                        let s1 = ws.shuffled_pop1[i].values.as_slice();
                        let s2 = ws.shuffled_pop2[i].values.as_slice();
                        for (k, v) in population[i].values.as_mut_slice().iter_mut().enumerate() {
                            let term = (s1[k] - s2[k]) - *v * 2.0;
                            *v = old[k] + term * k_weight;
                        }
                    }
                }
            }
            Strategy::Rand1SelfadaptiveWithRotation => {
                self.shuffle_into(
                    population,
                    &mut ws.shuffled_pop1,
                    Some(&mut ws.shuffled_pop2),
                );
                mirror = Mirror::Shuffled1;
                self.adapt_size_weights();
                for i in 0..pop_len {
                    let vals = population[i].values.as_mut_slice();
                    let best = self.best_member_ever.values.as_slice();
                    if self.rng.next_real() < 0.1 {
                        vals.copy_from_slice(best);
                        Self::randomize_slice(vals, &mut self.rng);
                    } else {
                        let w = self.curr_gen_size_weights[i];
                        let s1 = ws.shuffled_pop1[i].values.as_slice();
                        let s2 = ws.shuffled_pop2[i].values.as_slice();
                        for (k, v) in vals.iter_mut().enumerate() {
                            *v = best[k] + (s1[k] - s2[k]) * w;
                        }
                    }
                }
            }
        }

        self.crossover(ws, population, mirror, problem);
    }
}

/// Source of the "mirror" values used to bounce out-of-bounds trial values back inside.
#[derive(Clone, Copy)]
enum Mirror {
    /// The first shuffled copy of the population.
    Shuffled1,
    /// The best member found so far (for every population member).
    Best,
}

/// Per-`minimize` work buffers, allocated once and reused by every generation.
struct Workspace {
    old_population: Vec<Candidate>,
    shuffled_pop1: Vec<Candidate>,
    shuffled_pop2: Vec<Candidate>,
    mutation_probabilities: Vec<Real>,
    crossover_mask: Vec<Real>,
    inv_crossover_mask: Vec<Real>,
    f_weight: Vec<Real>,
    jitter: Vec<Real>,
}

impl Workspace {
    fn new(pop_len: Size, dim: Size, crossover_len: Size) -> Self {
        Self {
            old_population: vec![Candidate::new(dim); pop_len],
            shuffled_pop1: vec![Candidate::new(dim); pop_len],
            shuffled_pop2: vec![Candidate::new(dim); pop_len],
            mutation_probabilities: vec![0.0; crossover_len],
            crossover_mask: vec![1.0; crossover_len * dim],
            inv_crossover_mask: vec![1.0; crossover_len * dim],
            f_weight: vec![0.0; dim],
            jitter: vec![0.0; dim],
        }
    }
}

/// Copies values and costs from `src` into the same-shaped `dst` without allocating.
fn copy_population(dst: &mut [Candidate], src: &[Candidate]) {
    for (d, s) in dst.iter_mut().zip(src) {
        d.values.as_mut_slice().copy_from_slice(s.values.as_slice());
        d.cost = s.cost;
    }
}

/// Swaps the member with the lowest cost into the first place.
///
/// Which member is in which place matters to the next generation. This leaves the others where
/// `std::partial_sort` puts them in GCC's library, so results are those of QuantLib built with it.
fn move_best_to_front(population: &mut [Candidate]) {
    for i in 1..population.len() {
        if population[i].cost.total_cmp(&population[0].cost).is_lt() {
            population.swap(0, i);
        }
    }
}

impl OptimizationMethod for DifferentialEvolution {
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let dim = problem.current_value().len();
        if self.configuration.upper_bound.is_empty() {
            self.upper_bound = problem.constraint().upper_bound(problem.current_value());
        } else {
            ql_require!(
                self.configuration.upper_bound.len() == dim,
                "wrong upper bound size in differential evolution configuration"
            );
            self.upper_bound = self.configuration.upper_bound.clone();
        }
        if self.configuration.lower_bound.is_empty() {
            self.lower_bound = problem.constraint().lower_bound(problem.current_value());
        } else {
            ql_require!(
                self.configuration.lower_bound.len() == dim,
                "wrong lower bound size in differential evolution configuration"
            );
            self.lower_bound = self.configuration.lower_bound.clone();
        }

        self.curr_gen_size_weights = Array::from_elem(
            self.configuration.population_members,
            self.configuration.stepsize_weight,
        );
        self.curr_gen_crossover = Array::from_elem(
            self.configuration.population_members,
            self.configuration.crossover_probability,
        );

        let mut population: Vec<Candidate>;
        if self.configuration.initial_population.is_empty() {
            population = vec![Candidate::new(dim); self.configuration.population_members];
            self.fill_initial_population(&mut population, problem)?;
        } else {
            let pop_len = self.configuration.initial_population.len();
            population = Vec::with_capacity(pop_len);
            for init_vals in &self.configuration.initial_population {
                ql_require!(
                    init_vals.len() == dim,
                    "wrong values size in initial population"
                );
                let cost = problem.cost_function().value(init_vals)?;
                population.push(Candidate {
                    values: init_vals.clone(),
                    cost,
                });
            }
        }

        move_best_to_front(&mut population);
        self.best_member_ever = population[0].clone();
        let mut ws = Workspace::new(population.len(), dim, self.curr_gen_crossover.len());
        let mut fx_old = population[0].cost;
        let mut iteration: Size = 0;
        let mut stationary_point_iteration: Size = 0;

        while !end_criteria.check_max_iterations(iteration, &mut ec_type) {
            iteration += 1;
            self.calculate_next_generation(&mut population, &mut ws, problem);
            move_best_to_front(&mut population);
            if population[0].cost < self.best_member_ever.cost {
                copy_population(
                    std::slice::from_mut(&mut self.best_member_ever),
                    &population[..1],
                );
            }
            let fx_new = population[0].cost;
            if end_criteria.check_stationary_function_value(
                fx_old,
                fx_new,
                &mut stationary_point_iteration,
                &mut ec_type,
            ) {
                break;
            }
            fx_old = fx_new;
        }

        problem.set_current_value(self.best_member_ever.values.clone());
        problem.set_function_value(self.best_member_ever.cost);
        Ok(ec_type)
    }
}
