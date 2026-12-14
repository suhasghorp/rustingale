//! Hybrid Simulated Annealing optimizer and functors matching
//! `ql/experimental/math/hybridsimulatedannealing.hpp` and
//! `ql/experimental/math/hybridsimulatedannealingfunctors.hpp`.

use crate::array::Array;
use crate::distributions::InverseCumulativeNormal;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::levenberg_marquardt::LevenbergMarquardt;
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use crate::randomnumbers::{InverseCumulativeRng, MersenneTwisterUniformRng};
use rustingale_core::{BigNatural, QL_MAX_INTEGER, Real, Result, Size, ql_require};
use std::f64::consts::PI;

/// Sampler trait for [`HybridSimulatedAnnealing`].
pub trait Sampler: Send + Sync {
    /// Draws a candidate `new_point` from `current_point` at temperature vector `temp`.
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()>;
}

/// Acceptance probability trait for [`HybridSimulatedAnnealing`].
pub trait Probability: Send + Sync {
    /// Returns `true` if transitioning from `current_value` to `new_value` at `temp` is accepted.
    fn accept(&mut self, current_value: Real, new_value: Real, temp: &Array) -> bool;
}

/// Cooling schedule trait for [`HybridSimulatedAnnealing`].
pub trait Temperature: Send + Sync {
    /// Updates `new_temp` from `curr_temp` and per-dimension `steps`.
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()>;
}

/// Reannealing schedule trait for [`HybridSimulatedAnnealing`].
pub trait Reannealing: Send + Sync {
    /// Rescales `steps` based on local sensitivity around `current_point`.
    fn reanneal(
        &mut self,
        problem: &mut Problem<'_>,
        steps: &mut Array,
        current_point: &Array,
        current_value: Real,
        curr_temp: &Array,
    ) -> Result<()>;
}

/// Log-normal sampler (`QuantLib::SamplerLogNormal`).
#[derive(Debug, Clone)]
pub struct SamplerLogNormal {
    rng: InverseCumulativeRng<MersenneTwisterUniformRng, InverseCumulativeNormal>,
}

impl Default for SamplerLogNormal {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SamplerLogNormal {
    /// Creates a `SamplerLogNormal` with the given RNG seed (`0` uses `SeedGenerator`).
    pub fn new(seed: BigNatural) -> Self {
        Self {
            rng: InverseCumulativeRng::new(MersenneTwisterUniformRng::new(seed)),
        }
    }
}

impl Sampler for SamplerLogNormal {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            new_point[i] = current_point[i] * (temp[i].sqrt() * self.rng.next().value).exp();
        }
        Ok(())
    }
}

/// Gaussian sampler (`QuantLib::SamplerGaussian`).
#[derive(Debug, Clone)]
pub struct SamplerGaussian {
    rng: InverseCumulativeRng<MersenneTwisterUniformRng, InverseCumulativeNormal>,
}

/// Alias for [`SamplerGaussian`].
pub type GaussianSampler = SamplerGaussian;

impl Default for SamplerGaussian {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SamplerGaussian {
    /// Creates a `SamplerGaussian` with the given RNG seed (`0` uses `SeedGenerator`).
    pub fn new(seed: BigNatural) -> Self {
        Self {
            rng: InverseCumulativeRng::new(MersenneTwisterUniformRng::new(seed)),
        }
    }
}

impl Sampler for SamplerGaussian {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            new_point[i] = current_point[i] + temp[i].sqrt() * self.rng.next().value;
        }
        Ok(())
    }
}

/// Ring-bounded Gaussian sampler (`QuantLib::SamplerRingGaussian`).
#[derive(Debug, Clone)]
pub struct SamplerRingGaussian {
    rng: InverseCumulativeRng<MersenneTwisterUniformRng, InverseCumulativeNormal>,
    lower: Array,
    upper: Array,
}

impl SamplerRingGaussian {
    /// Creates a `SamplerRingGaussian` within `[lower, upper]`.
    pub fn new(lower: Array, upper: Array, seed: BigNatural) -> Self {
        Self {
            rng: InverseCumulativeRng::new(MersenneTwisterUniformRng::new(seed)),
            lower,
            upper,
        }
    }
}

impl Sampler for SamplerRingGaussian {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            new_point[i] = current_point[i] + temp[i].sqrt() * self.rng.next().value;
            while new_point[i] < self.lower[i] || new_point[i] > self.upper[i] {
                if new_point[i] < self.lower[i] {
                    new_point[i] = self.upper[i] + new_point[i] - self.lower[i];
                } else {
                    new_point[i] = self.lower[i] + new_point[i] - self.upper[i];
                }
            }
        }
        Ok(())
    }
}

/// Mirror-bounded Gaussian sampler (`QuantLib::SamplerMirrorGaussian`).
#[derive(Debug, Clone)]
pub struct SamplerMirrorGaussian {
    rng: InverseCumulativeRng<MersenneTwisterUniformRng, InverseCumulativeNormal>,
    lower: Array,
    upper: Array,
}

impl SamplerMirrorGaussian {
    /// Creates a `SamplerMirrorGaussian` within `[lower, upper]`.
    pub fn new(lower: Array, upper: Array, seed: BigNatural) -> Self {
        Self {
            rng: InverseCumulativeRng::new(MersenneTwisterUniformRng::new(seed)),
            lower,
            upper,
        }
    }
}

impl Sampler for SamplerMirrorGaussian {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            new_point[i] = current_point[i] + temp[i].sqrt() * self.rng.next().value;
            while new_point[i] < self.lower[i] || new_point[i] > self.upper[i] {
                if new_point[i] < self.lower[i] {
                    new_point[i] = self.lower[i] + self.lower[i] - new_point[i];
                } else {
                    new_point[i] = self.upper[i] + self.upper[i] - new_point[i];
                }
            }
        }
        Ok(())
    }
}

/// Cauchy sampler (`QuantLib::SamplerCauchy`).
#[derive(Debug, Clone)]
pub struct SamplerCauchy {
    rng: MersenneTwisterUniformRng,
}

/// Alias for [`SamplerCauchy`].
pub type CauchySampler = SamplerCauchy;

impl Default for SamplerCauchy {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SamplerCauchy {
    /// Creates a `SamplerCauchy` with the given RNG seed (`0` uses `SeedGenerator`).
    pub fn new(seed: BigNatural) -> Self {
        Self {
            rng: MersenneTwisterUniformRng::new(seed),
        }
    }
}

impl Sampler for SamplerCauchy {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            let u = self.rng.next_real();
            let cauchy = (PI * (u - 0.5)).tan();
            new_point[i] = current_point[i] + temp[i] * cauchy;
        }
        Ok(())
    }
}

/// Very Fast Annealing sampler (`QuantLib::SamplerVeryFastAnnealing`).
#[derive(Debug, Clone)]
pub struct SamplerVeryFastAnnealing {
    lower: Array,
    upper: Array,
    rng: MersenneTwisterUniformRng,
}

impl SamplerVeryFastAnnealing {
    /// Creates a `SamplerVeryFastAnnealing` within `[lower, upper]`.
    pub fn new(lower: Array, upper: Array, seed: BigNatural) -> Result<Self> {
        ql_require!(lower.len() == upper.len(), "Incompatible input");
        Ok(Self {
            lower,
            upper,
            rng: MersenneTwisterUniformRng::new(seed),
        })
    }
}

impl Sampler for SamplerVeryFastAnnealing {
    fn sample(&mut self, new_point: &mut Array, current_point: &Array, temp: &Array) -> Result<()> {
        ql_require!(new_point.len() == current_point.len(), "Incompatible input");
        ql_require!(new_point.len() == self.lower.len(), "Incompatible input");
        ql_require!(new_point.len() == temp.len(), "Incompatible input");
        for i in 0..current_point.len() {
            new_point[i] = self.lower[i] - 1.0;
            while new_point[i] < self.lower[i] || new_point[i] > self.upper[i] {
                let draw = self.rng.next_real();
                let sign = if draw > 0.5 {
                    1.0
                } else if draw < 0.5 {
                    -1.0
                } else {
                    0.0
                };
                let y =
                    sign * temp[i] * ((1.0 + 1.0 / temp[i]).powf((2.0 * draw - 1.0).abs()) - 1.0);
                new_point[i] = current_point[i] + y * (self.upper[i] - self.lower[i]);
            }
        }
        Ok(())
    }
}

/// Always-downhill acceptance criterion (`QuantLib::ProbabilityAlwaysDownhill`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbabilityAlwaysDownhill;

impl Probability for ProbabilityAlwaysDownhill {
    fn accept(&mut self, current_value: Real, new_value: Real, _temp: &Array) -> bool {
        current_value > new_value
    }
}

/// Boltzmann acceptance probability (`QuantLib::ProbabilityBoltzmann`).
#[derive(Debug, Clone)]
pub struct ProbabilityBoltzmann {
    rng: MersenneTwisterUniformRng,
}

/// Alias for [`ProbabilityBoltzmann`].
pub type BoltzmannSampler = ProbabilityBoltzmann;

impl Default for ProbabilityBoltzmann {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ProbabilityBoltzmann {
    /// Creates a `ProbabilityBoltzmann` with the given RNG seed (`0` uses `SeedGenerator`).
    pub fn new(seed: BigNatural) -> Self {
        Self {
            rng: MersenneTwisterUniformRng::new(seed),
        }
    }
}

impl Probability for ProbabilityBoltzmann {
    fn accept(&mut self, current_value: Real, new_value: Real, temp: &Array) -> bool {
        let temperature = temp.iter().copied().fold(Real::NEG_INFINITY, Real::max);
        (1.0 / (1.0 + ((new_value - current_value) / temperature).exp())) > self.rng.next_real()
    }
}

/// Boltzmann-downhill acceptance probability (`QuantLib::ProbabilityBoltzmannDownhill`).
#[derive(Debug, Clone)]
pub struct ProbabilityBoltzmannDownhill {
    rng: MersenneTwisterUniformRng,
}

impl Default for ProbabilityBoltzmannDownhill {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ProbabilityBoltzmannDownhill {
    /// Creates a `ProbabilityBoltzmannDownhill` with the given RNG seed.
    pub fn new(seed: BigNatural) -> Self {
        Self {
            rng: MersenneTwisterUniformRng::new(seed),
        }
    }
}

impl Probability for ProbabilityBoltzmannDownhill {
    fn accept(&mut self, current_value: Real, new_value: Real, temp: &Array) -> bool {
        if new_value < current_value {
            return true;
        }
        let m_temperature = temp.iter().copied().fold(Real::NEG_INFINITY, Real::max);
        (1.0 / (1.0 + ((new_value - current_value) / m_temperature).exp())) > self.rng.next_real()
    }
}

/// Boltzmann logarithmic cooling schedule (`QuantLib::TemperatureBoltzmann`).
#[derive(Debug, Clone)]
pub struct TemperatureBoltzmann {
    initial_temp: Array,
}

impl TemperatureBoltzmann {
    /// Creates a `TemperatureBoltzmann` schedule.
    pub fn new(initial_temp: Real, dimension: Size) -> Self {
        Self {
            initial_temp: Array::from_elem(dimension, initial_temp),
        }
    }
}

impl Temperature for TemperatureBoltzmann {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()> {
        ql_require!(
            curr_temp.len() == self.initial_temp.len(),
            "Incompatible input"
        );
        ql_require!(curr_temp.len() == new_temp.len(), "Incompatible input");
        for i in 0..self.initial_temp.len() {
            new_temp[i] = self.initial_temp[i] / steps[i].ln();
        }
        Ok(())
    }
}

/// Cauchy cooling schedule (`QuantLib::TemperatureCauchy`).
#[derive(Debug, Clone)]
pub struct TemperatureCauchy {
    initial_temp: Array,
}

impl TemperatureCauchy {
    /// Creates a `TemperatureCauchy` schedule.
    pub fn new(initial_temp: Real, dimension: Size) -> Self {
        Self {
            initial_temp: Array::from_elem(dimension, initial_temp),
        }
    }
}

impl Temperature for TemperatureCauchy {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()> {
        ql_require!(
            curr_temp.len() == self.initial_temp.len(),
            "Incompatible input"
        );
        ql_require!(curr_temp.len() == new_temp.len(), "Incompatible input");
        for i in 0..self.initial_temp.len() {
            new_temp[i] = self.initial_temp[i] / steps[i];
        }
        Ok(())
    }
}

/// 1-D scaled Cauchy cooling schedule (`QuantLib::TemperatureCauchy1D`).
#[derive(Debug, Clone)]
pub struct TemperatureCauchy1D {
    inverse_n: Real,
    initial_temp: Array,
}

impl TemperatureCauchy1D {
    /// Creates a `TemperatureCauchy1D` schedule.
    pub fn new(initial_temp: Real, dimension: Size) -> Self {
        Self {
            inverse_n: 1.0 / (dimension as Real),
            initial_temp: Array::from_elem(dimension, initial_temp),
        }
    }
}

impl Temperature for TemperatureCauchy1D {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()> {
        ql_require!(
            curr_temp.len() == self.initial_temp.len(),
            "Incompatible input"
        );
        ql_require!(curr_temp.len() == new_temp.len(), "Incompatible input");
        for i in 0..self.initial_temp.len() {
            new_temp[i] = self.initial_temp[i] / steps[i].powf(self.inverse_n);
        }
        Ok(())
    }
}

/// Exponential cooling schedule (`QuantLib::TemperatureExponential`).
#[derive(Debug, Clone)]
pub struct TemperatureExponential {
    initial_temp: Array,
    power: Real,
}

impl TemperatureExponential {
    /// Creates a `TemperatureExponential` schedule with decay factor `power` (default `0.95`).
    pub fn new(initial_temp: Real, dimension: Size, power: Real) -> Self {
        Self {
            initial_temp: Array::from_elem(dimension, initial_temp),
            power,
        }
    }
}

impl Temperature for TemperatureExponential {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()> {
        ql_require!(
            curr_temp.len() == self.initial_temp.len(),
            "Incompatible input"
        );
        ql_require!(curr_temp.len() == new_temp.len(), "Incompatible input");
        for i in 0..self.initial_temp.len() {
            new_temp[i] = self.initial_temp[i] * self.power.powf(steps[i]);
        }
        Ok(())
    }
}

/// Very Fast Annealing cooling schedule (`QuantLib::TemperatureVeryFastAnnealing`).
#[derive(Debug, Clone)]
pub struct TemperatureVeryFastAnnealing {
    inverse_n: Real,
    initial_temp: Array,
    exponent: Array,
}

impl TemperatureVeryFastAnnealing {
    /// Creates a `TemperatureVeryFastAnnealing` schedule.
    pub fn new(initial_temp: Real, final_temp: Real, max_steps: Real, dimension: Size) -> Self {
        let inverse_n = 1.0 / (dimension as Real);
        let init = Array::from_elem(dimension, initial_temp);
        let coeff = max_steps.powf(-inverse_n);
        let mut exponent = Array::new(dimension);
        for i in 0..dimension {
            exponent[i] = -(final_temp / init[i]).ln() * coeff;
        }
        Self {
            inverse_n,
            initial_temp: init,
            exponent,
        }
    }
}

impl Temperature for TemperatureVeryFastAnnealing {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, steps: &Array) -> Result<()> {
        ql_require!(
            curr_temp.len() == self.initial_temp.len(),
            "Incompatible input"
        );
        ql_require!(curr_temp.len() == new_temp.len(), "Incompatible input");
        for i in 0..self.initial_temp.len() {
            new_temp[i] =
                self.initial_temp[i] * (-self.exponent[i] * steps[i].powf(self.inverse_n)).exp();
        }
        Ok(())
    }
}

/// No-op reannealing schedule (`QuantLib::ReannealingTrivial`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ReannealingTrivial;

impl Reannealing for ReannealingTrivial {
    fn reanneal(
        &mut self,
        _problem: &mut Problem<'_>,
        _steps: &mut Array,
        _current_point: &Array,
        _current_value: Real,
        _curr_temp: &Array,
    ) -> Result<()> {
        Ok(())
    }
}

/// Finite-difference sensitivity reannealing (`QuantLib::ReannealingFiniteDifferences`).
#[derive(Debug, Clone)]
pub struct ReannealingFiniteDifferences {
    step_size: Real,
    min_size: Real,
    function_tol: Real,
    n: Size,
    initial_temp: Array,
    bounded: Array,
}

impl ReannealingFiniteDifferences {
    /// Creates a `ReannealingFiniteDifferences` schedule.
    pub fn new(
        initial_temp: Real,
        dimension: Size,
        lower: Option<&Array>,
        upper: Option<&Array>,
        step_size: Real,
        min_size: Real,
        function_tol: Real,
    ) -> Result<Self> {
        let mut bounded = Array::from_elem(dimension, 1.0);
        if let (Some(lo), Some(hi)) = (lower, upper)
            && !lo.is_empty()
            && !hi.is_empty()
        {
            ql_require!(lo.len() == dimension, "Incompatible input");
            ql_require!(hi.len() == dimension, "Incompatible input");
            for i in 0..dimension {
                bounded[i] = hi[i] - lo[i];
            }
        }
        Ok(Self {
            step_size,
            min_size,
            function_tol,
            n: dimension,
            initial_temp: Array::from_elem(dimension, initial_temp),
            bounded,
        })
    }
}

impl Reannealing for ReannealingFiniteDifferences {
    fn reanneal(
        &mut self,
        problem: &mut Problem<'_>,
        steps: &mut Array,
        current_point: &Array,
        current_value: Real,
        curr_temp: &Array,
    ) -> Result<()> {
        ql_require!(curr_temp.len() == self.n, "Incompatible input");
        ql_require!(steps.len() == self.n, "Incompatible input");

        let mut finite_diffs = Array::new(self.n);
        let mut finite_diff_max = 0.0;
        let mut offset_point = current_point.clone();

        for i in 0..self.n {
            offset_point[i] += self.step_size;
            let val = problem.value(&offset_point)?;
            finite_diffs[i] = self.bounded[i] * ((val - current_value) / self.step_size).abs();
            offset_point[i] -= self.step_size;
            if finite_diffs[i] < self.min_size {
                finite_diffs[i] = self.min_size;
            }
            if finite_diffs[i] > finite_diff_max {
                finite_diff_max = finite_diffs[i];
            }
        }

        for i in 0..self.n {
            let t_ratio = self.initial_temp[i] / curr_temp[i];
            let s_ratio = finite_diff_max / finite_diffs[i];
            let arg = if s_ratio * t_ratio < self.function_tol {
                self.function_tol.ln().abs()
            } else {
                (s_ratio * t_ratio).ln().abs()
            };
            steps[i] = arg.powi(self.n as i32);
        }

        Ok(())
    }
}

/// Local optimization scheme within [`HybridSimulatedAnnealing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LocalOptimizeScheme {
    /// Never invoke a local optimizer.
    NoLocalOptimize,
    /// Run local optimizer on every accepted point.
    EveryNewPoint,
    /// Run local optimizer whenever a new best point is found.
    EveryBestPoint,
}

/// Periodic reset scheme within [`HybridSimulatedAnnealing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResetScheme {
    /// Never reset the current point.
    NoResetScheme,
    /// Reset the current point to the best point seen so far.
    ResetToBestPoint,
    /// Reset the current point to the starting point.
    ResetToOrigin,
}

/// Hybrid Simulated Annealing optimizer (`QuantLib::HybridSimulatedAnnealing`).
pub struct HybridSimulatedAnnealing<S, P, T, R = ReannealingTrivial> {
    sampler: S,
    probability: P,
    temperature: T,
    reannealing: R,
    start_temperature: Real,
    end_temperature: Real,
    re_anneal_steps: Size,
    reset_scheme: ResetScheme,
    reset_steps: Size,
    local_optimizer: Option<Box<dyn OptimizationMethod>>,
    optimize_scheme: LocalOptimizeScheme,
}

impl<S, P, T, R> std::fmt::Debug for HybridSimulatedAnnealing<S, P, T, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridSimulatedAnnealing")
            .field("start_temperature", &self.start_temperature)
            .field("end_temperature", &self.end_temperature)
            .field("re_anneal_steps", &self.re_anneal_steps)
            .finish_non_exhaustive()
    }
}

/// Alias for Gaussian simulated annealing.
pub type GaussianSimulatedAnnealing = HybridSimulatedAnnealing<
    SamplerGaussian,
    ProbabilityBoltzmannDownhill,
    TemperatureExponential,
    ReannealingTrivial,
>;

/// Alias for log-normal simulated annealing.
pub type LogNormalSimulatedAnnealing = HybridSimulatedAnnealing<
    SamplerLogNormal,
    ProbabilityBoltzmannDownhill,
    TemperatureExponential,
    ReannealingTrivial,
>;

/// Alias for mirror-Gaussian simulated annealing.
pub type MirrorGaussianSimulatedAnnealing = HybridSimulatedAnnealing<
    SamplerMirrorGaussian,
    ProbabilityBoltzmannDownhill,
    TemperatureExponential,
    ReannealingTrivial,
>;

/// Alias for Gaussian simulated re-annealing.
pub type GaussianSimulatedReAnnealing = HybridSimulatedAnnealing<
    SamplerGaussian,
    ProbabilityBoltzmannDownhill,
    TemperatureExponential,
    ReannealingFiniteDifferences,
>;

/// Alias for very fast simulated annealing.
pub type VeryFastSimulatedAnnealing = HybridSimulatedAnnealing<
    SamplerVeryFastAnnealing,
    ProbabilityBoltzmannDownhill,
    TemperatureVeryFastAnnealing,
    ReannealingTrivial,
>;

/// Alias for very fast simulated re-annealing.
pub type VeryFastSimulatedReAnnealing = HybridSimulatedAnnealing<
    SamplerVeryFastAnnealing,
    ProbabilityBoltzmannDownhill,
    TemperatureVeryFastAnnealing,
    ReannealingFiniteDifferences,
>;

impl<S, P, T, R> HybridSimulatedAnnealing<S, P, T, R>
where
    S: Sampler,
    P: Probability,
    T: Temperature,
    R: Reannealing,
{
    /// Creates a `HybridSimulatedAnnealing` optimizer with full configuration.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        sampler: S,
        probability: P,
        temperature: T,
        reannealing: R,
        start_temperature: Real,
        end_temperature: Real,
        re_anneal_steps: Size,
        reset_scheme: ResetScheme,
        reset_steps: Size,
        local_optimizer: Option<Box<dyn OptimizationMethod>>,
        optimize_scheme: LocalOptimizeScheme,
    ) -> Self {
        let effective_scheme = if local_optimizer.is_some() {
            optimize_scheme
        } else {
            LocalOptimizeScheme::NoLocalOptimize
        };
        Self {
            sampler,
            probability,
            temperature,
            reannealing,
            start_temperature,
            end_temperature,
            re_anneal_steps: if re_anneal_steps == 0 {
                QL_MAX_INTEGER as Size
            } else {
                re_anneal_steps
            },
            reset_scheme,
            reset_steps: if reset_steps == 0 {
                QL_MAX_INTEGER as Size
            } else {
                reset_steps
            },
            local_optimizer,
            optimize_scheme: effective_scheme,
        }
    }

    /// Creates a `HybridSimulatedAnnealing` optimizer with QuantLib's default parameters
    /// (`start_temperature = 200.0`, `end_temperature = 0.01`, `re_anneal_steps = 50`,
    /// `ResetToBestPoint`, `reset_steps = 150`, `LevenbergMarquardt`, `EveryBestPoint`).
    pub fn with_defaults(sampler: S, probability: P, temperature: T, reannealing: R) -> Self {
        Self::new(
            sampler,
            probability,
            temperature,
            reannealing,
            200.0,
            0.01,
            50,
            ResetScheme::ResetToBestPoint,
            150,
            Some(Box::new(LevenbergMarquardt::default())),
            LocalOptimizeScheme::EveryBestPoint,
        )
    }
}

impl<S, P, T, R> OptimizationMethod for HybridSimulatedAnnealing<S, P, T, R>
where
    S: Sampler,
    P: Probability,
    T: Temperature,
    R: Reannealing,
{
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let x = problem.current_value().clone();
        let n = x.len();
        let mut k: Size = 1;
        let mut k_stationary: Size = 1;
        let mut k_re_anneal: Size = 1;
        let mut k_reset: Size = 1;
        let max_k = end_criteria.max_iterations();
        let max_k_stationary = end_criteria.max_stationary_state_iterations();
        let mut temperature_breached = false;

        let mut current_temperature = Array::from_elem(n, self.start_temperature);
        let mut anneal_step = Array::from_elem(n, 1.0);
        let mut best_point = x.clone();
        let mut current_point = x.clone();
        let starting_point = x.clone();
        let mut new_point = x;
        let mut best_value = problem.value(&best_point)?;
        let mut current_value = best_value;
        let starting_value = best_value;

        while k <= max_k && k_stationary <= max_k_stationary && !temperature_breached {
            self.sampler
                .sample(&mut new_point, &current_point, &current_temperature)?;

            if let Ok(mut new_value) = problem.value(&new_point) {
                if self
                    .probability
                    .accept(current_value, new_value, &current_temperature)
                {
                    if self.optimize_scheme == LocalOptimizeScheme::EveryNewPoint
                        && let Some(ref mut local_opt) = self.local_optimizer
                    {
                        problem.set_current_value(new_point.clone());
                        problem.set_function_value(new_value);
                        if local_opt.minimize(problem, end_criteria).is_ok() {
                            new_point = problem.current_value().clone();
                            new_value = problem.function_value();
                        }
                    }
                    current_point = new_point.clone();
                    current_value = new_value;
                }

                if new_value < best_value {
                    if self.optimize_scheme == LocalOptimizeScheme::EveryBestPoint
                        && let Some(ref mut local_opt) = self.local_optimizer
                    {
                        problem.set_current_value(new_point.clone());
                        problem.set_function_value(new_value);
                        if local_opt.minimize(problem, end_criteria).is_ok() {
                            new_point = problem.current_value().clone();
                            new_value = problem.function_value();
                        }
                    }
                    k_stationary = 0;
                    best_value = new_value;
                    best_point = new_point.clone();
                }
            }

            k += 1;
            k_stationary += 1;
            for step in &mut anneal_step {
                *step += 1.0;
            }

            if k_re_anneal == self.re_anneal_steps {
                k_re_anneal = 0;
                self.reannealing.reanneal(
                    problem,
                    &mut anneal_step,
                    &current_point,
                    current_value,
                    &current_temperature,
                )?;
            }
            k_re_anneal += 1;

            if k_reset == self.reset_steps {
                k_reset = 0;
                match self.reset_scheme {
                    ResetScheme::NoResetScheme => {}
                    ResetScheme::ResetToOrigin => {
                        current_point = starting_point.clone();
                        current_value = starting_value;
                    }
                    ResetScheme::ResetToBestPoint => {
                        current_point = best_point.clone();
                        current_value = best_value;
                    }
                }
            }
            k_reset += 1;

            let prev_temp = current_temperature.clone();
            self.temperature
                .update(&mut current_temperature, &prev_temp, &anneal_step)?;

            temperature_breached = current_temperature
                .iter()
                .all(|&t| t < self.end_temperature);
        }

        if k > max_k {
            ec_type = EndCriteriaType::MaxIterations;
        } else if k_stationary > max_k_stationary {
            ec_type = EndCriteriaType::StationaryPoint;
        }

        problem.set_current_value(best_point);
        problem.set_function_value(best_value);
        Ok(ec_type)
    }
}
