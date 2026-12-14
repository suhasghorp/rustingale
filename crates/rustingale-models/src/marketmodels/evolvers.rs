//! Monte Carlo evolvers for forward-rate market models
//! (`ql/models/marketmodels/evolver.hpp` and `evolvers/`).

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_math::Matrix;
use rustingale_math::distributions::NormalDistribution;

use super::brownian_generator::{BrownianGenerator, BrownianGeneratorFactory};
use super::curve_state::{CmSwapCurveState, CoterminalSwapCurveState, CurveState, LmmCurveState};
use super::drift_computation::{
    CmsmmDriftCalculator, LmmDriftCalculator, LmmNormalDriftCalculator, SmmDriftCalculator,
};
use super::evolution_description::{check_compatibility, is_in_terminal_measure};
use super::market_model::MarketModel;
use super::vol_process::MarketModelVolProcess;

/// Steps a curve state through the evolution times of a market model, one Monte Carlo
/// path at a time (`QuantLib::MarketModelEvolver`).
pub trait MarketModelEvolver: Send + fmt::Debug {
    /// Numeraire bond index used during each step.
    fn numeraires(&self) -> &[Size];
    /// Starts a new path and returns its weight.
    ///
    /// # Errors
    /// Propagates random-number generator failures.
    fn start_new_path(&mut self) -> Result<Real>;
    /// Evolves to the next evolution time and returns the step weight.
    ///
    /// # Errors
    /// Propagates random-number generator failures.
    fn advance_step(&mut self) -> Result<Real>;
    /// Index of the next step to be taken.
    fn current_step(&self) -> Size;
    /// Curve state at the current evolution time.
    fn current_state(&self) -> &dyn CurveState;
    /// Replaces today's rates with those of `state`.
    ///
    /// # Errors
    /// Returns an error if `state` has the wrong number of rates.
    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()>;
}

/// `Σ_k A[i][k] z[k]`.
#[inline]
fn row_dot(a: &Matrix, i: Size, z: &[Real]) -> Real {
    z.iter().enumerate().map(|(k, zk)| a[(i, k)] * zk).sum()
}

/// State shared by every forward-rate evolver.
#[derive(Debug)]
struct EvolverCore {
    model: Arc<dyn MarketModel>,
    numeraires: Vec<Size>,
    initial_step: Size,
    current_step: Size,
    generator: Box<dyn BrownianGenerator>,
    curve_state: LmmCurveState,
    forwards: Vec<Rate>,
    displacements: Vec<Spread>,
    alive: Vec<Size>,
    brownians: Vec<Real>,
    drifts1: Vec<Real>,
    drifts2: Vec<Real>,
    initial_drifts: Vec<Real>,
}

impl EvolverCore {
    fn new(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        Self::with_extra_variates(model, factory, numeraires, initial_step, 0)
    }

    /// Like [`Self::new`], with a generator drawing `extra` variates per step beyond the
    /// model's factors.
    fn with_extra_variates(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
        extra: Size,
    ) -> Result<Self> {
        let evolution = model.evolution();
        check_compatibility(evolution, &numeraires)?;
        let steps = evolution.number_of_steps();
        ql_require!(
            initial_step < steps,
            "initial step ({initial_step}) must be less than the number of steps ({steps})"
        );
        let n = model.number_of_rates();
        let factors = model.number_of_factors();
        Ok(Self {
            generator: factory.create(factors + extra, steps - initial_step)?,
            curve_state: LmmCurveState::new(evolution.rate_times().to_vec())?,
            forwards: model.initial_rates().to_vec(),
            displacements: model.displacements().to_vec(),
            alive: evolution.first_alive_rate().to_vec(),
            brownians: vec![0.0; factors],
            drifts1: vec![0.0; n],
            drifts2: vec![0.0; n],
            initial_drifts: vec![0.0; n],
            numeraires,
            initial_step,
            current_step: initial_step,
            model,
        })
    }

    fn n(&self) -> Size {
        self.forwards.len()
    }

    fn check_forwards(&self, forwards: &[Rate]) -> Result<()> {
        ql_require!(
            forwards.len() == self.n(),
            "mismatch between forwards and rateTimes"
        );
        Ok(())
    }
}

/// Discretisation scheme of a [`LogNormalFwdRateEvolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LogNormalScheme {
    /// Plain Euler step in log space (`QuantLib::LogNormalFwdRateEuler`).
    Euler,
    /// Predictor-corrector (`QuantLib::LogNormalFwdRatePc`).
    PredictorCorrector,
    /// Balland predictor-corrector, re-evaluating drifts at the geometric mean of the
    /// forwards at the start and the end of the step (`QuantLib::LogNormalFwdRateBalland`).
    ///
    /// C++ takes today's forwards for those at the start of every step, which biases all
    /// steps but the first, and leaves the displacements out of the mean, which is then
    /// NaN for negative forwards.
    Balland,
    /// Iterative predictor-corrector; terminal measure only
    /// (`QuantLib::LogNormalFwdRateIpc`).
    IterativePredictorCorrector,
    /// Balland's drifts, computed rate by rate from the last one; terminal measure only
    /// (`QuantLib::LogNormalFwdRateiBalland`).
    IterativeBalland,
}

impl LogNormalScheme {
    /// Whether the rates are evolved one by one from the last, as the terminal measure
    /// allows: the drift of each depends only on those after it.
    const fn is_iterative(self) -> bool {
        matches!(
            self,
            Self::IterativePredictorCorrector | Self::IterativeBalland
        )
    }
}

/// Displaced-lognormal forward-rate evolver (`LogNormalFwdRateEuler`, `…Pc`,
/// `…Balland`, `…Ipc`, `…iBalland`).
#[derive(Debug)]
pub struct LogNormalFwdRateEvolver {
    scheme: LogNormalScheme,
    core: EvolverCore,
    calculators: Vec<LmmDriftCalculator>,
    fixed_drifts: Vec<Vec<Real>>,
    log_forwards: Vec<Real>,
    initial_log_forwards: Vec<Real>,
    previous_log_forwards: Vec<Real>,
    /// Iterative schemes only: `τ_i (f_i + d_i) / (1 + τ_i f_i)` of already-evolved rates.
    g: Vec<Real>,
    rate_taus: Vec<Time>,
}

impl LogNormalFwdRateEvolver {
    /// Creates an evolver for `model` driven by generators from `factory`, using
    /// `numeraires[k]` as numeraire during step `k` and starting at `initial_step`.
    ///
    /// # Errors
    /// Returns an error if the numeraires are incompatible with the evolution, the IPC
    /// scheme is requested outside the terminal measure, or generator creation fails.
    pub fn new(
        scheme: LogNormalScheme,
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        if scheme.is_iterative() {
            ql_require!(
                is_in_terminal_measure(model.evolution(), &numeraires),
                "terminal measure required for {scheme:?}"
            );
        }
        let core = EvolverCore::new(model, factory, numeraires, initial_step)?;
        let model = &core.model;
        let evolution = model.evolution();
        let n = core.n();
        let steps = evolution.number_of_steps();
        let mut calculators = Vec::with_capacity(steps);
        let mut fixed_drifts = Vec::with_capacity(steps);
        for j in 0..steps {
            calculators.push(LmmDriftCalculator::new(
                model.pseudo_root(j),
                &core.displacements,
                evolution.rate_taus(),
                core.numeraires[j],
                core.alive[j],
            )?);
            let c = model.covariance(j);
            fixed_drifts.push((0..n).map(|k| -0.5 * c[(k, k)]).collect());
        }
        let rate_taus = evolution.rate_taus().to_vec();
        let initial = model.initial_rates().to_vec();
        let mut evolver = Self {
            scheme,
            calculators,
            fixed_drifts,
            log_forwards: vec![0.0; n],
            initial_log_forwards: vec![0.0; n],
            previous_log_forwards: vec![0.0; n],
            g: vec![0.0; n],
            rate_taus,
            core,
        };
        evolver.set_forwards(&initial)?;
        Ok(evolver)
    }

    /// Discretisation scheme.
    pub fn scheme(&self) -> LogNormalScheme {
        self.scheme
    }

    /// Gaussian variates drawn for the last step
    /// (`LogNormalFwdRateEuler::browniansThisStep`).
    pub fn brownians_this_step(&self) -> &[Real] {
        &self.core.brownians
    }

    fn set_forwards(&mut self, forwards: &[Rate]) -> Result<()> {
        self.core.check_forwards(forwards)?;
        for (l, (f, d)) in self
            .initial_log_forwards
            .iter_mut()
            .zip(forwards.iter().zip(&self.core.displacements))
        {
            *l = (f + d).ln();
        }
        let step = self.core.initial_step;
        self.calculators[step].compute_from_forwards(forwards, &mut self.core.initial_drifts);
        Ok(())
    }

    fn advance_iterative_step(&mut self, step: usize, alive: usize, n: usize) {
        let a = self.core.model.pseudo_root(step);
        let c = self.core.model.covariance(step);
        for i in (alive..n).rev() {
            let drift: Real = -(i + 1..n).map(|j| self.g[j] * c[(i, j)]).sum::<Real>();
            let drift = if self.scheme == LogNormalScheme::IterativePredictorCorrector {
                Real::midpoint(self.core.drifts1[i], drift)
            } else {
                drift
            };
            self.log_forwards[i] +=
                drift + self.fixed_drifts[step][i] + row_dot(a, i, &self.core.brownians);
            self.core.forwards[i] = self.log_forwards[i].exp() - self.core.displacements[i];
            let tau = self.rate_taus[i];
            let f = if self.scheme == LogNormalScheme::IterativePredictorCorrector {
                self.core.forwards[i]
            } else {
                Real::midpoint(self.previous_log_forwards[i], self.log_forwards[i]).exp()
                    - self.core.displacements[i]
            };
            self.g[i] = tau * (f + self.core.displacements[i]) / (1.0 + tau * f);
        }
    }

    fn advance_standard_step(&mut self, step: usize, alive: usize, n: usize) {
        let a = self.core.model.pseudo_root(step);
        for i in alive..n {
            self.log_forwards[i] += self.core.drifts1[i]
                + self.fixed_drifts[step][i]
                + row_dot(a, i, &self.core.brownians);
            self.core.forwards[i] = self.log_forwards[i].exp() - self.core.displacements[i];
        }
        match self.scheme {
            LogNormalScheme::PredictorCorrector => {
                self.calculators[step]
                    .compute_from_forwards(&self.core.forwards, &mut self.core.drifts2);
                for i in alive..n {
                    self.log_forwards[i] += (self.core.drifts2[i] - self.core.drifts1[i]) / 2.0;
                    self.core.forwards[i] =
                        self.log_forwards[i].exp() - self.core.displacements[i];
                }
            }
            LogNormalScheme::Balland => {
                for i in alive..n {
                    self.core.forwards[i] =
                        Real::midpoint(self.previous_log_forwards[i], self.log_forwards[i]).exp()
                            - self.core.displacements[i];
                }
                self.calculators[step]
                    .compute_from_forwards(&self.core.forwards, &mut self.core.drifts2);
                for i in alive..n {
                    self.log_forwards[i] += self.core.drifts2[i] - self.core.drifts1[i];
                    self.core.forwards[i] =
                        self.log_forwards[i].exp() - self.core.displacements[i];
                }
            }
            LogNormalScheme::Euler
            | LogNormalScheme::IterativePredictorCorrector
            | LogNormalScheme::IterativeBalland => {}
        }
    }
}

impl MarketModelEvolver for LogNormalFwdRateEvolver {
    fn numeraires(&self) -> &[Size] {
        &self.core.numeraires
    }

    fn start_new_path(&mut self) -> Result<Real> {
        self.core.current_step = self.core.initial_step;
        self.log_forwards
            .copy_from_slice(&self.initial_log_forwards);
        self.core.generator.next_path()
    }

    fn advance_step(&mut self) -> Result<Real> {
        let step = self.core.current_step;
        let n = self.core.n();
        if step > self.core.initial_step {
            match self.scheme {
                LogNormalScheme::IterativePredictorCorrector => self.calculators[step]
                    .compute_plain(&self.core.forwards, &mut self.core.drifts1),
                // This scheme needs no drifts from the start of the step.
                LogNormalScheme::IterativeBalland => {}
                _ => self.calculators[step]
                    .compute_from_forwards(&self.core.forwards, &mut self.core.drifts1),
            }
        } else {
            self.core.drifts1.copy_from_slice(&self.core.initial_drifts);
        }

        let weight = self.core.generator.next_step(&mut self.core.brownians)?;
        let alive = self.core.alive[step];

        self.previous_log_forwards
            .copy_from_slice(&self.log_forwards);

        if self.scheme.is_iterative() {
            self.advance_iterative_step(step, alive, n);
        } else {
            self.advance_standard_step(step, alive, n);
        }

        self.core
            .curve_state
            .set_on_forward_rates(&self.core.forwards)?;
        self.core.current_step += 1;
        Ok(weight)
    }

    fn current_step(&self) -> Size {
        self.core.current_step
    }

    fn current_state(&self) -> &dyn CurveState {
        &self.core.curve_state
    }

    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()> {
        self.set_forwards(state.forward_rates())
    }
}

/// Swap-rate curve state and per-step drift calculators of a [`LogNormalSwapRatePc`]:
/// the closed set of swap-rate market models it evolves.
#[derive(Debug)]
enum SwapRateKind {
    /// Coterminal swap rates (swap market model).
    Coterminal {
        curve_state: CoterminalSwapCurveState,
        calculators: Vec<SmmDriftCalculator>,
    },
    /// Constant-maturity swap rates spanning `spanning_forwards` periods.
    ConstantMaturity {
        spanning_forwards: Size,
        curve_state: CmSwapCurveState,
        calculators: Vec<CmsmmDriftCalculator>,
    },
}

impl SwapRateKind {
    fn set_rates(&mut self, rates: &[Rate]) -> Result<()> {
        match self {
            Self::Coterminal { curve_state, .. } => curve_state.set_on_coterminal_swap_rates(rates),
            Self::ConstantMaturity { curve_state, .. } => curve_state.set_on_cm_swap_rates(rates),
        }
    }

    fn compute_drifts(&mut self, step: Size, drifts: &mut [Real]) {
        match self {
            Self::Coterminal {
                curve_state,
                calculators,
            } => calculators[step].compute(curve_state, drifts),
            Self::ConstantMaturity {
                curve_state,
                calculators,
                ..
            } => calculators[step].compute(curve_state, drifts),
        }
    }

    fn curve_state(&self) -> &dyn CurveState {
        match self {
            Self::Coterminal { curve_state, .. } => curve_state,
            Self::ConstantMaturity { curve_state, .. } => curve_state,
        }
    }

    /// This model's rates read off any curve state.
    fn rates_of<'a>(&self, state: &'a dyn CurveState) -> Cow<'a, [Rate]> {
        match self {
            Self::Coterminal { .. } => Cow::Borrowed(state.coterminal_swap_rates()),
            Self::ConstantMaturity {
                spanning_forwards, ..
            } => state.cm_swap_rates(*spanning_forwards),
        }
    }
}

/// Predictor-corrector evolver for a displaced-lognormal swap market model, whose
/// rates are either coterminal swap rates ([`Self::coterminal`],
/// `QuantLib::LogNormalCotSwapRatePc`) or constant-maturity swap rates
/// ([`Self::constant_maturity`], `QuantLib::LogNormalCmSwapRatePc`).
///
/// The two C++ classes differ only in their curve state and drift calculator.
#[derive(Debug)]
#[doc(alias = "LogNormalCotSwapRatePc", alias = "LogNormalCmSwapRatePc")]
pub struct LogNormalSwapRatePc {
    kind: SwapRateKind,
    model: Arc<dyn MarketModel>,
    numeraires: Vec<Size>,
    initial_step: Size,
    current_step: Size,
    generator: Box<dyn BrownianGenerator>,
    fixed_drifts: Vec<Vec<Real>>,
    swap_rates: Vec<Rate>,
    displacements: Vec<Spread>,
    log_swap_rates: Vec<Real>,
    initial_log_swap_rates: Vec<Real>,
    alive: Vec<Size>,
    brownians: Vec<Real>,
    drifts1: Vec<Real>,
    drifts2: Vec<Real>,
    initial_drifts: Vec<Real>,
}

impl LogNormalSwapRatePc {
    /// Evolver for a coterminal swap market model (`QuantLib::LogNormalCotSwapRatePc`):
    /// `model`'s rates are coterminal swap rates, driven by generators from `factory`,
    /// using `numeraires[k]` as numeraire during step `k` and starting at `initial_step`.
    ///
    /// # Errors
    /// Returns an error if the numeraires are incompatible with the evolution,
    /// `initial_step` is not a valid step, or generator creation fails.
    pub fn coterminal(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        let kind = SwapRateKind::Coterminal {
            curve_state: CoterminalSwapCurveState::new(model.evolution().rate_times().to_vec())?,
            calculators: drift_calculators(&model, &numeraires, |a, d, taus, num, alive| {
                SmmDriftCalculator::new(a, d, taus, num, alive)
            })?,
        };
        Self::with_kind(kind, model, factory, numeraires, initial_step)
    }

    /// Evolver for a constant-maturity swap market model
    /// (`QuantLib::LogNormalCmSwapRatePc`): `model`'s rates are CMS rates spanning
    /// `spanning_forwards` periods; see [`Self::coterminal`] for the other arguments.
    ///
    /// # Errors
    /// As [`Self::coterminal`], or if `spanning_forwards` is invalid for the rate times.
    pub fn constant_maturity(
        spanning_forwards: Size,
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        let kind = SwapRateKind::ConstantMaturity {
            spanning_forwards,
            curve_state: CmSwapCurveState::new(
                model.evolution().rate_times().to_vec(),
                spanning_forwards,
            )?,
            calculators: drift_calculators(&model, &numeraires, |a, d, taus, num, alive| {
                CmsmmDriftCalculator::new(a, d, taus, num, alive, spanning_forwards)
            })?,
        };
        Self::with_kind(kind, model, factory, numeraires, initial_step)
    }

    fn with_kind(
        kind: SwapRateKind,
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        let evolution = model.evolution();
        let steps = evolution.number_of_steps();
        ql_require!(
            initial_step < steps,
            "initial step ({initial_step}) must be less than the number of steps ({steps})"
        );
        let n = model.number_of_rates();
        let factors = model.number_of_factors();
        let fixed_drifts = (0..steps)
            .map(|j| {
                let a = model.pseudo_root(j);
                (0..n)
                    .map(|k| {
                        -0.5 * (0..a.columns())
                            .map(|q| a[(k, q)] * a[(k, q)])
                            .sum::<Real>()
                    })
                    .collect()
            })
            .collect();

        let mut evolver = Self {
            generator: factory.create(factors, steps - initial_step)?,
            swap_rates: model.initial_rates().to_vec(),
            displacements: model.displacements().to_vec(),
            alive: evolution.first_alive_rate().to_vec(),
            log_swap_rates: vec![0.0; n],
            initial_log_swap_rates: vec![0.0; n],
            brownians: vec![0.0; factors],
            drifts1: vec![0.0; n],
            drifts2: vec![0.0; n],
            initial_drifts: vec![0.0; n],
            fixed_drifts,
            kind,
            numeraires,
            initial_step,
            current_step: initial_step,
            model,
        };
        let initial = evolver.model.initial_rates().to_vec();
        evolver.set_swap_rates(&initial)?;
        Ok(evolver)
    }

    fn set_swap_rates(&mut self, swap_rates: &[Rate]) -> Result<()> {
        ql_require!(
            swap_rates.len() == self.swap_rates.len(),
            "mismatch between swapRates and rateTimes"
        );
        for (l, (r, d)) in self
            .initial_log_swap_rates
            .iter_mut()
            .zip(swap_rates.iter().zip(&self.displacements))
        {
            *l = (r + d).ln();
        }
        self.kind.set_rates(swap_rates)?;
        self.kind
            .compute_drifts(self.initial_step, &mut self.initial_drifts);
        Ok(())
    }

    fn update_swap_rate(&mut self, i: Size) {
        self.swap_rates[i] = self.log_swap_rates[i].exp() - self.displacements[i];
    }
}

/// One drift calculator per step, built by `make(pseudo_root, displacements, taus,
/// numeraire, alive)` after checking `numeraires` against the evolution.
fn drift_calculators<C>(
    model: &Arc<dyn MarketModel>,
    numeraires: &[Size],
    make: impl Fn(&Matrix, &[Spread], &[Time], Size, Size) -> Result<C>,
) -> Result<Vec<C>> {
    let evolution = model.evolution();
    check_compatibility(evolution, numeraires)?;
    let alive = evolution.first_alive_rate();
    (0..evolution.number_of_steps())
        .map(|j| {
            make(
                model.pseudo_root(j),
                model.displacements(),
                evolution.rate_taus(),
                numeraires[j],
                alive[j],
            )
        })
        .collect()
}

impl MarketModelEvolver for LogNormalSwapRatePc {
    fn numeraires(&self) -> &[Size] {
        &self.numeraires
    }

    fn start_new_path(&mut self) -> Result<Real> {
        self.current_step = self.initial_step;
        self.log_swap_rates
            .copy_from_slice(&self.initial_log_swap_rates);
        self.generator.next_path()
    }

    fn advance_step(&mut self) -> Result<Real> {
        let step = self.current_step;
        let n = self.swap_rates.len();

        // a) drifts at the start of the step
        if step > self.initial_step {
            self.kind.compute_drifts(step, &mut self.drifts1);
        } else {
            self.drifts1.copy_from_slice(&self.initial_drifts);
        }

        // b) predict with the start-of-step drifts
        let weight = self.generator.next_step(&mut self.brownians)?;
        let model = Arc::clone(&self.model);
        let a = model.pseudo_root(step);
        let alive = self.alive[step];
        for i in alive..n {
            self.log_swap_rates[i] +=
                self.drifts1[i] + self.fixed_drifts[step][i] + row_dot(a, i, &self.brownians);
            self.update_swap_rate(i);
        }
        self.kind.set_rates(&self.swap_rates)?;

        // c) drifts at the predicted rates; d) correct with their average
        self.kind.compute_drifts(step, &mut self.drifts2);
        for i in alive..n {
            self.log_swap_rates[i] += (self.drifts2[i] - self.drifts1[i]) / 2.0;
            self.update_swap_rate(i);
        }
        self.kind.set_rates(&self.swap_rates)?;

        self.current_step += 1;
        Ok(weight)
    }

    fn current_step(&self) -> Size {
        self.current_step
    }

    fn current_state(&self) -> &dyn CurveState {
        self.kind.curve_state()
    }

    /// Restarts from this model's rates read off `state` (C++ requires `state` to be
    /// the evolver's own curve-state type; any curve state works here).
    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()> {
        let rates = self.kind.rates_of(state).into_owned();
        self.set_swap_rates(&rates)
    }
}

/// Normal (Bachelier) forward-rate predictor-corrector evolver
/// (`QuantLib::NormalFwdRatePc`).
#[derive(Debug)]
pub struct NormalFwdRatePc {
    core: EvolverCore,
    calculators: Vec<LmmNormalDriftCalculator>,
    initial_forwards: Vec<Rate>,
}

impl NormalFwdRatePc {
    /// Creates the evolver; see [`LogNormalFwdRateEvolver::new`].
    ///
    /// # Errors
    /// Returns an error if the numeraires are incompatible with the evolution or
    /// generator creation fails.
    pub fn new(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        let core = EvolverCore::new(model, factory, numeraires, initial_step)?;
        let evolution = core.model.evolution();
        let calculators = (0..evolution.number_of_steps())
            .map(|j| {
                LmmNormalDriftCalculator::new(
                    core.model.pseudo_root(j),
                    evolution.rate_taus(),
                    core.numeraires[j],
                    core.alive[j],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let initial = core.model.initial_rates().to_vec();
        let mut evolver = Self {
            calculators,
            initial_forwards: initial.clone(),
            core,
        };
        evolver.set_forwards(&initial)?;
        Ok(evolver)
    }

    fn set_forwards(&mut self, forwards: &[Rate]) -> Result<()> {
        self.core.check_forwards(forwards)?;
        self.initial_forwards.copy_from_slice(forwards);
        let step = self.core.initial_step;
        self.calculators[step].compute_from_forwards(forwards, &mut self.core.initial_drifts);
        Ok(())
    }
}

impl MarketModelEvolver for NormalFwdRatePc {
    fn numeraires(&self) -> &[Size] {
        &self.core.numeraires
    }

    fn start_new_path(&mut self) -> Result<Real> {
        self.core.current_step = self.core.initial_step;
        self.core.forwards.copy_from_slice(&self.initial_forwards);
        self.core.generator.next_path()
    }

    fn advance_step(&mut self) -> Result<Real> {
        let step = self.core.current_step;
        let n = self.core.n();
        if step > self.core.initial_step {
            self.calculators[step]
                .compute_from_forwards(&self.core.forwards, &mut self.core.drifts1);
        } else {
            self.core.drifts1.copy_from_slice(&self.core.initial_drifts);
        }
        let weight = self.core.generator.next_step(&mut self.core.brownians)?;
        let a = self.core.model.pseudo_root(step);
        let alive = self.core.alive[step];
        for i in alive..n {
            self.core.forwards[i] += self.core.drifts1[i] + row_dot(a, i, &self.core.brownians);
        }
        self.calculators[step].compute_from_forwards(&self.core.forwards, &mut self.core.drifts2);
        for i in alive..n {
            self.core.forwards[i] += (self.core.drifts2[i] - self.core.drifts1[i]) / 2.0;
        }
        self.core
            .curve_state
            .set_on_forward_rates(&self.core.forwards)?;
        self.core.current_step += 1;
        Ok(weight)
    }

    fn current_step(&self) -> Size {
        self.core.current_step
    }

    fn current_state(&self) -> &dyn CurveState {
        &self.core.curve_state
    }

    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()> {
        self.set_forwards(state.forward_rates())
    }
}

/// Displaced-diffusion forward-rate predictor-corrector evolver whose covariance is
/// scaled by an independent stochastic volatility process (`QuantLib::SVDDFwdRatePc`).
///
/// Each step draws `factors + vol variates` Gaussians; the vol process takes those at
/// positions `first_volatility_factor + i·increment`.
#[derive(Debug)]
pub struct SvddFwdRatePc {
    core: EvolverCore,
    vol_process: Box<dyn MarketModelVolProcess>,
    is_vol_variate: Vec<bool>,
    calculators: Vec<LmmDriftCalculator>,
    fixed_drifts: Vec<Vec<Real>>,
    log_forwards: Vec<Real>,
    initial_log_forwards: Vec<Real>,
    all_brownians: Vec<Real>,
    vol_brownians: Vec<Real>,
}

impl SvddFwdRatePc {
    /// Creates the evolver; only `initial_step == 0` is supported, as in QuantLib.
    /// `_volatility_factor_step` is accepted for parity and, as in QuantLib, unused.
    ///
    /// # Errors
    /// Returns an error if `initial_step != 0`, the numeraires are incompatible with the
    /// evolution, or generator creation fails.
    pub fn new(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        vol_process: Box<dyn MarketModelVolProcess>,
        first_volatility_factor: Size,
        _volatility_factor_step: Size,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        ql_require!(
            initial_step == 0,
            "initial step zero only supported currently. "
        );
        let vol_factors = vol_process.variates_per_step();
        let core = EvolverCore::with_extra_variates(
            model,
            factory,
            numeraires,
            initial_step,
            vol_factors,
        )?;
        let model = &core.model;
        let evolution = model.evolution();
        let n = core.n();
        let steps = evolution.number_of_steps();
        let mut calculators = Vec::with_capacity(steps);
        let mut fixed_drifts = Vec::with_capacity(steps);
        for j in 0..steps {
            calculators.push(LmmDriftCalculator::new(
                model.pseudo_root(j),
                &core.displacements,
                evolution.rate_taus(),
                core.numeraires[j],
                core.alive[j],
            )?);
            let c = model.covariance(j);
            fixed_drifts.push((0..n).map(|k| -0.5 * c[(k, k)]).collect());
        }
        ql_require!(vol_factors > 0, "vol_factors must be positive");
        let variates = model.number_of_factors() + vol_factors;
        let first = first_volatility_factor.min(variates - vol_factors);
        let increment = (variates - first) / vol_factors;
        let mut is_vol_variate = vec![false; variates];
        for i in 0..vol_factors {
            is_vol_variate[first + i * increment] = true;
        }
        let initial = model.initial_rates().to_vec();
        let mut evolver = Self {
            vol_process,
            is_vol_variate,
            calculators,
            fixed_drifts,
            log_forwards: vec![0.0; n],
            initial_log_forwards: vec![0.0; n],
            all_brownians: vec![0.0; variates],
            vol_brownians: vec![0.0; vol_factors],
            core,
        };
        evolver.set_forwards(&initial)?;
        Ok(evolver)
    }

    fn set_forwards(&mut self, forwards: &[Rate]) -> Result<()> {
        self.core.check_forwards(forwards)?;
        for (l, (f, d)) in self
            .initial_log_forwards
            .iter_mut()
            .zip(forwards.iter().zip(&self.core.displacements))
        {
            *l = (f + d).ln();
        }
        let step = self.core.initial_step;
        self.calculators[step].compute_from_forwards(forwards, &mut self.core.initial_drifts);
        Ok(())
    }
}

impl MarketModelEvolver for SvddFwdRatePc {
    fn numeraires(&self) -> &[Size] {
        &self.core.numeraires
    }

    fn start_new_path(&mut self) -> Result<Real> {
        self.core.current_step = self.core.initial_step;
        self.log_forwards
            .copy_from_slice(&self.initial_log_forwards);
        self.vol_process.next_path();
        self.core.generator.next_path()
    }

    fn advance_step(&mut self) -> Result<Real> {
        let step = self.core.current_step;
        let n = self.core.n();
        if step > self.core.initial_step {
            self.calculators[step]
                .compute_from_forwards(&self.core.forwards, &mut self.core.drifts1);
        } else {
            self.core.drifts1.copy_from_slice(&self.core.initial_drifts);
        }
        let weight = self.core.generator.next_step(&mut self.all_brownians)?;
        let (mut j, mut k) = (0, 0);
        for (&z, &is_vol) in self.all_brownians.iter().zip(&self.is_vol_variate) {
            if is_vol {
                self.vol_brownians[j] = z;
                j += 1;
            } else {
                self.core.brownians[k] = z;
                k += 1;
            }
        }
        let weight2 = self.vol_process.next_step(&self.vol_brownians);
        let sd = self.vol_process.step_sd()?;
        let variance = sd * sd;

        let a = self.core.model.pseudo_root(step);
        let alive = self.core.alive[step];
        for i in alive..n {
            self.log_forwards[i] += variance * (self.core.drifts1[i] + self.fixed_drifts[step][i])
                + sd * row_dot(a, i, &self.core.brownians);
            self.core.forwards[i] = self.log_forwards[i].exp() - self.core.displacements[i];
        }
        self.calculators[step].compute_from_forwards(&self.core.forwards, &mut self.core.drifts2);
        for i in alive..n {
            self.log_forwards[i] += variance * (self.core.drifts2[i] - self.core.drifts1[i]) / 2.0;
            self.core.forwards[i] = self.log_forwards[i].exp() - self.core.displacements[i];
        }
        self.core
            .curve_state
            .set_on_forward_rates(&self.core.forwards)?;
        self.core.current_step += 1;
        Ok(weight * weight2)
    }

    fn current_step(&self) -> Size {
        self.core.current_step
    }

    fn current_state(&self) -> &dyn CurveState {
        &self.core.curve_state
    }

    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()> {
        self.set_forwards(state.forward_rates())
    }
}

/// Evolver that can force chosen rates onto given values by importance sampling, for
/// Fries–Joshi proxy-simulation Greeks (`QuantLib::ConstrainedEvolver`).
pub trait ConstrainedEvolver: MarketModelEvolver {
    /// Sets which rate is constrained at each step: the swap rate from
    /// `start_index_of_swap_rate[k]` to `end_index_of_swap_rate[k]`.
    ///
    /// # Errors
    /// Returns an error if the vectors do not have one entry per step or the constraint
    /// type is unsupported.
    fn set_constraint_type(
        &mut self,
        start_index_of_swap_rate: &[Size],
        end_index_of_swap_rate: &[Size],
    ) -> Result<()>;
    /// Sets the value each step's constrained rate is forced to, where active.
    ///
    /// # Errors
    /// Returns an error if the vectors do not have one entry per step.
    fn set_this_constraint(
        &mut self,
        rate_constraints: &[Rate],
        is_constraint_active: &[bool],
    ) -> Result<()>;
}

/// Lognormal Euler evolver with forward-rate constraints
/// (`QuantLib::LogNormalFwdRateEulerConstrained`).
#[derive(Debug)]
pub struct LogNormalFwdRateEulerConstrained {
    core: EvolverCore,
    calculators: Vec<LmmDriftCalculator>,
    fixed_drifts: Vec<Vec<Real>>,
    variances: Vec<Vec<Real>>,
    log_forwards: Vec<Real>,
    initial_log_forwards: Vec<Real>,
    start_index_of_swap_rate: Vec<Size>,
    covariances: Vec<Vec<Real>>,
    rate_constraints: Vec<Real>,
    is_constraint_active: Vec<bool>,
    phi: NormalDistribution,
}

impl LogNormalFwdRateEulerConstrained {
    /// Creates an unconstrained evolver; see [`ConstrainedEvolver`] to add constraints.
    ///
    /// # Errors
    /// Returns an error if the numeraires are incompatible with the evolution or
    /// generator creation fails.
    pub fn new(
        model: Arc<dyn MarketModel>,
        factory: &dyn BrownianGeneratorFactory,
        numeraires: Vec<Size>,
        initial_step: Size,
    ) -> Result<Self> {
        let core = EvolverCore::new(model, factory, numeraires, initial_step)?;
        let model = &core.model;
        let evolution = model.evolution();
        let n = core.n();
        let steps = evolution.number_of_steps();
        let mut calculators = Vec::with_capacity(steps);
        let mut variances = Vec::with_capacity(steps);
        for j in 0..steps {
            calculators.push(LmmDriftCalculator::new(
                model.pseudo_root(j),
                &core.displacements,
                evolution.rate_taus(),
                core.numeraires[j],
                core.alive[j],
            )?);
            let c = model.covariance(j);
            variances.push((0..n).map(|k| c[(k, k)]).collect::<Vec<Real>>());
        }
        let fixed_drifts = variances
            .iter()
            .map(|v| v.iter().map(|x| -0.5 * x).collect())
            .collect();
        let initial = model.initial_rates().to_vec();
        let mut evolver = Self {
            calculators,
            fixed_drifts,
            variances,
            log_forwards: vec![0.0; n],
            initial_log_forwards: vec![0.0; n],
            start_index_of_swap_rate: Vec::new(),
            covariances: Vec::new(),
            rate_constraints: vec![0.0; steps],
            is_constraint_active: vec![false; steps],
            phi: NormalDistribution::standard(),
            core,
        };
        evolver.set_forwards(&initial)?;
        Ok(evolver)
    }

    fn set_forwards(&mut self, forwards: &[Rate]) -> Result<()> {
        self.core.check_forwards(forwards)?;
        for (l, (f, d)) in self
            .initial_log_forwards
            .iter_mut()
            .zip(forwards.iter().zip(&self.core.displacements))
        {
            *l = (f + d).ln();
        }
        let step = self.core.initial_step;
        self.calculators[step].compute_from_forwards(forwards, &mut self.core.initial_drifts);
        Ok(())
    }
}

impl ConstrainedEvolver for LogNormalFwdRateEulerConstrained {
    /// As in QuantLib, the covariances used to shift the other rates all come from the
    /// pseudo-root of the current (initial) step.
    fn set_constraint_type(
        &mut self,
        start_index_of_swap_rate: &[Size],
        end_index_of_swap_rate: &[Size],
    ) -> Result<()> {
        let steps = self.core.numeraires.len();
        ql_require!(steps > 0, "evolver must have at least one step");
        ql_require!(
            self.core.current_step < steps,
            "current step {} out of range ({steps})",
            self.core.current_step
        );
        ql_require!(
            start_index_of_swap_rate.len() == steps && end_index_of_swap_rate.len() == steps,
            "Size mismatch in constraint specification."
        );
        let a = self.core.model.pseudo_root(self.core.current_step);
        let n = self.core.n();
        let mut covariances = Vec::with_capacity(steps);
        for (&start, &end) in start_index_of_swap_rate.iter().zip(end_index_of_swap_rate) {
            ql_require!(start < n, "start index ({start}) out of range ({n})");
            ql_require!(
                start + 1 == end,
                "constrained euler currently only implemented for forward rates"
            );
            let start_row: Vec<Real> = a.row(start).iter().copied().collect();
            covariances.push((0..n).map(|j| row_dot(a, j, &start_row)).collect());
        }
        self.start_index_of_swap_rate = start_index_of_swap_rate.to_vec();
        self.covariances = covariances;
        Ok(())
    }

    /// As in QuantLib, constraint `k` is displaced by the displacement of rate `k`.
    fn set_this_constraint(
        &mut self,
        rate_constraints: &[Rate],
        is_constraint_active: &[bool],
    ) -> Result<()> {
        let steps = self.core.numeraires.len();
        ql_require!(
            rate_constraints.len() == steps,
            "wrong number of constraints specified"
        );
        ql_require!(
            is_constraint_active.len() == steps,
            "wrong number of isConstraintActive specified"
        );
        ql_require!(
            steps <= self.core.displacements.len(),
            "constraint count ({steps}) exceeds displacements ({})",
            self.core.displacements.len()
        );
        for (i, (c, r)) in self
            .rate_constraints
            .iter_mut()
            .zip(rate_constraints)
            .enumerate()
        {
            let shifted = r + self.core.displacements[i];
            ql_require!(
                shifted > 0.0,
                "displaced rate constraint must be positive: {shifted}"
            );
            *c = shifted.ln();
        }
        self.is_constraint_active
            .copy_from_slice(is_constraint_active);
        Ok(())
    }
}

impl MarketModelEvolver for LogNormalFwdRateEulerConstrained {
    fn numeraires(&self) -> &[Size] {
        &self.core.numeraires
    }

    fn start_new_path(&mut self) -> Result<Real> {
        self.core.current_step = self.core.initial_step;
        self.log_forwards
            .copy_from_slice(&self.initial_log_forwards);
        self.core.generator.next_path()
    }

    fn advance_step(&mut self) -> Result<Real> {
        let step = self.core.current_step;
        let n = self.core.n();
        if step > self.core.initial_step {
            self.calculators[step]
                .compute_from_forwards(&self.core.forwards, &mut self.core.drifts1);
        } else {
            self.core.drifts1.copy_from_slice(&self.core.initial_drifts);
        }
        let mut weight = self.core.generator.next_step(&mut self.core.brownians)?;
        let a = self.core.model.pseudo_root(step);
        let alive = self.core.alive[step];
        for i in alive..n {
            self.log_forwards[i] += self.core.drifts1[i]
                + self.fixed_drifts[step][i]
                + row_dot(a, i, &self.core.brownians);
        }
        if self.is_constraint_active[step] {
            let index = self.start_index_of_swap_rate[step];
            ql_require!(
                index < self.log_forwards.len(),
                "constraint index {index} out of range ({})",
                self.log_forwards.len()
            );
            let var = self.variances[step][index];
            ql_require!(var > 0.0, "non-positive variance at constraint step {step}");
            let required_shift = self.rate_constraints[step] - self.log_forwards[index];
            let multiplier = required_shift / var;
            for i in alive..n {
                self.log_forwards[i] += multiplier * self.covariances[step][i];
            }
            for (k, &z) in self.core.brownians.iter().enumerate() {
                let shift = multiplier * a[(index, k)];
                let base_phi = self.phi.value(z);
                ql_require!(
                    base_phi > 0.0,
                    "zero density at brownian draw z={z} during constrained step"
                );
                weight *= self.phi.value(z + shift) / base_phi;
            }
        }
        for i in alive..n {
            self.core.forwards[i] = self.log_forwards[i].exp() - self.core.displacements[i];
        }
        self.core
            .curve_state
            .set_on_forward_rates(&self.core.forwards)?;
        self.core.current_step += 1;
        Ok(weight)
    }

    fn current_step(&self) -> Size {
        self.core.current_step
    }

    fn current_state(&self) -> &dyn CurveState {
        &self.core.curve_state
    }

    fn set_initial_state(&mut self, state: &dyn CurveState) -> Result<()> {
        self.set_forwards(state.forward_rates())
    }
}
