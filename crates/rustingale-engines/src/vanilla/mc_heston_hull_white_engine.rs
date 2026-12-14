//! Monte Carlo engine for vanilla options under the Heston-Hull-White model
//! (`ql/pricingengines/vanilla/mchestonhullwhiteengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::{Arc, RwLock};

use rustingale_core::{BigNatural, Payoff, Real, Result, StrikedPayoff, Time, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::Array;
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, MultiPath, MultiPathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::HullWhite;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::HybridHestonHullWhiteProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use super::analytic_heston_hull_white_engine::AnalyticHestonHullWhiteEngine;
use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};

/// Payoff of the equity at exercise, discounted with the path's numeraire
/// (`QuantLib::HestonHullWhitePathPricer`).
#[derive(Debug, Clone)]
struct HestonHullWhitePathPricer {
    exercise_time: Time,
    payoff: StrikedPayoff,
    process: Arc<HybridHestonHullWhiteProcess>,
}

impl PathPricer<MultiPath> for HestonHullWhitePathPricer {
    fn price(&self, path: &MultiPath) -> Result<Real> {
        let size = path.path_size();
        ql_require!(size > 0, "the path cannot be empty");
        let states = Array::from_vec(
            (0..path.asset_number())
                .map(|j| path[j][size - 1])
                .collect(),
        );
        let df = 1.0 / self.process.numeraire(self.exercise_time, &states)?;
        Ok(self.payoff.value(states[0]) * df)
    }
}

/// Prices European options by Monte Carlo simulation of the joint
/// Heston-Hull-White process, discounting each path with its numeraire
/// (`QuantLib::MCHestonHullWhiteEngine<RNG, S>`).
///
/// The control variate (off by default) is the same option on the process
/// with the equity/short-rate correlation set to 0, simulated from the same
/// random numbers and valued by [`AnalyticHestonHullWhiteEngine`] (144
/// Gauss-Laguerre points); with it the value is floored at 0, as in C++.
/// Only the value (and, for pseudo-random numbers, its error estimate) is
/// provided.
///
/// The defaults are C++'s `MakeMCHestonHullWhiteEngine`'s: seed `0`, no
/// antithetic or control variates.
pub struct McHestonHullWhiteEngine<R> {
    process: Arc<HybridHestonHullWhiteProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    antithetic_variate: bool,
    control_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McHestonHullWhiteEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McHestonHullWhiteEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McHestonHullWhiteEngine")
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("antithetic_variate", &self.antithetic_variate)
            .field("control_variate", &self.control_variate)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits> McHestonHullWhiteEngine<R> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that
    /// gives no error estimate.
    pub fn new(
        process: Arc<HybridHestonHullWhiteProcess>,
        time_steps: McTimeSteps,
        accuracy: McAccuracy,
    ) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            process,
            time_steps,
            accuracy,
            seed: 0,
            antithetic_variate: false,
            control_variate: false,
            _rng: PhantomData,
        })
    }

    /// Seeds the generator with `seed` (`0`: C++'s seed generator picks one).
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.seed = seed;
        self
    }

    /// Averages each path with its antithetic one.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.antithetic_variate = antithetic_variate;
        self
    }

    /// Uses the uncorrelated process as a control variate.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: bool) -> Self {
        self.control_variate = control_variate;
        self
    }
}

impl<R> PricingEngine<VanillaOption> for McHestonHullWhiteEngine<R>
where
    R: RngTraits,
    R::Ursg: Send + Sync + 'static,
    R::Ic: Default + InverseCumulative + Send + Sync + 'static,
{
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "only european exercise is supported"
        );
        let process = &self.process;
        let heston = process.heston_process();
        let last_date = exercise.last_date()?;
        if last_date < heston.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let exercise_time = process.time(last_date)?;
        let grid = self.time_steps.grid(exercise_time)?;
        let dimensions = process.factors() * (grid.len() - 1);
        let pricer = HestonHullWhitePathPricer {
            exercise_time,
            payoff: *option.payoff(),
            process: Arc::clone(process),
        };
        let path_generator = MultiPathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess>,
            &grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            false,
        )?;
        let model = MonteCarloModel::new(path_generator, pricer.clone(), self.antithetic_variate);
        let mut model = if self.control_variate {
            let hull_white = process.hull_white_process();
            let control_value = AnalyticHestonHullWhiteEngine::new(
                Arc::new(RwLock::new(HestonModel::new(Arc::clone(heston))?)),
                Arc::new(HullWhite::new(
                    Arc::clone(heston.risk_free_rate()),
                    hull_white.a(),
                    hull_white.sigma(),
                )?),
                144,
            )
            .calculate(option)?
            .value;
            let control_process = Arc::new(HybridHestonHullWhiteProcess::with_discretization(
                Arc::clone(heston),
                Arc::clone(hull_white),
                0.0,
                process.discretization(),
            )?);
            // the same seed: the control paths share the main paths' numbers
            let control_paths = MultiPathGenerator::new(
                control_process as Arc<dyn StochasticProcess>,
                &grid,
                R::make_sequence_generator(dimensions, self.seed)?,
                false,
            )?;
            model.with_control_variate_paths(
                Box::new(pricer),
                control_value,
                Box::new(control_paths),
            )
        } else {
            model
        };
        let mut value = mc_value(&mut model, self.accuracy)?;
        if self.control_variate {
            value = value.max(0.0);
        }
        let error_estimate = if R::ALLOWS_ERROR_ESTIMATE {
            Some(model.sample_accumulator().error_estimate()?)
        } else {
            None
        };
        Ok(OptionResults {
            error_estimate,
            ..OptionResults::from_value(value)
        })
    }
}
