//! Monte Carlo engine for European options
//! (`ql/pricingengines/vanilla/mceuropeanengine.hpp`, `mcvanillaengine.hpp`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, Payoff, PlainVanillaPayoff, QlError, Real, Result, StrikedPayoff, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};

/// Discounted payoff at the end of a path (`QuantLib::EuropeanPathPricer`).
#[derive(Debug, Clone, Copy)]
struct EuropeanPathPricer {
    payoff: PlainVanillaPayoff,
    discount: Real,
}

impl PathPricer<Path> for EuropeanPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let last = path
            .back()
            .ok_or_else(|| QlError::InvalidArgument("the path cannot be empty".into()))?;
        Ok(self.payoff.value(last) * self.discount)
    }
}

/// Prices European options by Monte Carlo simulation of the Black-Scholes process
/// (`QuantLib::MCEuropeanEngine<RNG, S>`).
///
/// `R` is the random-number family: [`PseudoRandom`] (Mersenne twister, gives an
/// error estimate) or [`LowDiscrepancy`] (Sobol, no error estimate). Each path
/// evolves the process over [`McTimeSteps`] and prices the discounted payoff at
/// the end; sampling stops as [`McAccuracy`] says. Only the value (and, for
/// pseudo-random numbers, its error estimate) is provided.
///
/// The defaults are C++'s `MakeMCEuropeanEngine`'s: seed `0`, no Brownian bridge,
/// no antithetic variates.
///
/// [`PseudoRandom`]: rustingale_math::randomnumbers::PseudoRandom
/// [`LowDiscrepancy`]: rustingale_math::randomnumbers::LowDiscrepancy
pub struct McEuropeanEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McEuropeanEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McEuropeanEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McEuropeanEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McEuropeanEngine<R> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that gives no
    /// error estimate.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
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
            brownian_bridge: false,
            antithetic_variate: false,
            _rng: PhantomData,
        })
    }

    /// Seeds the generator with `seed` (`0`: C++'s seed generator picks one).
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.seed = seed;
        self
    }

    /// Builds the paths with a Brownian bridge.
    #[must_use]
    pub const fn with_brownian_bridge(mut self, brownian_bridge: bool) -> Self {
        self.brownian_bridge = brownian_bridge;
        self
    }

    /// Averages each path with its antithetic one.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.antithetic_variate = antithetic_variate;
        self
    }
}

impl<R> PricingEngine<VanillaOption> for McEuropeanEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let process = &self.process;
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let maturity = process.time(last_date)?;
        let grid = self.time_steps.grid(maturity)?;
        // a 1-D process has one factor
        let dimensions = grid.len() - 1;
        let generator = R::make_sequence_generator(dimensions, self.seed)?;
        let discount = process.risk_free_rate().discount_time(maturity, false)?;
        let path_generator = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            generator,
            self.brownian_bridge,
        )?;
        let mut model = MonteCarloModel::new(
            path_generator,
            EuropeanPathPricer { payoff, discount },
            self.antithetic_variate,
        );
        let value = mc_value(&mut model, self.accuracy)?;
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
