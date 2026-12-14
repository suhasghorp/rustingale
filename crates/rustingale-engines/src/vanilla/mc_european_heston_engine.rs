//! Monte Carlo engines for European options with stochastic volatility
//! (`ql/pricingengines/vanilla/mceuropeanhestonengine.hpp` and
//! `mceuropeangjrgarchengine.hpp`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, Payoff, PlainVanillaPayoff, QlError, Real, Result, StrikedPayoff, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, MultiPath, MultiPathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::processes::{
    BatesProcess, GjrGarchProcess, HestonProcess, HestonSLVProcess,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};

/// A process whose first component is an equity with a risk-free curve:
/// what C++ asks of the `P` in `MCEuropeanHestonEngine<RNG, S, P>`.
pub trait StochasticVolatilityProcess: StochasticProcess {
    /// The curve that discounts the payoff.
    fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure>;
}

macro_rules! stochastic_volatility_process {
    ($($process:ty),*) => {$(
        impl StochasticVolatilityProcess for $process {
            fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
                self.risk_free_rate()
            }
        }
    )*};
}

stochastic_volatility_process!(HestonProcess, BatesProcess, GjrGarchProcess);

impl StochasticVolatilityProcess for HestonSLVProcess {
    fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        self.heston_process().risk_free_rate()
    }
}

/// The discounted payoff at the end of the first asset's path
/// (`QuantLib::EuropeanHestonPathPricer`).
#[derive(Debug, Clone, Copy)]
struct EuropeanHestonPathPricer {
    payoff: PlainVanillaPayoff,
    discount: Real,
}

impl PathPricer<MultiPath> for EuropeanHestonPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        let last = multi_path[0]
            .back()
            .ok_or_else(|| QlError::InvalidArgument("the path cannot be empty".into()))?;
        Ok(self.payoff.value(last) * self.discount)
    }
}

/// Prices European options by Monte Carlo simulation of a Heston-like
/// process (`QuantLib::MCEuropeanHestonEngine<RNG, S, P>`).
///
/// `R` is the random-number family, as in [`McEuropeanEngine`]. Only the
/// value and, for pseudo-random numbers, its error estimate are provided.
/// The defaults are C++'s `MakeMCEuropeanHestonEngine`'s: seed 0 and no
/// antithetic variates.
///
/// [`McEuropeanEngine`]: super::McEuropeanEngine
pub struct McEuropeanHestonEngine<R, P = HestonProcess> {
    process: Arc<P>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

/// Prices European options by Monte Carlo simulation of a GJR-GARCH process
/// (`QuantLib::MCEuropeanGJRGARCHEngine`).
pub type McEuropeanGjrGarchEngine<R> = McEuropeanHestonEngine<R, GjrGarchProcess>;

impl<R, P> Clone for McEuropeanHestonEngine<R, P> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R, P> std::fmt::Debug for McEuropeanHestonEngine<R, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McEuropeanHestonEngine")
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits, P: StochasticVolatilityProcess> McEuropeanHestonEngine<R, P> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that
    /// gives no error estimate.
    pub fn new(process: Arc<P>, time_steps: McTimeSteps, accuracy: McAccuracy) -> Result<Self> {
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
}

impl<R, P> PricingEngine<VanillaOption> for McEuropeanHestonEngine<R, P>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
    P: StochasticVolatilityProcess + 'static,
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
        let risk_free_rate = StochasticVolatilityProcess::risk_free_rate(process.as_ref());
        let last_date = exercise.last_date()?;
        if last_date < risk_free_rate.reference_date() {
            return Ok(expired_results());
        }
        let maturity = process.time(last_date)?;
        let grid = self.time_steps.grid(maturity)?;
        let path_pricer = EuropeanHestonPathPricer {
            payoff,
            discount: risk_free_rate.discount_time(maturity, false)?,
        };
        let numbers = R::make_sequence_generator(process.factors() * (grid.len() - 1), self.seed)?;
        let paths = MultiPathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess>,
            &grid,
            numbers,
            false,
        )?;
        let mut model = MonteCarloModel::new(paths, path_pricer, self.antithetic_variate);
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
