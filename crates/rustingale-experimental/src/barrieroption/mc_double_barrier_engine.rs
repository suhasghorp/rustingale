//! Monte Carlo engine for double-barrier options
//! (`ql/experimental/barrieroption/mcdoublebarrierengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, DiscountFactor, Payoff, PlainVanillaPayoff, QlError, Real, Result, StrikedPayoff,
    StrikedTypePayoff, ql_require,
};
use rustingale_engines::{McAccuracy, McTimeSteps, mc_value};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine,
};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

/// Prices European double knock-in and knock-out options by Monte Carlo
/// simulation (`QuantLib::MCDoubleBarrierEngine<RNG, S>`).
///
/// The barriers are checked at the time steps only, not between them: against
/// barriers watched continuously a knock-out comes out too dear and a
/// knock-in too cheap, less so with more steps. A knocked-out option pays its
/// rebate at the step of the hit; a knock-in never knocked in pays it at
/// expiry.
///
/// Built like [`McBarrierEngine`](rustingale_engines::McBarrierEngine): a
/// time grid ([`McTimeSteps`]), an accuracy ([`McAccuracy`]) and the `with_*`
/// options; C++'s `MakeMCDoubleBarrierEngine` defaults.
pub struct McDoubleBarrierEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McDoubleBarrierEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McDoubleBarrierEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McDoubleBarrierEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McDoubleBarrierEngine<R> {
    /// Engine on `time_steps` to `accuracy`, seed 0, no Brownian bridge, no
    /// antithetic variate.
    ///
    /// # Errors
    /// Returns an error if `accuracy` asks for a tolerance and `R` gives no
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

    /// Seeds the path generator with `seed`.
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

impl<R> PricingEngine<DoubleBarrierOption> for McDoubleBarrierEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let last_date = option.exercise().last_date()?;
        if last_date < risk_free.reference_date() {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "this engine handles only european options"
        );
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        ql_require!(payoff.strike() >= 0.0, "strike less than zero not allowed");
        ql_require!(
            option.barrier_lo() > 0.0,
            "low barrier less/equal zero not allowed"
        );
        let knock_in = match option.barrier_type() {
            DoubleBarrierType::KnockIn => true,
            DoubleBarrierType::KnockOut => false,
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki => {
                return Err(QlError::InvalidArgument("unknown barrier type".into()));
            }
        };

        let grid = self.time_steps.grid(process.time(last_date)?)?;
        let discounts = grid
            .iter()
            .map(|&t| risk_free.discount_time(t, false))
            .collect::<Result<Vec<DiscountFactor>>>()?;
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
        let pricer = DoubleBarrierPathPricer {
            knock_in,
            barrier_lo: option.barrier_lo(),
            barrier_hi: option.barrier_hi(),
            rebate: option.rebate(),
            payoff,
            discounts,
        };
        let mut model = MonteCarloModel::new(paths, pricer, self.antithetic_variate);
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

/// C++'s `DoubleBarrierPathPricer`.
struct DoubleBarrierPathPricer {
    knock_in: bool,
    barrier_lo: Real,
    barrier_hi: Real,
    rebate: Real,
    payoff: PlainVanillaPayoff,
    discounts: Vec<DiscountFactor>,
}

impl PathPricer<Path> for DoubleBarrierPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let last = path.length() - 1;
        let hit = (1..=last).find(|&i| {
            let s = path.value(i);
            s <= self.barrier_lo || s >= self.barrier_hi
        });
        Ok(match hit {
            Some(node) if !self.knock_in => self.rebate * self.discounts[node],
            None if self.knock_in => self.rebate * self.discounts[last],
            _ => self.payoff.value(path.value(last)) * self.discounts[last],
        })
    }
}
