//! Monte Carlo engine for lookback options
//! (`ql/pricingengines/lookback/mclookbackengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, OptionType, Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedTypePayoff,
    ql_require,
};
use rustingale_instruments::{
    ContinuousFixedLookbackOption, ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption, ContinuousPartialFloatingLookbackOption, OptionResults,
    PricingEngine,
};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Date, TimeGrid};

use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};
use crate::vanilla::expired_results;

/// Prices continuous lookback options by Monte Carlo simulation, observing
/// the extremum at the path's nodes (`QuantLib::MCLookbackEngine<I, RNG,
/// S>`, one engine for the four lookback options).
///
/// The extremum is taken over the nodes after today: from the first node for
/// the full lookbacks, from the node closest to the start of the lookback
/// period for a partial fixed-strike one, and up to the node closest to its
/// end for a partial floating-strike one. As in C++, the prior extremum
/// (`minmax`) and the partial floating-strike option's `lambda` are not used:
/// the strike of a floating lookback is the extremum of the path itself.
///
/// Built like [`McEuropeanEngine`](crate::vanilla::McEuropeanEngine): a time
/// grid ([`McTimeSteps`]), an accuracy ([`McAccuracy`]) and the `with_*`
/// options; C++'s `MakeMCLookbackEngine` defaults (seed 0, no Brownian
/// bridge, no antithetic variate).
pub struct McLookbackEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McLookbackEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McLookbackEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McLookbackEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McLookbackEngine<R> {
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

impl<R> McLookbackEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    /// Simulates to `last_date` and prices each path with the extremum
    /// `kind` gives for the grid.
    fn simulate(
        &self,
        last_date: Date,
        kind: impl FnOnce(&TimeGrid) -> Result<Lookback>,
    ) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        if last_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        ql_require!(process.x0() > 0.0, "negative or null underlying given");
        let grid = self.time_steps.grid(process.time(last_date)?)?;
        let lookback = kind(&grid)?;
        let discount = risk_free.discount_time(grid[grid.len() - 1], false)?;
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
        let pricer = LookbackPathPricer { lookback, discount };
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

    /// The fixed-strike payoff, checked as C++'s path pricer does.
    fn fixed_payoff(payoff: &PlainVanillaPayoff) -> Result<PlainVanillaPayoff> {
        ql_require!(payoff.strike() >= 0.0, "strike less than zero not allowed");
        Ok(*payoff)
    }
}

impl<R> PricingEngine<ContinuousFixedLookbackOption> for McLookbackEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousFixedLookbackOption) -> Result<OptionResults> {
        self.simulate(option.exercise().last_date()?, |_| {
            Ok(Lookback::Fixed {
                payoff: Self::fixed_payoff(option.payoff())?,
                start: 0,
            })
        })
    }
}

impl<R> PricingEngine<ContinuousPartialFixedLookbackOption> for McLookbackEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousPartialFixedLookbackOption) -> Result<OptionResults> {
        let start = self.process.time(option.lookback_period_start())?;
        self.simulate(option.exercise().last_date()?, |grid| {
            let start = grid.closest_index(start);
            // C++ takes the extremum of an empty range here
            ql_require!(
                start + 1 < grid.len(),
                "the lookback period must start at a node before expiry"
            );
            Ok(Lookback::Fixed {
                payoff: Self::fixed_payoff(option.payoff())?,
                start,
            })
        })
    }
}

impl<R> PricingEngine<ContinuousFloatingLookbackOption> for McLookbackEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousFloatingLookbackOption) -> Result<OptionResults> {
        self.simulate(option.exercise().last_date()?, |grid| {
            Ok(Lookback::Floating {
                option_type: option.option_type(),
                end: grid.len() - 1,
            })
        })
    }
}

impl<R> PricingEngine<ContinuousPartialFloatingLookbackOption> for McLookbackEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousPartialFloatingLookbackOption) -> Result<OptionResults> {
        let end = self.process.time(option.lookback_period_end())?;
        self.simulate(option.exercise().last_date()?, |grid| {
            let end = grid.closest_index(end);
            // C++ takes the extremum of an empty range here
            ql_require!(
                end > 0,
                "the lookback period must end at a node after today"
            );
            Ok(Lookback::Floating {
                option_type: option.option_type(),
                end,
            })
        })
    }
}

/// What a path pays (C++'s four lookback path pricers).
#[derive(Debug, Clone, Copy)]
enum Lookback {
    /// `payoff` on the path's maximum (call) or minimum (put) over the nodes
    /// after `start` (`LookbackFixedPathPricer` with `start` 0,
    /// `LookbackPartialFixedPathPricer`).
    Fixed {
        payoff: PlainVanillaPayoff,
        start: Size,
    },
    /// The final value against the path's minimum (call) or maximum (put)
    /// over the nodes from the first to `end`
    /// (`LookbackFloatingPathPricer` with `end` the last node,
    /// `LookbackPartialFloatingPathPricer`).
    Floating { option_type: OptionType, end: Size },
}

/// A lookback payoff discounted from expiry.
#[derive(Debug, Clone, Copy)]
struct LookbackPathPricer {
    lookback: Lookback,
    discount: Real,
}

/// The maximum (call) or minimum (put) of `path` over the nodes `range`.
fn extremum(path: &Path, range: std::ops::RangeInclusive<Size>, maximum: bool) -> Real {
    let values = range.map(|i| path.value(i));
    if maximum {
        values.fold(Real::NEG_INFINITY, Real::max)
    } else {
        values.fold(Real::INFINITY, Real::min)
    }
}

impl PathPricer<Path> for LookbackPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let n = path.length();
        ql_require!(n > 1, "the path cannot be empty");
        let value = match self.lookback {
            Lookback::Fixed { payoff, start } => {
                let maximum = payoff.option_type() == OptionType::Call;
                payoff.value(extremum(path, start + 1..=n - 1, maximum))
            }
            Lookback::Floating { option_type, end } => {
                // a call's strike is the minimum, a put's the maximum
                let strike = extremum(path, 1..=end, option_type == OptionType::Put);
                PlainVanillaPayoff::new(option_type, strike).value(path.value(n - 1))
            }
        };
        Ok(value * self.discount)
    }
}
