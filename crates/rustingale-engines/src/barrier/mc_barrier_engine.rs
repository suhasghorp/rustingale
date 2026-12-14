//! Monte Carlo engine for barrier options
//! (`ql/pricingengines/barrier/mcbarrierengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, DiscountFactor, Payoff, PlainVanillaPayoff, QlError, Real, Result, StrikedPayoff,
    StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{BarrierOption, BarrierType, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use crate::mc_simulation::{CrossingPath, CrossingPathSource, McAccuracy, McTimeSteps, mc_value};
use crate::vanilla::expired_results;

/// C++'s seed for the uniforms placing each step's extreme.
const CROSSING_SEED: BigNatural = 5;

/// Prices barrier options by Monte Carlo simulation
/// (`QuantLib::MCBarrierEngine<RNG, S>`).
///
/// Only the option's last exercise date is used. By default each path is
/// checked against the barrier between its nodes too: the step's extreme
/// is drawn from its conditional distribution given the step's ends (a
/// Brownian bridge), using uniforms from a Mersenne twister seeded with 5
/// at each pricing, as C++ does. Biased, only the nodes are checked. A
/// knocked-out option pays its rebate at the node after the hit; a knock-in
/// never knocked pays it at expiry.
///
/// Built like [`McEuropeanEngine`](crate::vanilla::McEuropeanEngine): a time
/// grid ([`McTimeSteps`]), an accuracy ([`McAccuracy`]) and the `with_*`
/// options; C++'s `MakeMCBarrierEngine` defaults.
pub struct McBarrierEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    biased: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McBarrierEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McBarrierEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McBarrierEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .field("biased", &self.biased)
            .finish()
    }
}

impl<R: RngTraits> McBarrierEngine<R> {
    /// Engine on `time_steps` to `accuracy`, seed 0, no Brownian bridge, no
    /// antithetic variate, unbiased.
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
            biased: false,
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

    /// Checks the barrier at the path's nodes only (C++ `withBias`).
    #[must_use]
    pub const fn with_bias(mut self, biased: bool) -> Self {
        self.biased = biased;
        self
    }
}

impl<R> PricingEngine<BarrierOption> for McBarrierEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let last_date = option.exercise().last_date()?;
        if last_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        ql_require!(payoff.strike() >= 0.0, "strike less than zero not allowed");
        ql_require!(
            option.barrier() > 0.0,
            "barrier less/equal zero not allowed"
        );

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
        let source =
            CrossingPathSource::new(paths, dimensions, (!self.biased).then_some(CROSSING_SEED))?;
        let pricer = BarrierPathPricer {
            barrier_type: option.barrier_type(),
            barrier: option.barrier(),
            rebate: option.rebate(),
            payoff,
            discounts,
            process: Arc::clone(process),
        };
        let mut model = MonteCarloModel::new(source, pricer, self.antithetic_variate);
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

/// C++'s `BarrierPathPricer` (with crossing uniforms) and
/// `BiasedBarrierPathPricer` (without).
struct BarrierPathPricer {
    barrier_type: BarrierType,
    barrier: Real,
    rebate: Real,
    payoff: PlainVanillaPayoff,
    discounts: Vec<DiscountFactor>,
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl BarrierPathPricer {
    /// Whether step `i` reaches the barrier: its end node, or with
    /// `uniforms` its extreme drawn given both ends, with the volatility at
    /// the step's start.
    fn step_hits(&self, sample: &CrossingPath, i: usize) -> bool {
        let path = &sample.path;
        let (start, end) = (path.value(i), path.value(i + 1));
        let down = self.barrier_type.is_down();
        let Some(uniforms) = &sample.uniforms else {
            return if down {
                end <= self.barrier
            } else {
                end >= self.barrier
            };
        };
        let grid = path.time_grid();
        let vol = self.process.diffusion(grid[i], start);
        let dt = grid.dt(i);
        let x = (end / start).ln();
        if down {
            // the step's minimum
            let spread = (x * x - 2.0 * vol * vol * dt * uniforms[i].ln()).sqrt();
            let y = f64::midpoint(x, -spread);
            start * y.exp() <= self.barrier
        } else {
            // the step's maximum
            let spread = (x * x - 2.0 * vol * vol * dt * (1.0 - uniforms[i]).ln()).sqrt();
            let y = f64::midpoint(x, spread);
            start * y.exp() >= self.barrier
        }
    }
}

impl PathPricer<CrossingPath> for BarrierPathPricer {
    fn price(&self, sample: &CrossingPath) -> Result<Real> {
        let n = sample.path.length();
        ql_require!(n > 1, "the path cannot be empty");
        let knock_node = (0..n - 1)
            .find(|&i| self.step_hits(sample, i))
            .map(|i| i + 1);
        let knock_in = self.barrier_type.is_knock_in();
        let maturity_discount = self.discounts[n - 1];
        Ok(match knock_node {
            // knocked in, or never knocked out
            Some(_) if knock_in => self.payoff.value(sample.path.value(n - 1)) * maturity_discount,
            None if !knock_in => self.payoff.value(sample.path.value(n - 1)) * maturity_discount,
            None => self.rebate * maturity_discount,
            Some(node) => self.rebate * self.discounts[node],
        })
    }
}
