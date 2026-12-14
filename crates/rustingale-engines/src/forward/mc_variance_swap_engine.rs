//! Monte Carlo engine for variance swaps
//! (`ql/pricingengines/forward/mcvarianceswapengine.hpp`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{BigNatural, Real, Result, ql_require};
use rustingale_instruments::{PricingEngine, VarianceSwap, VarianceSwapResults};
use rustingale_math::integrals::{Integrator, SegmentIntegral};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};

/// Prices variance swaps by Monte Carlo simulation of the integrated local
/// variance (`QuantLib::MCVarianceSwapEngine<RNG, S>`).
///
/// Each path's variance is the time average of the squared diffusion along
/// it, integrated by the segment rule on the path's steps; the diffusion
/// is taken at the node starting each step. Built like
/// [`McLookbackEngine`](crate::McLookbackEngine), with C++'s
/// `MakeMCVarianceSwapEngine` defaults (seed 0, no Brownian bridge, no
/// antithetic variate). The error estimate is the value's. A swap maturing
/// on or before the risk-free curve's reference date is expired: worth
/// nothing, with no variance.
pub struct McVarianceSwapEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McVarianceSwapEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McVarianceSwapEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McVarianceSwapEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McVarianceSwapEngine<R> {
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

impl<R> PricingEngine<VarianceSwap> for McVarianceSwapEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = VarianceSwapResults;

    fn calculate(&self, swap: &VarianceSwap) -> Result<VarianceSwapResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = swap.maturity_date();
        if maturity <= risk_free.reference_date() {
            return Ok(VarianceSwapResults::default());
        }
        let grid = self.time_steps.grid(process.time(maturity)?)?;
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
        let pricer = VariancePathPricer {
            process: Arc::clone(process),
        };
        let mut model = MonteCarloModel::new(paths, pricer, self.antithetic_variate);
        let variance = mc_value(&mut model, self.accuracy)?;
        let multiplier =
            swap.position().sign() * risk_free.discount(maturity, false)? * swap.notional();
        let error_estimate = if R::ALLOWS_ERROR_ESTIMATE {
            Some(multiplier * model.sample_accumulator().error_estimate()?)
        } else {
            None
        };
        Ok(VarianceSwapResults {
            value: multiplier * (variance - swap.strike()),
            error_estimate,
            variance: Some(variance),
            option_weights: Vec::new(),
        })
    }
}

/// A path's realized variance: the time average of its squared diffusion
/// (`QuantLib::VariancePathPricer`).
struct VariancePathPricer {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl PathPricer<Path> for VariancePathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        ql_require!(!path.is_empty(), "the path cannot be empty");
        let n = path.length();
        let (t0, t) = (path.time(0), path.time(n - 1));
        let dt = path.time(1) - path.time(0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a step count, as C++ truncates it"
        )]
        let steps = (t / dt) as usize;
        let integrand = |time: Real| {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the step containing `time`, as C++ truncates it"
            )]
            let i = ((time / dt) as usize).min(n - 1);
            let sigma = self.process.diffusion(time, path.value(i));
            sigma * sigma
        };
        Ok(SegmentIntegral::new(steps)?.integrate(&integrand, t0, t)? / t)
    }
}
