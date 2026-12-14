//! Monte Carlo engine for American cash-or-nothing options
//! (`ql/pricingengines/vanilla/mcdigitalengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, CashOrNothingPayoff, OptionType, QlError, Real, Result, StrikedPayoff,
    StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use crate::mc_simulation::{CrossingPath, CrossingPathSource, McAccuracy, McTimeSteps, mc_value};

/// The seed C++'s path pricer gives the uniforms that place the strike
/// crossings.
const CROSSING_SEED: BigNatural = 76;

/// A path with one uniform per step, for the Brownian-bridge maximum (or
/// minimum) within the step.
/// Pays the cash, discounted from the first step whose Brownian bridge
/// crosses the strike, or from expiry (`QuantLib::DigitalPathPricer`).
///
/// Beaglehole, Dybvig and Zhou's correction: the log-price's extreme within a
/// step, given both ends, is drawn from one uniform.
struct DigitalPathPricer {
    payoff: CashOrNothingPayoff,
    payoff_at_expiry: bool,
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl PathPricer<CrossingPath> for DigitalPathPricer {
    fn price(&self, sample: &CrossingPath) -> Result<Real> {
        let CrossingPath { path, uniforms } = sample;
        let uniforms = uniforms.as_deref().unwrap_or_default();
        let n = path.length();
        ql_require!(n > 1, "the path cannot be empty");
        let grid = path.time_grid();
        let risk_free = self.process.risk_free_rate();
        let log_strike = self.payoff.strike().ln();
        let call = self.payoff.option_type() == OptionType::Call;
        let mut log_asset_price = path.value(0).ln();
        for i in 0..n - 1 {
            let x = (path.value(i + 1) / path.value(i)).ln();
            // the volatility at the start of the step
            let vol = self.process.diffusion(grid[i + 1], log_asset_price.exp());
            let dt = grid.dt(i);
            let crossed = if call {
                // the step's maximum
                let spread = (x * x - 2.0 * vol * vol * dt * (1.0 - uniforms[i]).ln()).sqrt();
                let y = log_asset_price + f64::midpoint(x, spread);
                y >= log_strike
            } else {
                // the step's minimum
                let spread = (x * x - 2.0 * vol * vol * dt * uniforms[i].ln()).sqrt();
                let y = log_asset_price + f64::midpoint(x, -spread);
                y <= log_strike
            };
            if crossed {
                // C++ discounts from the end of the step, not the crossing
                let paid_at = if self.payoff_at_expiry {
                    grid[n - 1]
                } else {
                    grid[i + 1]
                };
                return Ok(self.payoff.cash_payoff() * risk_free.discount_time(paid_at, false)?);
            }
            log_asset_price += x;
        }
        Ok(0.0)
    }
}

/// Prices American cash-or-nothing options by Monte Carlo, with a Brownian
/// bridge locating strike crossings within each step
/// (`QuantLib::MCDigitalEngine<RNG, S>`).
///
/// `R` is the random-number family of the paths; the crossings use their own
/// Mersenne twister seeded with 76, as in C++. Sampling stops as
/// [`McAccuracy`] says. The defaults are `MakeMCDigitalEngine`'s: seed `0`, no
/// Brownian bridge, no antithetic variates.
pub struct McDigitalEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McDigitalEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McDigitalEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McDigitalEngine")
            .field("process", &self.process)
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McDigitalEngine<R> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that
    /// gives no error estimate.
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

    /// Seeds the path generator with `seed` (`0`: C++'s seed generator picks
    /// one).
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

impl<R> PricingEngine<VanillaOption> for McDigitalEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let StrikedPayoff::CashOrNothing(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("wrong payoff given".into()));
        };
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::American,
            "wrong exercise given"
        );
        let process = &self.process;
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let grid = self.time_steps.grid(process.time(last_date)?)?;
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
        let source = CrossingPathSource::new(paths, dimensions, Some(CROSSING_SEED))?;
        let pricer = DigitalPathPricer {
            payoff,
            payoff_at_expiry: exercise.payoff_at_expiry(),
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
