//! Monte Carlo engine for performance options
//! (`ql/pricingengines/cliquet/mcperformanceengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, DiscountFactor, Payoff, PlainVanillaPayoff, Real, Result, StrikedTypePayoff,
    ql_require,
};
use rustingale_instruments::{CliquetOption, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::TimeGrid;

use crate::mc_simulation::{McAccuracy, mc_value};
use crate::vanilla::expired_results;

/// Prices performance options by Monte Carlo simulation
/// (`QuantLib::MCPerformanceEngine<RNG, S>`).
///
/// The paths are sampled on today, the reset dates and the exercise date;
/// each period from a reset date to the next pays the moneyness payoff on
/// the ratio of its final to its starting value, discounted from its end.
/// As in [`AnalyticPerformanceEngine`](super::AnalyticPerformanceEngine),
/// the time from today to the first reset date is not a period.
///
/// Built like [`McLookbackEngine`](crate::McLookbackEngine), with C++'s
/// `MakeMCPerformanceEngine` defaults (seed 0, no Brownian bridge, no
/// antithetic variate). An option whose exercise date is before the
/// risk-free curve's reference date is expired and worth nothing.
pub struct McPerformanceEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McPerformanceEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McPerformanceEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McPerformanceEngine")
            .field("process", &self.process)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish()
    }
}

impl<R: RngTraits> McPerformanceEngine<R> {
    /// Engine to `accuracy`, seed 0, no Brownian bridge, no antithetic
    /// variate.
    ///
    /// # Errors
    /// Returns an error if `accuracy` asks for a tolerance and `R` gives no
    /// error estimate.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>, accuracy: McAccuracy) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            process,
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

impl<R> PricingEngine<CliquetOption> for McPerformanceEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &CliquetOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = option.exercise().last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let dates: Vec<_> = option
            .reset_dates()
            .iter()
            .copied()
            .chain(std::iter::once(maturity))
            .collect();
        let grid = TimeGrid::from_mandatory_times(
            dates
                .iter()
                .map(|&date| process.time(date))
                .collect::<Result<Vec<_>>>()?,
        )?;
        let discounts = dates
            .iter()
            .map(|&date| risk_free.discount(date, false))
            .collect::<Result<Vec<_>>>()?;
        let payoff = option.payoff();
        let pricer = PerformancePathPricer {
            payoff: PlainVanillaPayoff::new(payoff.option_type(), payoff.strike()),
            discounts,
        };
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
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

/// The sum of the periods' discounted payoffs on the path's returns
/// (`QuantLib::PerformanceOptionPathPricer`).
#[derive(Debug, Clone)]
struct PerformancePathPricer {
    /// The moneyness payoff on a period's return.
    payoff: PlainVanillaPayoff,
    /// The discounts to the reset dates and the exercise date.
    discounts: Vec<DiscountFactor>,
}

impl PathPricer<Path> for PerformancePathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let n = path.length();
        // the path starts today: a reset date today leaves it a node short
        ql_require!(n == self.discounts.len() + 1, "discounts/options mismatch");
        Ok((2..n)
            .map(|i| self.discounts[i - 1] * self.payoff.value(path.value(i) / path.value(i - 1)))
            .sum())
    }
}
