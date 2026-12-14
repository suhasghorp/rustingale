//! Monte Carlo simulation of correlated Black-Scholes assets, shared by the
//! engines of multi-asset options (the `McSimulation<MultiVariate, RNG, S>`
//! part of `mceuropeanbasketengine.hpp`, `mceverestengine.hpp` and others).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{BigNatural, QlError, Result, Size, Time, ql_require};
use rustingale_instruments::OptionResults;
use rustingale_math::Matrix;
use rustingale_math::randomnumbers::{InverseCumulative, InverseCumulativeRsg, RngTraits};
use rustingale_methods::montecarlo::{
    MonteCarloModel, MultiPath, MultiPathGenerator, PathPricer, PathSource,
};
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_models::processes::{GeneralizedBlackScholesProcess, StochasticProcessArray};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, TimeGrid};

use crate::mc_simulation::{McAccuracy, mc_value};

/// The correlated paths of the assets, with `R`'s numbers.
pub(crate) type MultiAssetPaths<R> =
    MultiPathGenerator<InverseCumulativeRsg<<R as RngTraits>::Ursg, <R as RngTraits>::Ic>>;

/// Correlated Black-Scholes assets and how to simulate them, with the
/// numbers of generator family `R`.
///
/// C++ engines take a `StochasticProcessArray` and require its first process
/// to be a Black-Scholes one; here the processes are Black-Scholes by type
/// and the array is built from them. The defaults are those of C++'s
/// `MakeMC…Engine` builders: seed 0, no Brownian bridge, no antithetic
/// variates.
pub struct MultiAssetSimulation<R> {
    processes: Arc<StochasticProcessArray>,
    /// The first process, whose risk-free curve discounts and whose day
    /// counter gives the times (C++ `processes->process(0)`).
    first: Arc<GeneralizedBlackScholesProcess>,
    accuracy: McAccuracy,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for MultiAssetSimulation<R> {
    fn clone(&self) -> Self {
        Self {
            processes: Arc::clone(&self.processes),
            first: Arc::clone(&self.first),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for MultiAssetSimulation<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiAssetSimulation")
            .field("processes", &self.processes)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits> MultiAssetSimulation<R> {
    /// Simulation of `processes`, correlated by `correlation`, until
    /// `accuracy` is met. The first process discounts and measures times.
    ///
    /// # Errors
    /// Returns an error if no process is given, the correlation matrix does
    /// not match them, or a tolerance is asked of a generator family that
    /// gives no error estimate.
    pub fn new(
        processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
        correlation: &Matrix,
        accuracy: McAccuracy,
    ) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        let first = Arc::clone(
            processes
                .first()
                .ok_or_else(|| QlError::InvalidArgument("no processes given".into()))?,
        );
        let processes = processes
            .into_iter()
            .map(|p| p as Arc<dyn StochasticProcess1D>)
            .collect();
        Ok(Self {
            processes: Arc::new(StochasticProcessArray::new(processes, correlation)?),
            first,
            accuracy,
            seed: 0,
            brownian_bridge: false,
            antithetic_variate: false,
            _rng: PhantomData,
        })
    }
}

impl<R> MultiAssetSimulation<R> {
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

    /// Number of assets.
    pub fn assets(&self) -> Size {
        self.processes.size()
    }

    /// The first asset's risk-free curve, which discounts the payoff.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        self.first.risk_free_rate()
    }

    /// Time to `date` from the curve's reference date, with its day counter.
    ///
    /// # Errors
    /// Returns an error if the first process cannot measure the time.
    pub fn time(&self, date: Date) -> Result<Time> {
        self.first.time(date)
    }
}

impl<R> MultiAssetSimulation<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    /// Mean of `pricer` over correlated paths of all the assets on `grid`,
    /// with an error estimate when the generator gives one.
    ///
    /// # Errors
    /// Returns an error if the paths cannot be generated or priced, or the
    /// tolerance is not met within the maximum number of samples.
    pub fn simulate(
        &self,
        grid: &TimeGrid,
        pricer: impl PathPricer<MultiPath>,
    ) -> Result<OptionResults> {
        self.results(&mut self.model(grid, self.seed, pricer)?)
    }

    /// Shows `samples` paths on `grid` to `visitor`, each followed by its
    /// antithetic one if the simulation uses them. They are the paths
    /// [`simulate`](Self::simulate) prices first, unless the seed is 0.
    ///
    /// # Errors
    /// Returns an error if the paths cannot be generated or the visitor
    /// fails.
    pub fn visit_paths(
        &self,
        grid: &TimeGrid,
        samples: Size,
        mut visitor: impl FnMut(&MultiPath) -> Result<()>,
    ) -> Result<()> {
        let mut paths = self.paths(grid, self.seed)?;
        for _ in 0..samples {
            visitor(&paths.next_sample()?.0)?;
            if self.antithetic_variate {
                visitor(&paths.antithetic_sample()?.0)?;
            }
        }
        Ok(())
    }

    /// Samples of `pricer` on paths drawn from `seed`.
    pub(crate) fn model<PR: PathPricer<MultiPath>>(
        &self,
        grid: &TimeGrid,
        seed: BigNatural,
        pricer: PR,
    ) -> Result<MonteCarloModel<MultiPath, MultiAssetPaths<R>, PR>> {
        Ok(MonteCarloModel::new(
            self.paths(grid, seed)?,
            pricer,
            self.antithetic_variate,
        ))
    }

    /// The assets' paths on `grid`, drawn from `seed`.
    fn paths(&self, grid: &TimeGrid, seed: BigNatural) -> Result<MultiAssetPaths<R>> {
        let generator =
            R::make_sequence_generator(self.processes.factors() * (grid.len() - 1), seed)?;
        MultiPathGenerator::new(
            Arc::clone(&self.processes) as Arc<dyn StochasticProcess>,
            grid,
            generator,
            self.brownian_bridge,
        )
    }

    fn results<PR: PathPricer<MultiPath>>(
        &self,
        model: &mut MonteCarloModel<MultiPath, MultiAssetPaths<R>, PR>,
    ) -> Result<OptionResults> {
        let value = mc_value(model, self.accuracy)?;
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
