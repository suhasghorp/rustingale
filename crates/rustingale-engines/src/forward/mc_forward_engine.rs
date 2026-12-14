//! Monte Carlo engines for forward-start European options
//! (`ql/pricingengines/forward/mcforwardvanillaengine.hpp`,
//! `mcforwardeuropeanbsengine.{hpp,cpp}`, `mcforwardeuropeanhestonengine.{hpp,cpp}`).

use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, RwLock};

use rustingale_core::{
    BigNatural, OptionType, Payoff, PlainVanillaPayoff, QlError, Real, Result, Size, Time,
    ql_require,
};
use rustingale_instruments::{ForwardVanillaOption, OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{
    MonteCarloModel, MultiPath, MultiPathGenerator, Path, PathGenerator, PathPricer,
};
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_time::{ExerciseType, TimeGrid};

use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};
use crate::vanilla::AnalyticHestonEngine;

/// Payoff struck at `moneyness` times the level on the reset index, discounted
/// from the end of the path (`QuantLib::ForwardEuropeanBSPathPricer` and
/// `ForwardEuropeanHestonPathPricer`; the Heston one reads the first asset).
#[derive(Debug, Clone, Copy)]
struct ForwardEuropeanPathPricer {
    option_type: OptionType,
    moneyness: Real,
    reset_index: Size,
    discount: Real,
}

impl ForwardEuropeanPathPricer {
    fn new(
        option_type: OptionType,
        moneyness: Real,
        reset_index: Size,
        discount: Real,
    ) -> Result<Self> {
        ql_require!(moneyness >= 0.0, "moneyness less than zero not allowed");
        Ok(Self {
            option_type,
            moneyness,
            reset_index,
            discount,
        })
    }

    fn price_path(&self, path: &Path) -> Result<Real> {
        ql_require!(path.length() > 1, "the path cannot be empty");
        let last = path
            .back()
            .ok_or_else(|| QlError::InvalidArgument("the path cannot be empty".into()))?;
        let strike = path[self.reset_index] * self.moneyness;
        Ok(PlainVanillaPayoff::new(self.option_type, strike).value(last) * self.discount)
    }
}

impl PathPricer<Path> for ForwardEuropeanPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        self.price_path(path)
    }
}

impl PathPricer<MultiPath> for ForwardEuropeanPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        self.price_path(&multi_path[0])
    }
}

/// Grid through the reset and the maturity (`MCForwardVanillaEngine::timeGrid`):
/// `Total(n)` gives `n` steps in all, `PerYear(n)` gives `n × maturity` steps.
fn forward_time_grid(
    time_steps: McTimeSteps,
    reset_time: Time,
    maturity: Time,
) -> Result<TimeGrid> {
    let steps = match time_steps {
        McTimeSteps::Total(steps) => {
            ql_require!(steps > 0, "timeSteps must be positive, {steps} not allowed");
            steps
        }
        McTimeSteps::PerYear(per_year) => {
            ql_require!(
                per_year > 0,
                "timeStepsPerYear must be positive, {per_year} not allowed"
            );
            (per_year as Real * maturity) as Size
        }
    };
    TimeGrid::from_mandatory_times_with_steps([reset_time, maturity], steps)
}

/// The European exercise date and the option's checks.
fn exercise_date(option: &ForwardVanillaOption) -> Result<rustingale_time::Date> {
    let exercise = option.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::European,
        "wrong exercise given"
    );
    exercise.last_date()
}

/// Shared settings of the forward Monte Carlo engines (C++
/// `MCForwardVanillaEngine` and its `Make…` builders; the defaults are
/// theirs: seed `0`, no antithetic variates).
#[derive(Debug, Clone, Copy)]
struct McSettings {
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    antithetic_variate: bool,
}

impl McSettings {
    fn new<R: RngTraits>(time_steps: McTimeSteps, accuracy: McAccuracy) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            time_steps,
            accuracy,
            seed: 0,
            antithetic_variate: false,
        })
    }
}

/// Runs `model` and collects the value and, for pseudo-random numbers, its
/// error estimate (`MCForwardVanillaEngine::calculate`).
fn mc_results<R: RngTraits, P, G, PR>(
    model: &mut MonteCarloModel<P, G, PR>,
    accuracy: McAccuracy,
) -> Result<OptionResults>
where
    G: rustingale_methods::montecarlo::PathSource<P>,
    PR: PathPricer<P>,
{
    let value = mc_value(model, accuracy)?;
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

/// Prices forward-start European options by Monte Carlo simulation of the
/// Black-Scholes process (`QuantLib::MCForwardEuropeanBSEngine<RNG, S>`).
///
/// Each path runs through the reset date; the strike is the moneyness times
/// the path's level there. Only the value (and, for pseudo-random numbers, its
/// error estimate) is provided.
pub struct McForwardEuropeanBsEngine<R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    settings: McSettings,
    brownian_bridge: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McForwardEuropeanBsEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> fmt::Debug for McForwardEuropeanBsEngine<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McForwardEuropeanBsEngine")
            .field("process", &self.process)
            .field("settings", &self.settings)
            .field("brownian_bridge", &self.brownian_bridge)
            .finish()
    }
}

impl<R: RngTraits> McForwardEuropeanBsEngine<R> {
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
        Ok(Self {
            process,
            settings: McSettings::new::<R>(time_steps, accuracy)?,
            brownian_bridge: false,
            _rng: PhantomData,
        })
    }

    /// Seeds the generator with `seed` (`0`: C++'s seed generator picks one).
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.settings.seed = seed;
        self
    }

    /// Averages each path with its antithetic one.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.settings.antithetic_variate = antithetic_variate;
        self
    }

    /// Builds the paths with a Brownian bridge.
    #[must_use]
    pub const fn with_brownian_bridge(mut self, brownian_bridge: bool) -> Self {
        self.brownian_bridge = brownian_bridge;
        self
    }
}

impl<R> PricingEngine<ForwardVanillaOption> for McForwardEuropeanBsEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ForwardVanillaOption) -> Result<OptionResults> {
        let process = &self.process;
        let settings = self.settings;
        let maturity_date = exercise_date(option)?;
        let reset_time = process.time(option.reset_date())?;
        let maturity = process.time(maturity_date)?;
        let grid = forward_time_grid(settings.time_steps, reset_time, maturity)?;
        let reset_index = grid.closest_index(reset_time);
        let discount = process
            .risk_free_rate()
            .discount_time(grid[grid.len() - 1], false)?;
        let pricer = ForwardEuropeanPathPricer::new(
            option.option_type(),
            option.moneyness(),
            reset_index,
            discount,
        )?;

        // a 1-D process has one factor
        let generator = R::make_sequence_generator(grid.len() - 1, settings.seed)?;
        let path_generator = PathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess1D>,
            grid,
            generator,
            self.brownian_bridge,
        )?;
        let mut model = MonteCarloModel::new(path_generator, pricer, settings.antithetic_variate);
        mc_results::<R, _, _, _>(&mut model, settings.accuracy)
    }
}

/// Prices forward-start European options by Monte Carlo simulation of the
/// Heston process (`QuantLib::MCForwardEuropeanHestonEngine<RNG, S, P>`).
///
/// With a control variate, each path also prices the vanilla option struck
/// at the moneyness times today's spot, whose analytic Heston value
/// ([`AnalyticHestonEngine`], C++'s defaults) is known; that works well when
/// the reset is close. Only the value (and, for pseudo-random numbers, its
/// error estimate) is provided.
pub struct McForwardEuropeanHestonEngine<R> {
    process: Arc<HestonProcess>,
    settings: McSettings,
    control_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McForwardEuropeanHestonEngine<R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R> fmt::Debug for McForwardEuropeanHestonEngine<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McForwardEuropeanHestonEngine")
            .field("settings", &self.settings)
            .field("control_variate", &self.control_variate)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits> McForwardEuropeanHestonEngine<R> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that
    /// gives no error estimate.
    pub fn new(
        process: Arc<HestonProcess>,
        time_steps: McTimeSteps,
        accuracy: McAccuracy,
    ) -> Result<Self> {
        Ok(Self {
            process,
            settings: McSettings::new::<R>(time_steps, accuracy)?,
            control_variate: false,
            _rng: PhantomData,
        })
    }

    /// Seeds the generator with `seed` (`0`: C++'s seed generator picks one).
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.settings.seed = seed;
        self
    }

    /// Averages each path with its antithetic one.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.settings.antithetic_variate = antithetic_variate;
        self
    }

    /// Uses the vanilla option from today as a control variate.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: bool) -> Self {
        self.control_variate = control_variate;
        self
    }
}

impl<R> PricingEngine<ForwardVanillaOption> for McForwardEuropeanHestonEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &ForwardVanillaOption) -> Result<OptionResults> {
        let process = &self.process;
        let settings = self.settings;
        let maturity_date = exercise_date(option)?;
        let reset_time = process.time(option.reset_date())?;
        let maturity = process.time(maturity_date)?;
        let grid = forward_time_grid(settings.time_steps, reset_time, maturity)?;
        let reset_index = grid.closest_index(reset_time);
        let discount = process
            .risk_free_rate()
            .discount_time(grid[grid.len() - 1], false)?;
        let pricer = ForwardEuropeanPathPricer::new(
            option.option_type(),
            option.moneyness(),
            reset_index,
            discount,
        )?;

        let generator =
            R::make_sequence_generator(process.factors() * (grid.len() - 1), settings.seed)?;
        let path_generator = MultiPathGenerator::new(
            Arc::clone(process) as Arc<dyn StochasticProcess>,
            &grid,
            generator,
            false,
        )?;
        let model = MonteCarloModel::new(path_generator, pricer, settings.antithetic_variate);
        let mut model = if self.control_variate {
            // the vanilla option from today: the path pricer struck at the
            // first level, valued analytically
            let control_pricer = ForwardEuropeanPathPricer {
                reset_index: 0,
                ..pricer
            };
            let strike = option.moneyness() * process.s0().value()?;
            let control_option = VanillaOption::new(
                PlainVanillaPayoff::new(option.option_type(), strike),
                option.exercise().clone(),
            );
            let model_for_cv = Arc::new(RwLock::new(HestonModel::new(Arc::clone(process))?));
            let control_value = AnalyticHestonEngine::new(model_for_cv)
                .calculate(&control_option)?
                .value;
            model.with_control_variate(Box::new(control_pricer), control_value)
        } else {
            model
        };
        mc_results::<R, _, _, _>(&mut model, settings.accuracy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_holds_the_reset_time() {
        let grid = forward_time_grid(McTimeSteps::Total(10), 0.5, 1.0).unwrap();
        assert!(grid.iter().any(|&t| (t - 0.5).abs() < 1e-14));
        assert_eq!(grid.len() - 1, 10);
        assert!(forward_time_grid(McTimeSteps::Total(0), 0.5, 1.0).is_err());
    }

    #[test]
    fn negative_moneyness_rejected() {
        assert!(ForwardEuropeanPathPricer::new(OptionType::Call, -1.0, 0, 1.0).is_err());
    }
}
