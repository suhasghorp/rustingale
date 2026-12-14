//! Monte Carlo engines for discrete-averaging Asian options on a
//! Black-Scholes process (`ql/pricingengines/asian/mcdiscreteasianenginebase.hpp`,
//! `mc_discr_arith_av_price.{hpp,cpp}`, `mc_discr_geom_av_price.{hpp,cpp}`
//! and `mc_discr_arith_av_strike.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, OptionType, Payoff, PlainVanillaPayoff, QlError, Real, Result, Size, StrikedPayoff,
    StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveraging, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{
    MonteCarloModel, Path, PathGenerator, PathPricer, PathSource,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Date, ExerciseType, TimeGrid};

use super::AnalyticDiscreteGeometricAveragePriceAsianEngine;
use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};
use crate::vanilla::expired_results;

/// The settings the Monte Carlo Asian engines share (C++
/// `MCDiscreteAveragingAsianEngineBase` and its `Make...` builders), on a
/// process of type `P`.
pub(super) struct McAsianSettings<P, R> {
    pub(super) process: Arc<P>,
    pub(super) accuracy: McAccuracy,
    pub(super) seed: BigNatural,
    pub(super) brownian_bridge: bool,
    pub(super) antithetic_variate: bool,
    /// Steps beyond the fixings (Heston engines only).
    pub(super) time_steps: Option<McTimeSteps>,
    _rng: PhantomData<fn() -> R>,
}

impl<P, R> Clone for McAsianSettings<P, R> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<P, R> std::fmt::Debug for McAsianSettings<P, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McAsianSettings")
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .field("time_steps", &self.time_steps)
            .finish_non_exhaustive()
    }
}

impl<P, R: RngTraits> McAsianSettings<P, R> {
    /// Settings with C++'s builder defaults: seed 0, no antithetic variate,
    /// no extra steps, and `brownian_bridge`.
    pub(super) fn new(
        process: Arc<P>,
        accuracy: McAccuracy,
        brownian_bridge: bool,
    ) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            process,
            accuracy,
            seed: 0,
            brownian_bridge,
            antithetic_variate: false,
            time_steps: None,
            _rng: PhantomData,
        })
    }
}

/// The builder methods the Monte Carlo Asian engines share, on a `$process`
/// with `$bridge` as the Brownian bridge default.
macro_rules! mc_asian_builder {
    ($engine:ident, $process:ty, $bridge:literal, $defaults:literal) => {
        impl<R: RngTraits> $engine<R> {
            #[doc = concat!("Engine to `accuracy` with C++'s builder defaults: ", $defaults, ".")]
            ///
            /// # Errors
            /// Returns an error if `accuracy` asks for a tolerance and `R`
            /// gives no error estimate.
            pub fn new(process: Arc<$process>, accuracy: McAccuracy) -> Result<Self> {
                Ok(Self::from_settings(
                    $crate::asian::mc_discrete::McAsianSettings::new(process, accuracy, $bridge)?,
                ))
            }

            /// Seeds the path generator with `seed`.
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
        }
    };
}

pub(super) use mc_asian_builder;

/// `with_brownian_bridge` for the Black-Scholes engines.
macro_rules! brownian_bridge_builder {
    ($engine:ident) => {
        impl<R> $engine<R> {
            /// Builds the paths with a Brownian bridge (the default) or not.
            #[must_use]
            pub const fn with_brownian_bridge(mut self, brownian_bridge: bool) -> Self {
                self.settings.brownian_bridge = brownian_bridge;
                self
            }
        }
    };
}

/// Black-Scholes engine defaults.
macro_rules! black_scholes_builder {
    ($engine:ident) => {
        mc_asian_builder!(
            $engine,
            GeneralizedBlackScholesProcess,
            true,
            "seed 0, a Brownian bridge, no antithetic variate"
        );
        brownian_bridge_builder!($engine);
    };
}

/// Prices arithmetic average-price Asian options by Monte Carlo, optionally
/// with the geometric average-price option as control variate
/// (`QuantLib::MCDiscreteArithmeticAPEngine<RNG, S>`, built as
/// `MakeMCDiscreteArithmeticAPEngine` does).
///
/// The paths run over the fixing times still to come; past fixings enter
/// through the option's running sum. With the control variate, each path's
/// payoff is corrected by the geometric option's error against
/// [`AnalyticDiscreteGeometricAveragePriceAsianEngine`], and a negative mean
/// is floored at zero, as in C++.
#[derive(Clone, Debug)]
pub struct McDiscreteArithmeticAPEngine<R> {
    settings: McAsianSettings<GeneralizedBlackScholesProcess, R>,
    control_variate: bool,
}

black_scholes_builder!(McDiscreteArithmeticAPEngine);

impl<R> McDiscreteArithmeticAPEngine<R> {
    const fn from_settings(settings: McAsianSettings<GeneralizedBlackScholesProcess, R>) -> Self {
        Self {
            settings,
            control_variate: false,
        }
    }

    /// Uses the geometric average-price option as control variate.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: bool) -> Self {
        self.control_variate = control_variate;
        self
    }
}

/// Prices geometric average-price Asian options by Monte Carlo
/// (`QuantLib::MCDiscreteGeometricAPEngine<RNG, S>`, built as
/// `MakeMCDiscreteGeometricAPEngine` does).
///
/// C++'s builder also offers a control variate, but the engine provides no
/// control path pricer, so asking for one fails; it is not offered here.
#[derive(Clone, Debug)]
pub struct McDiscreteGeometricAPEngine<R> {
    settings: McAsianSettings<GeneralizedBlackScholesProcess, R>,
}

black_scholes_builder!(McDiscreteGeometricAPEngine);

impl<R> McDiscreteGeometricAPEngine<R> {
    const fn from_settings(settings: McAsianSettings<GeneralizedBlackScholesProcess, R>) -> Self {
        Self { settings }
    }
}

/// Prices arithmetic average-strike Asian options by Monte Carlo
/// (`QuantLib::MCDiscreteArithmeticASEngine<RNG, S>`, built as
/// `MakeMCDiscreteArithmeticASEngine` does).
///
/// The option pays the underlying at exercise against the average of the
/// fixings. If exercise falls after the last fixing, the paths run on to it
/// and the extra node is left out of the average.
#[derive(Clone, Debug)]
pub struct McDiscreteArithmeticASEngine<R> {
    settings: McAsianSettings<GeneralizedBlackScholesProcess, R>,
}

black_scholes_builder!(McDiscreteArithmeticASEngine);

impl<R> McDiscreteArithmeticASEngine<R> {
    const fn from_settings(settings: McAsianSettings<GeneralizedBlackScholesProcess, R>) -> Self {
        Self { settings }
    }
}

/// What the engines check before simulating, and what they need from the
/// option: its averaging on the reference date, its payoff and its exercise
/// date. `None` when the option has expired.
pub(super) fn checked_option(
    reference_date: Date,
    option: &DiscreteAveragingAsianOption,
    average_type: AverageType,
) -> Result<Option<(DiscreteAveraging, PlainVanillaPayoff, Date)>> {
    let ex_date = option.exercise().last_date()?;
    if ex_date < reference_date {
        return Ok(None);
    }
    ql_require!(
        option.average_type() == average_type,
        "must be {average_type} Average::Type"
    );
    let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
        return Err(QlError::InvalidArgument("non-plain payoff given".into()));
    };
    ql_require!(
        option.exercise().exercise_type() == ExerciseType::European,
        "wrong exercise given"
    );
    Ok(Some((option.averaging(reference_date)?, *payoff, ex_date)))
}

/// The fixing times from today on, by `time` (the first part of C++
/// `MCDiscreteAveragingAsianEngineBase::timeGrid`).
pub(super) fn fixing_times(
    fixing_dates: &[Date],
    time: impl Fn(Date) -> Result<Time>,
) -> Result<Vec<Time>> {
    let mut fixing_times = Vec::with_capacity(fixing_dates.len() + 1);
    for &date in fixing_dates {
        let t = time(date)?;
        if t >= 0.0 {
            fixing_times.push(t);
        }
    }
    // C++ throws its `PastFixingsOnly` here
    if fixing_times.is_empty() || fixing_times == [0.0] {
        return Err(QlError::InvalidOperation(
            "all fixings are in the past".into(),
        ));
    }
    Ok(fixing_times)
}

/// The grid over the fixing times from today on (C++
/// `MCDiscreteAveragingAsianEngineBase::timeGrid` without extra steps),
/// with `exercise_date` added after the last fixing if given.
fn fixing_grid(
    process: &GeneralizedBlackScholesProcess,
    fixing_dates: &[Date],
    exercise_date: Option<Date>,
) -> Result<TimeGrid> {
    let mut fixing_times = fixing_times(fixing_dates, |date| process.time(date))?;
    if let Some(date) = exercise_date {
        let t = process.time(date)?;
        if fixing_times.last().is_some_and(|&last| t > last) {
            fixing_times.push(t);
        }
    }
    TimeGrid::from_mandatory_times(fixing_times)
}

/// Simulates `pricer` (and `control`, the control variate's pricer and
/// exact value) on `grid`.
fn simulate<R>(
    settings: &McAsianSettings<GeneralizedBlackScholesProcess, R>,
    grid: TimeGrid,
    pricer: AsianPathPricer,
    control: Option<(AsianPathPricer, Real)>,
) -> Result<OptionResults>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    let dimensions = grid.len() - 1;
    let paths = PathGenerator::new(
        Arc::clone(&settings.process) as Arc<dyn StochasticProcess1D>,
        grid,
        R::make_sequence_generator(dimensions, settings.seed)?,
        settings.brownian_bridge,
    )?;
    let mut model = MonteCarloModel::new(paths, pricer, settings.antithetic_variate);
    let is_control_variate = control.is_some();
    if let Some((control_pricer, control_value)) = control {
        model = model.with_control_variate(Box::new(control_pricer), control_value);
    }
    sample(
        &mut model,
        settings.accuracy,
        R::ALLOWS_ERROR_ESTIMATE,
        is_control_variate,
    )
}

/// Samples `model` to `accuracy`: the mean (floored at zero with a control
/// variate, as in C++) and the error estimate if the generator gives one.
pub(super) fn sample<P, G, PR>(
    model: &mut MonteCarloModel<P, G, PR>,
    accuracy: McAccuracy,
    allows_error_estimate: bool,
    is_control_variate: bool,
) -> Result<OptionResults>
where
    G: PathSource<P>,
    PR: PathPricer<P>,
{
    let mut value = mc_value(model, accuracy)?;
    if is_control_variate {
        value = value.max(0.0);
    }
    let error_estimate = if allows_error_estimate {
        Some(model.sample_accumulator().error_estimate()?)
    } else {
        None
    };
    Ok(OptionResults {
        error_estimate,
        ..OptionResults::from_value(value)
    })
}

impl<R> PricingEngine<DiscreteAveragingAsianOption> for McDiscreteArithmeticAPEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.settings.process;
        let Some((averaging, payoff, ex_date)) = checked_option(
            process.risk_free_rate().reference_date(),
            option,
            AverageType::Arithmetic,
        )?
        else {
            return Ok(expired_results());
        };
        let grid = fixing_grid(process, &averaging.fixing_dates, None)?;
        let risk_free = process.risk_free_rate();
        let pricer = AsianPathPricer::arithmetic_price(
            payoff,
            risk_free.discount(ex_date, false)?,
            averaging.running_accumulator,
            averaging.past_fixings,
        )?;
        let control = if self.control_variate {
            // the unseasoned geometric option, discounted from the last
            // fixing time (C++ `controlPathPricer`)
            let last = grid.back().unwrap_or_default();
            let control_pricer = AsianPathPricer::geometric_price(
                payoff,
                risk_free.discount_time(last, false)?,
                1.0,
                0,
            )?;
            let control_value =
                AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(process))
                    .calculate(option)?
                    .value;
            Some((control_pricer, control_value))
        } else {
            None
        };
        simulate(&self.settings, grid, pricer, control)
    }
}

impl<R> PricingEngine<DiscreteAveragingAsianOption> for McDiscreteGeometricAPEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.settings.process;
        let Some((averaging, payoff, ex_date)) = checked_option(
            process.risk_free_rate().reference_date(),
            option,
            AverageType::Geometric,
        )?
        else {
            return Ok(expired_results());
        };
        let grid = fixing_grid(process, &averaging.fixing_dates, None)?;
        let pricer = AsianPathPricer::geometric_price(
            payoff,
            process.risk_free_rate().discount(ex_date, false)?,
            averaging.running_accumulator,
            averaging.past_fixings,
        )?;
        simulate(&self.settings, grid, pricer, None)
    }
}

impl<R> PricingEngine<DiscreteAveragingAsianOption> for McDiscreteArithmeticASEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.settings.process;
        let Some((averaging, payoff, ex_date)) = checked_option(
            process.risk_free_rate().reference_date(),
            option,
            AverageType::Arithmetic,
        )?
        else {
            return Ok(expired_results());
        };
        let grid = fixing_grid(process, &averaging.fixing_dates, Some(ex_date))?;
        // with exercise after the last fixing, the last node is not a fixing
        let last_fixing = averaging
            .fixing_dates
            .last()
            .map(|&date| process.time(date))
            .transpose()?;
        let fixing_count = match last_fixing {
            Some(last) if process.time(ex_date)? > last => Some(grid.len() - 1),
            _ => None,
        };
        let pricer = AsianPathPricer::ArithmeticStrike {
            option_type: payoff.option_type(),
            discount: process.risk_free_rate().discount(ex_date, false)?,
            running_sum: averaging.running_accumulator,
            past_fixings: averaging.past_fixings,
            fixing_count,
        };
        simulate(&self.settings, grid, pricer, None)
    }
}

/// What a path pays (C++'s `ArithmeticAPOPathPricer`,
/// `GeometricAPOPathPricer` and `ArithmeticASOPathPricer`). A path's first
/// node is today, which counts as a fixing only if the first fixing is
/// today.
#[derive(Debug, Clone, Copy)]
enum AsianPathPricer {
    /// `payoff` on the arithmetic average, past fixings included.
    ArithmeticPrice {
        payoff: PlainVanillaPayoff,
        discount: Real,
        running_sum: Real,
        past_fixings: Size,
    },
    /// `payoff` on the geometric average, past fixings included.
    GeometricPrice {
        payoff: PlainVanillaPayoff,
        discount: Real,
        running_product: Real,
        past_fixings: Size,
    },
    /// The final value against the arithmetic average of the first
    /// `fixing_count` nodes (all of them if `None`).
    ArithmeticStrike {
        option_type: OptionType,
        discount: Real,
        running_sum: Real,
        past_fixings: Size,
        fixing_count: Option<Size>,
    },
}

impl AsianPathPricer {
    fn arithmetic_price(
        payoff: PlainVanillaPayoff,
        discount: Real,
        running_sum: Real,
        past_fixings: Size,
    ) -> Result<Self> {
        ql_require!(payoff.strike() >= 0.0, "strike less than zero not allowed");
        Ok(Self::ArithmeticPrice {
            payoff,
            discount,
            running_sum,
            past_fixings,
        })
    }

    fn geometric_price(
        payoff: PlainVanillaPayoff,
        discount: Real,
        running_product: Real,
        past_fixings: Size,
    ) -> Result<Self> {
        ql_require!(payoff.strike() >= 0.0, "negative strike given");
        Ok(Self::GeometricPrice {
            payoff,
            discount,
            running_product,
            past_fixings,
        })
    }
}

/// Whether the first fixing is today, so that the path's first node counts.
fn fixes_today(path: &Path) -> bool {
    path.time_grid().mandatory_times().first() == Some(&0.0)
}

/// The arithmetic average of `path`'s nodes `first..end` and the past
/// fixings, summed in C++'s order.
fn arithmetic_average(path: &Path, first: Size, end: Size, running_sum: Real, past: Size) -> Real {
    let sum = (first..end).fold(running_sum, |sum, i| sum + path.value(i));
    sum / (past + end - first) as Real
}

/// The geometric average of `path`'s nodes after today (and today's if
/// `fixes_today`) and the past fixings, as C++ takes it: the product is
/// raised to `1/fixings` in pieces whenever it would overflow.
fn geometric_average(path: &Path, running_product: Real, past: Size) -> Real {
    let n = path.length() - 1;
    let mut product = running_product;
    let mut fixings = n + past;
    if fixes_today(path) {
        fixings += 1;
        product *= path.value(0);
    }
    let exponent = 1.0 / fixings as Real;
    let mut average = 1.0;
    for i in 1..=n {
        let price = path.value(i);
        if product < Real::MAX / price {
            product *= price;
        } else {
            average *= product.powf(exponent);
            product = price;
        }
    }
    average * product.powf(exponent)
}

impl PathPricer<Path> for AsianPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let n = path.length();
        ql_require!(n > 1, "the path cannot be empty");
        let first = usize::from(!fixes_today(path));
        Ok(match *self {
            Self::ArithmeticPrice {
                payoff,
                discount,
                running_sum,
                past_fixings,
            } => {
                discount
                    * payoff.value(arithmetic_average(
                        path,
                        first,
                        n,
                        running_sum,
                        past_fixings,
                    ))
            }
            Self::GeometricPrice {
                payoff,
                discount,
                running_product,
                past_fixings,
            } => discount * payoff.value(geometric_average(path, running_product, past_fixings)),
            Self::ArithmeticStrike {
                option_type,
                discount,
                running_sum,
                past_fixings,
                fixing_count,
            } => {
                let fixings = fixing_count.unwrap_or(n);
                ql_require!(
                    fixings <= n,
                    "fixingCount ({fixings}) exceeds path length ({n})"
                );
                let strike = arithmetic_average(path, first, fixings, running_sum, past_fixings);
                discount * PlainVanillaPayoff::new(option_type, strike).value(path.value(n - 1))
            }
        })
    }
}
