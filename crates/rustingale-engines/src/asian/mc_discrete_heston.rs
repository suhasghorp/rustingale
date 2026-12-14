//! Monte Carlo engines for discrete-averaging average-price Asian options on
//! a Heston process (`ql/pricingengines/asian/mc_discr_arith_av_price_heston.{hpp,cpp}`
//! and `mc_discr_geom_av_price_heston.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    BigNatural, Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, MultiPath, MultiPathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::processes::HestonProcess;
use rustingale_time::TimeGrid;

use super::AnalyticDiscreteGeometricAveragePriceAsianHestonEngine;
use super::mc_discrete::{McAsianSettings, checked_option, fixing_times, mc_asian_builder, sample};
use crate::mc_simulation::{McAccuracy, McTimeSteps};
use crate::vanilla::expired_results;

/// Heston engine defaults, plus the extra time steps.
macro_rules! heston_builder {
    ($engine:ident) => {
        mc_asian_builder!(
            $engine,
            HestonProcess,
            false,
            "seed 0, no antithetic variate, one step per fixing"
        );

        impl<R> $engine<R> {
            /// Adds steps between the fixings: about this many in all, or
            /// per year to exercise (C++ `withSteps` and `withStepsPerYear`).
            /// The fixings stay on the grid, which is spaced as evenly as
            /// they allow.
            #[must_use]
            pub const fn with_time_steps(mut self, time_steps: McTimeSteps) -> Self {
                self.settings.time_steps = Some(time_steps);
                self
            }
        }
    };
}

/// Prices arithmetic average-price Asian options by Monte Carlo on a Heston
/// process (`QuantLib::MCDiscreteArithmeticAPHestonEngine<RNG, S, P>`, built
/// as `MakeMCDiscreteArithmeticAPHestonEngine` does).
///
/// With the control variate, each path's payoff is corrected by the geometric
/// option's error against
/// [`AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`], and a negative
/// mean is floored at zero, as in C++. It is off by default, and takes only
/// the fixings to come.
#[derive(Clone, Debug)]
pub struct McDiscreteArithmeticAPHestonEngine<R> {
    settings: McAsianSettings<HestonProcess, R>,
    control_variate: bool,
}

heston_builder!(McDiscreteArithmeticAPHestonEngine);

impl<R> McDiscreteArithmeticAPHestonEngine<R> {
    const fn from_settings(settings: McAsianSettings<HestonProcess, R>) -> Self {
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

/// Prices geometric average-price Asian options by Monte Carlo on a Heston
/// process (`QuantLib::MCDiscreteGeometricAPHestonEngine<RNG, S, P>`, built
/// as `MakeMCDiscreteGeometricAPHestonEngine` does).
#[derive(Clone, Debug)]
pub struct McDiscreteGeometricAPHestonEngine<R> {
    settings: McAsianSettings<HestonProcess, R>,
}

heston_builder!(McDiscreteGeometricAPHestonEngine);

impl<R> McDiscreteGeometricAPHestonEngine<R> {
    const fn from_settings(settings: McAsianSettings<HestonProcess, R>) -> Self {
        Self { settings }
    }
}

/// Prices `option`, whose average must be of `average_type`, with or without
/// the geometric option as control variate.
fn price_on_heston<R>(
    settings: &McAsianSettings<HestonProcess, R>,
    option: &DiscreteAveragingAsianOption,
    average_type: AverageType,
    control_variate: bool,
) -> Result<OptionResults>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    let process = &settings.process;
    let risk_free = process.risk_free_rate();
    let Some((averaging, payoff, ex_date)) =
        checked_option(risk_free.reference_date(), option, average_type)?
    else {
        return Ok(expired_results());
    };
    ql_require!(payoff.strike() >= 0.0, "strike less than zero not allowed");
    let times = fixing_times(&averaging.fixing_dates, |date| process.time(date))?;
    let grid = match settings.time_steps {
        None => TimeGrid::from_mandatory_times(times)?,
        Some(McTimeSteps::Total(steps)) => TimeGrid::from_mandatory_times_with_steps(times, steps)?,
        Some(McTimeSteps::PerYear(per_year)) => {
            let steps = (per_year as Real * process.time(ex_date)?) as Size;
            TimeGrid::from_mandatory_times_with_steps(times, steps)?
        }
    };
    // the nodes nearest the fixings, today's included if it is one
    let fixing_indices = grid
        .mandatory_times()
        .iter()
        .map(|&t| grid.closest_index(t))
        .collect();
    let pricer = HestonAsianPathPricer {
        average_type,
        payoff,
        discount: risk_free.discount(ex_date, false)?,
        fixing_indices,
        running_accumulator: averaging.running_accumulator,
        past_fixings: averaging.past_fixings,
    };
    let control = if control_variate {
        // the unseasoned geometric option (C++ `controlPathPricer`)
        let control_pricer = HestonAsianPathPricer {
            average_type: AverageType::Geometric,
            running_accumulator: 1.0,
            past_fixings: 0,
            ..pricer.clone()
        };
        let control_value =
            AnalyticDiscreteGeometricAveragePriceAsianHestonEngine::new(Arc::clone(process))
                .calculate(option)?
                .value;
        Some((control_pricer, control_value))
    } else {
        None
    };
    let generator =
        R::make_sequence_generator(process.factors() * (grid.len() - 1), settings.seed)?;
    let paths = MultiPathGenerator::new(
        Arc::clone(process) as Arc<dyn StochasticProcess>,
        &grid,
        generator,
        false,
    )?;
    let mut model = MonteCarloModel::new(paths, pricer, settings.antithetic_variate);
    if let Some((control_pricer, control_value)) = control {
        model = model.with_control_variate(Box::new(control_pricer), control_value);
    }
    sample(
        &mut model,
        settings.accuracy,
        R::ALLOWS_ERROR_ESTIMATE,
        control_variate,
    )
}

impl<R> PricingEngine<DiscreteAveragingAsianOption> for McDiscreteArithmeticAPHestonEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        price_on_heston(
            &self.settings,
            option,
            AverageType::Arithmetic,
            self.control_variate,
        )
    }
}

impl<R> PricingEngine<DiscreteAveragingAsianOption> for McDiscreteGeometricAPHestonEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        price_on_heston(&self.settings, option, AverageType::Geometric, false)
    }
}

/// `payoff` on the average of the asset at `fixing_indices` and the past
/// fixings (C++ `ArithmeticAPOHestonPathPricer` and
/// `GeometricAPOHestonPathPricer`).
#[derive(Debug, Clone)]
struct HestonAsianPathPricer {
    average_type: AverageType,
    payoff: PlainVanillaPayoff,
    discount: Real,
    fixing_indices: Vec<Size>,
    running_accumulator: Real,
    past_fixings: Size,
}

impl PathPricer<MultiPath> for HestonAsianPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        ql_require!(multi_path.path_size() > 0, "the path cannot be empty");
        let path = &multi_path.paths()[0];
        let fixings = (self.past_fixings + self.fixing_indices.len()) as Real;
        let prices = self.fixing_indices.iter().map(|&i| path.value(i));
        let average = match self.average_type {
            AverageType::Arithmetic => {
                prices.fold(self.running_accumulator, |sum, x| sum + x) / fixings
            }
            AverageType::Geometric => {
                // raised to 1/fixings in pieces whenever the product would
                // overflow, as in C++
                let exponent = 1.0 / fixings;
                let mut average = 1.0;
                let mut product = self.running_accumulator;
                for price in prices {
                    if product < Real::MAX / price {
                        product *= price;
                    } else {
                        average *= product.powf(exponent);
                        product = price;
                    }
                }
                average * product.powf(exponent)
            }
        };
        Ok(self.discount * self.payoff.value(average))
    }
}
