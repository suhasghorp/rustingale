//! Andersen–Broadie upper bound for callable products by nested simulation
//! (`ql/models/marketmodels/callability/upperboundengine.{hpp,cpp}`).

use std::any::Any;

use rustingale_core::{QL_MIN_REAL, Real, Result, Size, ql_require};
use rustingale_math::statistics::{SequenceStatisticsInc, Statistics};

use super::accounting_engine::{MarketModelDiscounter, PathAccounting};
use super::callability::{ExerciseStrategy, MarketModelExerciseValue};
use super::callable_products::{CallSpecifiedMultiProduct, ExerciseAdapter};
use super::curve_state::CurveState;
use super::evolution_description::EvolutionDescription;
use super::evolvers::MarketModelEvolver;
use super::products::{MarketModelCashFlow, MarketModelMultiProduct, MultiProductComposite};
use super::utilities::is_in_subset;

/// A callable hedge that records the outer path so inner simulations can restart from
/// the current step (`DecoratedHedge` in `upperboundengine.cpp`).
#[derive(Debug, Clone)]
struct DecoratedHedge {
    inner: CallSpecifiedMultiProduct,
    saved_states: Vec<Box<dyn CurveState>>,
    last_saved_step: Size,
    recording: bool,
    number_cash_flows_this_step: Vec<Size>,
    cash_flows_generated: Vec<Vec<MarketModelCashFlow>>,
}

impl DecoratedHedge {
    fn new(inner: CallSpecifiedMultiProduct) -> Self {
        let n = inner.number_of_products();
        let flows = inner.max_number_of_cash_flows_per_product_per_step();
        Self {
            saved_states: Vec::with_capacity(inner.evolution().number_of_steps()),
            number_cash_flows_this_step: vec![0; n],
            cash_flows_generated: vec![vec![MarketModelCashFlow::default(); flows]; n],
            inner,
            last_saved_step: 0,
            recording: true,
        }
    }

    fn save(&mut self) {
        self.last_saved_step = self.saved_states.len();
    }

    fn clear(&mut self) {
        self.last_saved_step = 0;
        self.saved_states.clear();
        self.recording = true;
    }
}

impl MarketModelMultiProduct for DecoratedHedge {
    fn suggested_numeraires(&self) -> Vec<Size> {
        self.inner.suggested_numeraires()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.inner.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<rustingale_core::Time> {
        self.inner.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.inner.number_of_products()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        self.inner.max_number_of_cash_flows_per_product_per_step()
    }
    /// Replays the saved outer path with callability off, so the product resumes at the
    /// step where the inner simulation starts.
    fn reset(&mut self) {
        self.inner.reset();
        self.inner.disable_callability();
        for state in &self.saved_states[..self.last_saved_step] {
            self.inner.next_time_step(
                state.as_ref(),
                &mut self.number_cash_flows_this_step,
                &mut self.cash_flows_generated,
            );
        }
        self.inner.enable_callability();
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        if self.recording {
            self.saved_states.push(cs.boxed_clone());
        }
        // The outer path is followed to its end, whatever the hedge does.
        self.inner.next_time_step(cs, number, flows) && !self.recording
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
        Box::new(self.clone())
    }
}

/// Pays an exercise value at every opportunity, not just the first: what would be
/// received on each date if the product were exercised then.
#[derive(Debug, Clone)]
struct EveryExercise(ExerciseAdapter);

impl MarketModelMultiProduct for EveryExercise {
    fn suggested_numeraires(&self) -> Vec<Size> {
        self.0.suggested_numeraires()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.0.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<rustingale_core::Time> {
        self.0.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.0.number_of_products()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        self.0.max_number_of_cash_flows_per_product_per_step()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        self.0.next_time_step(cs, number, flows);
        false
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
        Box::new(self.clone())
    }
}

/// Index of the decorated hedge inside the engine's composite.
const HEDGE_ITEM: Size = 4;

/// Upper bound on the value of a callable product given a (sub-optimal) hedge exercise
/// strategy, by the Andersen–Broadie duality with nested simulations
/// (`QuantLib::UpperBoundEngine`).
#[derive(Debug)]
pub struct UpperBoundEngine {
    evolver: Box<dyn MarketModelEvolver>,
    inner_evolvers: Vec<Box<dyn MarketModelEvolver>>,
    composite: MultiProductComposite,
    initial_numeraire_value: Real,
    underlying_size: Size,
    hedge_size: Size,
    is_exercise_time: Vec<bool>,
    number_cash_flows_this_step: Vec<Size>,
    cash_flows_generated: Vec<Vec<MarketModelCashFlow>>,
    discounters: Vec<MarketModelDiscounter>,
    inner_accounting: PathAccounting,
}

impl UpperBoundEngine {
    /// Creates the engine. `inner_evolvers` start at each exercise step but the last, in
    /// order.
    ///
    /// # Errors
    /// Returns an error if the products cannot be combined or their times are off the
    /// rate grid.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        evolver: Box<dyn MarketModelEvolver>,
        inner_evolvers: Vec<Box<dyn MarketModelEvolver>>,
        underlying: &dyn MarketModelMultiProduct,
        rebate: &dyn MarketModelExerciseValue,
        hedge: &dyn MarketModelMultiProduct,
        hedge_rebate: &dyn MarketModelExerciseValue,
        hedge_strategy: &dyn ExerciseStrategy,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        let callable = DecoratedHedge::new(CallSpecifiedMultiProduct::new(
            hedge.boxed_clone(),
            hedge_strategy.boxed_clone(),
            Box::new(ExerciseAdapter::new(hedge_rebate.boxed_clone())),
        )?);
        let inner_accounting = PathAccounting::new(&callable)?;
        let mut builder = MultiProductComposite::builder();
        builder
            .add(underlying.boxed_clone(), 1.0)?
            .add(
                Box::new(EveryExercise(ExerciseAdapter::new(rebate.boxed_clone()))),
                1.0,
            )?
            .add(hedge.boxed_clone(), 1.0)?
            .add(
                Box::new(EveryExercise(ExerciseAdapter::new(
                    hedge_rebate.boxed_clone(),
                ))),
                1.0,
            )?
            .add(Box::new(callable), 1.0)?;
        let composite = builder.finalize()?;
        let evolution_times = composite.evolution().evolution_times();
        let is_exercise_time = is_in_subset(evolution_times, &hedge_strategy.exercise_times())?;
        let number_of_products = composite.number_of_products();
        let rate_times = composite.evolution().rate_times();
        let discounters = composite
            .possible_cash_flow_times()
            .into_iter()
            .map(|t| MarketModelDiscounter::new(t, rate_times))
            .collect::<Result<Vec<_>>>()?;
        let exercises_needing_inner = is_exercise_time.iter().filter(|&&e| e).count()
            - usize::from(is_exercise_time.last() == Some(&true));
        ql_require!(
            inner_evolvers.len() >= exercises_needing_inner,
            "{exercises_needing_inner} inner evolvers needed, {} given",
            inner_evolvers.len()
        );
        Ok(Self {
            number_cash_flows_this_step: vec![0; number_of_products],
            cash_flows_generated: vec![
                vec![
                    MarketModelCashFlow::default();
                    composite.max_number_of_cash_flows_per_product_per_step()
                ];
                number_of_products
            ],
            underlying_size: underlying.number_of_products(),
            hedge_size: hedge.number_of_products(),
            evolver,
            inner_evolvers,
            composite,
            initial_numeraire_value,
            is_exercise_time,
            discounters,
            inner_accounting,
        })
    }

    /// Simulates `outer_paths` paths with `inner_paths` inner paths per exercise, adding
    /// each weighted upper-bound sample to `stats`.
    ///
    /// # Errors
    /// Propagates evolver and statistics failures.
    pub fn multiple_path_values(
        &mut self,
        stats: &mut Statistics,
        outer_paths: Size,
        inner_paths: Size,
    ) -> Result<()> {
        for _ in 0..outer_paths {
            let (value, weight) = self.single_path_value(inner_paths)?;
            stats.add_weighted(value, weight)?;
        }
        Ok(())
    }

    fn hedge(composite: &mut MultiProductComposite) -> &mut DecoratedHedge {
        let item: &mut dyn Any = composite.item_mut(HEDGE_ITEM);
        item.downcast_mut::<DecoratedHedge>()
            .expect("the engine puts the decorated hedge at HEDGE_ITEM")
    }

    /// Simulates one outer path, returning the upper-bound sample and its weight.
    ///
    /// # Errors
    /// Propagates evolver and statistics failures.
    pub fn single_path_value(&mut self, inner_paths: Size) -> Result<(Real, Real)> {
        let underlying = 0..self.underlying_size;
        let rebate = underlying.end..underlying.end + 1;
        let hedge = rebate.end..rebate.end + self.hedge_size;
        let hedge_rebate = hedge.end..hedge.end + 1;
        let steps = self.is_exercise_time.len();

        let mut maximum_value = QL_MIN_REAL;
        let mut numeraires_held = 0.0;
        let mut weight = self.evolver.start_new_path()?;
        Self::hedge(&mut self.composite).clear();
        self.composite.reset();
        Self::hedge(&mut self.composite).inner.disable_callability();
        let mut principal = 1.0;
        let mut exercise = 0;
        for k in 0..steps {
            weight *= self.evolver.advance_step()?;
            let state = self.evolver.current_state();
            self.composite.next_time_step(
                state,
                &mut self.number_cash_flows_this_step,
                &mut self.cash_flows_generated,
            );
            let numeraire = self.evolver.numeraires()[k];
            let collect = |range: std::ops::Range<Size>| -> Real {
                range
                    .map(|i| {
                        self.cash_flows_generated[i][..self.number_cash_flows_this_step[i]]
                            .iter()
                            .map(|cf| {
                                cf.amount
                                    * self.discounters[cf.time_index]
                                        .numeraire_bonds(state, numeraire)
                            })
                            .sum::<Real>()
                    })
                    .sum::<Real>()
                    / principal
            };
            let underlying_cash_flows = collect(underlying.clone());
            let hedge_cash_flows = collect(hedge.clone());
            let rebate_cash_flow = collect(rebate.clone());
            let hedge_rebate_cash_flow = collect(hedge_rebate.clone());
            numeraires_held += underlying_cash_flows - hedge_cash_flows;

            if self.is_exercise_time[k] {
                let mut unexercised_hedge_value = 0.0;
                if k != steps - 1 {
                    let inner_evolver = self.inner_evolvers[exercise].as_mut();
                    exercise += 1;
                    inner_evolver.set_initial_state(state)?;
                    let callable = Self::hedge(&mut self.composite);
                    callable.recording = false;
                    callable.inner.enable_callability();
                    callable.save();
                    let mut inner_product = callable.clone();
                    let mut inner_stats =
                        SequenceStatisticsInc::new(inner_product.number_of_products());
                    self.inner_accounting.multiple_path_values(
                        inner_evolver,
                        &mut inner_product,
                        1.0,
                        &mut inner_stats,
                        inner_paths,
                    )?;
                    unexercised_hedge_value = inner_stats.mean()?.iter().sum::<Real>() / principal;
                    callable.inner.disable_callability();
                    callable.recording = true;
                }
                let exercised = Self::hedge(&mut self.composite)
                    .inner
                    .strategy_mut()
                    .exercise(state);
                let mut portfolio_value = numeraires_held + rebate_cash_flow;
                if exercised {
                    portfolio_value -= hedge_rebate_cash_flow;
                    numeraires_held += unexercised_hedge_value - hedge_rebate_cash_flow;
                } else {
                    portfolio_value -= unexercised_hedge_value;
                }
                maximum_value = maximum_value.max(portfolio_value);
            }
            if k + 1 < steps {
                let next_numeraire = self.evolver.numeraires()[k + 1];
                principal *= state.discount_ratio(numeraire, next_numeraire);
            }
        }
        maximum_value = maximum_value.max(numeraires_held);
        Ok((maximum_value * self.initial_numeraire_value, weight))
    }
}
