//! Products built from exercise rules (`ql/models/marketmodels/products/multistep/
//! exerciseadapter.{hpp,cpp}` and `callspecifiedmultiproduct.{hpp,cpp}`, and
//! `products/pathwise/pathwiseproductcallspecified.{hpp,cpp}`).

use rustingale_core::{Result, Size, Time, ql_require};

use super::callability::{ExerciseStrategy, MarketModelExerciseValue};
use super::curve_state::CurveState;
use super::evolution_description::EvolutionDescription;
use super::multistep_products::MarketModelCashRebate;
use super::pathwise_products::{
    MarketModelPathwiseCashRebate, MarketModelPathwiseMultiProduct, PathwiseCashFlow,
};
use super::products::{MarketModelCashFlow, MarketModelMultiProduct};
use super::utilities::merge_times;

/// Pays an exercise value at the first exercise opportunity
/// (`QuantLib::ExerciseAdapter`).
#[derive(Debug, Clone)]
pub struct ExerciseAdapter {
    exercise: Box<dyn MarketModelExerciseValue>,
    number_of_products: Size,
    is_exercise_time: Vec<bool>,
    current_index: Size,
}

impl ExerciseAdapter {
    /// Wraps `exercise` as a single product.
    pub fn new(exercise: Box<dyn MarketModelExerciseValue>) -> Self {
        Self::with_products(exercise, 1)
    }

    /// Wraps `exercise`, reporting `number_of_products` products (all but the first empty).
    pub fn with_products(
        exercise: Box<dyn MarketModelExerciseValue>,
        number_of_products: Size,
    ) -> Self {
        Self {
            is_exercise_time: exercise.is_exercise_time(),
            exercise,
            number_of_products,
            current_index: 0,
        }
    }

    /// The wrapped exercise value.
    pub fn exercise_value(&self) -> &dyn MarketModelExerciseValue {
        self.exercise.as_ref()
    }
}

impl MarketModelMultiProduct for ExerciseAdapter {
    fn suggested_numeraires(&self) -> Vec<Size> {
        (1..=self.exercise.evolution().number_of_rates()).collect()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.exercise.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.exercise.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.number_of_products
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn reset(&mut self) {
        self.exercise.reset();
        self.current_index = 0;
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        number.fill(0);
        self.exercise.next_step(cs);
        let done = self.is_exercise_time[self.current_index];
        if done {
            number[0] = 1;
            flows[0][0] = self.exercise.value(cs);
        }
        self.current_index += 1;
        done || self.current_index == self.is_exercise_time.len()
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
        Box::new(self.clone())
    }
}

/// When a callable product evolves, and whether it has been called: what
/// [`CallSpecifiedMultiProduct`] and [`CallSpecifiedPathwiseMultiProduct`] share.
#[derive(Debug, Clone)]
struct CallTracker {
    strategy: Box<dyn ExerciseStrategy>,
    evolution: EvolutionDescription,
    /// Which steps belong to the underlying, the exercises, the rebate and the strategy.
    is_present: Vec<Vec<bool>>,
    was_called: bool,
    callable: bool,
    current_index: Size,
}

/// What to do at a step of a callable product.
#[derive(Debug, Clone, Copy)]
struct CallStep {
    was_called: bool,
    is_underlying_time: bool,
    is_rebate_time: bool,
}

impl CallTracker {
    fn new(
        strategy: Box<dyn ExerciseStrategy>,
        underlying: &EvolutionDescription,
        rebate: &EvolutionDescription,
    ) -> Result<Self> {
        let rate_times = underlying.rate_times();
        ql_require!(rate_times == rebate.rate_times(), "incompatible rate times");
        let (merged, is_present) = merge_times(&[
            underlying.evolution_times().to_vec(),
            strategy.exercise_times(),
            rebate.evolution_times().to_vec(),
            strategy.relevant_times(),
        ]);
        Ok(Self {
            evolution: EvolutionDescription::with_evolution_times(rate_times.to_vec(), merged)?,
            strategy,
            is_present,
            was_called: false,
            callable: true,
            current_index: 0,
        })
    }

    fn reset(&mut self) {
        self.strategy.reset();
        self.was_called = false;
        self.current_index = 0;
    }

    /// Shows the state to the strategy, and lets it call.
    fn step(&mut self, cs: &dyn CurveState) -> CallStep {
        let [
            is_underlying_time,
            is_exercise_time,
            is_rebate_time,
            is_strategy_time,
        ] = [0, 1, 2, 3].map(|k: Size| self.is_present[k][self.current_index]);
        if !self.was_called && is_strategy_time {
            self.strategy.next_step(cs);
        }
        if !self.was_called && is_exercise_time && self.callable {
            self.was_called = self.strategy.exercise(cs);
        }
        self.current_index += 1;
        CallStep {
            was_called: self.was_called,
            is_underlying_time,
            is_rebate_time,
        }
    }

    fn is_over(&self) -> bool {
        self.current_index == self.evolution.number_of_steps()
    }
}

/// Implements a callable product for one kind of product and its kind of cash flow.
macro_rules! call_specified {
    ($name:ident, $product:ident, $flow:ty, $empty_flow:expr, $no_rebate:expr) => {
        impl $name {
            /// Combines `underlying`, called by `strategy` into `rebate`.
            ///
            /// # Errors
            /// Returns an error if the rate times of underlying and rebate differ.
            pub fn new(
                underlying: Box<dyn $product>,
                strategy: Box<dyn ExerciseStrategy>,
                rebate: Box<dyn $product>,
            ) -> Result<Self> {
                let products = underlying.number_of_products();
                ql_require!(
                    rebate.number_of_products() <= products,
                    "{} products in the rebate for {products} underlying ones",
                    rebate.number_of_products()
                );
                let calls = CallTracker::new(strategy, underlying.evolution(), rebate.evolution())?;
                let mut cash_flow_times = underlying.possible_cash_flow_times();
                let rebate_offset = cash_flow_times.len();
                cash_flow_times.extend(rebate.possible_cash_flow_times());
                let empty_flow = $empty_flow(underlying.evolution().number_of_rates());
                let flows = rebate.max_number_of_cash_flows_per_product_per_step();
                Ok(Self {
                    dummy_cash_flows_this_step: vec![0; products],
                    dummy_cash_flows_generated: vec![vec![empty_flow; flows]; products],
                    underlying,
                    rebate,
                    calls,
                    cash_flow_times,
                    rebate_offset,
                })
            }

            /// `underlying` ended by `strategy`, with nothing paid for it.
            ///
            /// # Errors
            /// Returns an error if the exercise times don't suit the rate times.
            pub fn without_rebate(
                underlying: Box<dyn $product>,
                strategy: Box<dyn ExerciseStrategy>,
            ) -> Result<Self> {
                let nothing = MarketModelCashRebate::nothing(
                    underlying.evolution().rate_times(),
                    strategy.exercise_times(),
                    underlying.number_of_products(),
                )?;
                Self::new(underlying, strategy, Box::new($no_rebate(nothing)))
            }

            /// The underlying product.
            pub fn underlying(&self) -> &dyn $product {
                self.underlying.as_ref()
            }

            /// The exercise strategy.
            pub fn strategy(&self) -> &dyn ExerciseStrategy {
                self.calls.strategy.as_ref()
            }

            /// The exercise strategy, mutably (exercise decisions reuse its buffers).
            pub fn strategy_mut(&mut self) -> &mut dyn ExerciseStrategy {
                self.calls.strategy.as_mut()
            }

            /// The rebate product.
            pub fn rebate(&self) -> &dyn $product {
                self.rebate.as_ref()
            }

            /// Lets the strategy call the product.
            pub fn enable_callability(&mut self) {
                self.calls.callable = true;
            }

            /// Prevents the strategy from calling the product.
            pub fn disable_callability(&mut self) {
                self.calls.callable = false;
            }
        }

        impl $product for $name {
            fn suggested_numeraires(&self) -> Vec<Size> {
                self.underlying.suggested_numeraires()
            }
            fn evolution(&self) -> &EvolutionDescription {
                &self.calls.evolution
            }
            fn possible_cash_flow_times(&self) -> Vec<Time> {
                self.cash_flow_times.clone()
            }
            fn number_of_products(&self) -> Size {
                self.underlying.number_of_products()
            }
            fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
                self.underlying
                    .max_number_of_cash_flows_per_product_per_step()
                    .max(self.rebate.max_number_of_cash_flows_per_product_per_step())
            }
            fn reset(&mut self) {
                self.underlying.reset();
                self.rebate.reset();
                self.calls.reset();
            }
            fn next_time_step(
                &mut self,
                cs: &dyn CurveState,
                number: &mut [Size],
                flows: &mut [Vec<$flow>],
            ) -> bool {
                let step = self.calls.step(cs);
                // Steps of the strategy alone pay nothing.
                number.fill(0);
                let mut done = false;
                if step.was_called {
                    if step.is_rebate_time {
                        done = self.rebate.next_time_step(cs, number, flows);
                        for (&count, product_flows) in number.iter().zip(flows.iter_mut()) {
                            for flow in &mut product_flows[..count] {
                                flow.time_index += self.rebate_offset;
                            }
                        }
                    }
                } else {
                    if step.is_rebate_time {
                        // Keep the rebate in step; its cash flows are not paid.
                        self.rebate.next_time_step(
                            cs,
                            &mut self.dummy_cash_flows_this_step,
                            &mut self.dummy_cash_flows_generated,
                        );
                    }
                    if step.is_underlying_time {
                        done = self.underlying.next_time_step(cs, number, flows);
                    }
                }
                done || self.calls.is_over()
            }
            fn boxed_clone(&self) -> Box<dyn $product> {
                Box::new(self.clone())
            }
            call_specified!(@deflated $product);
        }
    };
    (@deflated MarketModelMultiProduct) => {};
    (@deflated MarketModelPathwiseMultiProduct) => {
        fn already_deflated(&self) -> bool {
            self.underlying.already_deflated()
        }
    };
}

/// An underlying product that switches to a rebate product when an exercise strategy
/// calls it (`QuantLib::CallSpecifiedMultiProduct`).
///
/// The strategy may look at the rates between the steps of the product, at which nothing
/// is paid. C++ pays the cash flows of the step before again.
#[derive(Debug, Clone)]
pub struct CallSpecifiedMultiProduct {
    underlying: Box<dyn MarketModelMultiProduct>,
    rebate: Box<dyn MarketModelMultiProduct>,
    calls: CallTracker,
    cash_flow_times: Vec<Time>,
    rebate_offset: Size,
    dummy_cash_flows_this_step: Vec<Size>,
    dummy_cash_flows_generated: Vec<Vec<MarketModelCashFlow>>,
}

call_specified!(
    CallSpecifiedMultiProduct,
    MarketModelMultiProduct,
    MarketModelCashFlow,
    |_| MarketModelCashFlow::default(),
    std::convert::identity
);

/// A [`CallSpecifiedMultiProduct`] whose cash flows carry their rate derivatives
/// (`QuantLib::CallSpecifiedPathwiseMultiProduct`).
///
/// The exercise decision is taken as fixed: it has no derivative.
#[derive(Debug, Clone)]
pub struct CallSpecifiedPathwiseMultiProduct {
    underlying: Box<dyn MarketModelPathwiseMultiProduct>,
    rebate: Box<dyn MarketModelPathwiseMultiProduct>,
    calls: CallTracker,
    cash_flow_times: Vec<Time>,
    rebate_offset: Size,
    dummy_cash_flows_this_step: Vec<Size>,
    dummy_cash_flows_generated: Vec<Vec<PathwiseCashFlow>>,
}

call_specified!(
    CallSpecifiedPathwiseMultiProduct,
    MarketModelPathwiseMultiProduct,
    PathwiseCashFlow,
    |rates: Size| PathwiseCashFlow {
        time_index: 0,
        amount: vec![0.0; rates + 1],
    },
    MarketModelPathwiseCashRebate::new
);
