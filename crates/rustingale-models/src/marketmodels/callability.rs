//! Exercise values, basis systems and exercise strategies for callable market-model
//! products (`ql/models/marketmodels/callability/`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Payoff, Rate, Real, Result, Size, Time, ql_require};
use rustingale_methods::montecarlo::{NodeData, ParametricExercise};

use super::accounting_engine::MarketModelDiscounter;
use super::curve_state::CurveState;
use super::evolution_description::{EvolutionDescription, check_compatibility};
use super::evolvers::MarketModelEvolver;
use super::products::{MarketModelCashFlow, MarketModelMultiProduct};
use super::utilities::{check_increasing_times, is_in_subset};

/// Exercise decision rule evaluated along a market-model path
/// (`QuantLib::ExerciseStrategy<CurveState>`; the C++ template is only ever used with
/// curve states).
///
/// [`Self::next_step`] is called at every [relevant time](Self::relevant_times) and
/// [`Self::exercise`] at every exercise time after it.
pub trait ExerciseStrategy: Send + Sync + fmt::Debug {
    /// Times at which exercise is possible.
    fn exercise_times(&self) -> Vec<Time>;
    /// Times at which the strategy must observe the state.
    fn relevant_times(&self) -> Vec<Time>;
    /// Resets the path state.
    fn reset(&mut self);
    /// Whether to exercise in `current_state`. Takes `&mut self` only to reuse internal
    /// buffers; it does not change later decisions on the path.
    fn exercise(&mut self, current_state: &dyn CurveState) -> bool;
    /// Observes the state at the next relevant time.
    fn next_step(&mut self, current_state: &dyn CurveState);
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn ExerciseStrategy>;
}

impl Clone for Box<dyn ExerciseStrategy> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

/// Value received on exercising (`QuantLib::MarketModelExerciseValue`).
pub trait MarketModelExerciseValue: Send + Sync + fmt::Debug {
    /// Number of exercise opportunities.
    fn number_of_exercises(&self) -> Size;
    /// Times at which [`Self::next_step`] must be called.
    fn evolution(&self) -> &EvolutionDescription;
    /// Times at which the exercise value may be paid.
    fn possible_cash_flow_times(&self) -> Vec<Time>;
    /// Observes the state at the next evolution time.
    fn next_step(&mut self, current_state: &dyn CurveState);
    /// Resets the path state.
    fn reset(&mut self);
    /// Which evolution times are exercise opportunities.
    fn is_exercise_time(&self) -> Vec<bool>;
    /// Value of exercising now.
    fn value(&self, current_state: &dyn CurveState) -> MarketModelCashFlow;
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn MarketModelExerciseValue>;
}

impl Clone for Box<dyn MarketModelExerciseValue> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

/// Explanatory variables observed at each exercise
/// (`QuantLib::MarketModelNodeDataProvider`).
pub trait MarketModelNodeDataProvider: Send + Sync + fmt::Debug {
    /// Number of exercise opportunities.
    fn number_of_exercises(&self) -> Size;
    /// Number of variables at each exercise.
    fn number_of_data(&self) -> Vec<Size>;
    /// Times at which [`Self::next_step`] must be called.
    fn evolution(&self) -> &EvolutionDescription;
    /// Observes the state at the next evolution time.
    fn next_step(&mut self, current_state: &dyn CurveState);
    /// Resets the path state.
    fn reset(&mut self);
    /// Which evolution times are exercise opportunities.
    fn is_exercise_time(&self) -> Vec<bool>;
    /// Writes the variables at the current exercise into `results`.
    fn values(&self, current_state: &dyn CurveState, results: &mut Vec<Real>);
}

/// Regression basis for Longstaff–Schwartz (`QuantLib::MarketModelBasisSystem`).
pub trait MarketModelBasisSystem: MarketModelNodeDataProvider {
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn MarketModelBasisSystem>;
}

impl Clone for Box<dyn MarketModelBasisSystem> {
    fn clone(&self) -> Self {
        MarketModelBasisSystem::boxed_clone(self.as_ref())
    }
}

/// Parametric exercise rule on market-model variables
/// (`QuantLib::MarketModelParametricExercise`).
pub trait MarketModelParametricExercise: MarketModelNodeDataProvider + ParametricExercise {
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn MarketModelParametricExercise>;
}

impl Clone for Box<dyn MarketModelParametricExercise> {
    fn clone(&self) -> Self {
        MarketModelParametricExercise::boxed_clone(self.as_ref())
    }
}

/// Index of the first rate time at or after each exercise time.
fn rate_indices(rate_times: &[Time], exercise_times: &[Time]) -> Vec<Size> {
    exercise_times
        .iter()
        .map(|&e| rate_times.partition_point(|&r| r < e))
        .collect()
}

/// Exercise value paying nothing (`QuantLib::NothingExerciseValue`).
#[derive(Debug, Clone)]
pub struct NothingExerciseValue {
    rate_times: Vec<Time>,
    is_exercise_time: Vec<bool>,
    evolution: EvolutionDescription,
    cash_flow: MarketModelCashFlow,
    current_index: Size,
}

impl NothingExerciseValue {
    /// Exercisable at every rate time but the last.
    ///
    /// # Errors
    /// Returns an error if `rate_times` has fewer than two points or is not increasing.
    pub fn new(rate_times: &[Time]) -> Result<Self> {
        let n = rate_times.len().saturating_sub(1);
        Self::with_exercise_times(rate_times, vec![true; n])
    }

    /// Exercisable where `is_exercise_time` (one flag per rate time but the last) is set.
    ///
    /// # Errors
    /// Returns an error on invalid rate times or a mis-sized `is_exercise_time`.
    pub fn with_exercise_times(rate_times: &[Time], is_exercise_time: Vec<bool>) -> Result<Self> {
        check_increasing_times(rate_times)?;
        ql_require!(
            rate_times.len() >= 2,
            "Rate times must contain at least two values"
        );
        let n = rate_times.len() - 1;
        ql_require!(
            is_exercise_time.len() == n,
            "isExerciseTime ({}) must have same size as rateTimes minus 1 ({n})",
            is_exercise_time.len()
        );
        Ok(Self {
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                rate_times[..n].to_vec(),
            )?,
            rate_times: rate_times.to_vec(),
            is_exercise_time,
            cash_flow: MarketModelCashFlow::default(),
            current_index: 0,
        })
    }
}

impl MarketModelExerciseValue for NothingExerciseValue {
    fn number_of_exercises(&self) -> Size {
        self.is_exercise_time.iter().filter(|&&b| b).count()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.rate_times.clone()
    }
    fn next_step(&mut self, _current_state: &dyn CurveState) {
        self.cash_flow.time_index = self.current_index;
        self.current_index += 1;
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn is_exercise_time(&self) -> Vec<bool> {
        self.is_exercise_time.clone()
    }
    fn value(&self, _current_state: &dyn CurveState) -> MarketModelCashFlow {
        self.cash_flow
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelExerciseValue> {
        Box::new(self.clone())
    }
}

/// Exercises when the coterminal swap rate exceeds a trigger
/// (`QuantLib::SwapRateTrigger`).
#[derive(Debug, Clone)]
pub struct SwapRateTrigger {
    swap_triggers: Vec<Rate>,
    exercise_times: Vec<Time>,
    rate_index: Vec<Size>,
    current_index: Size,
}

impl SwapRateTrigger {
    /// Creates the strategy with one trigger per exercise time.
    ///
    /// # Errors
    /// Returns an error on invalid times or mismatched sizes.
    pub fn new(
        rate_times: &[Time],
        swap_triggers: Vec<Rate>,
        exercise_times: Vec<Time>,
    ) -> Result<Self> {
        check_increasing_times(rate_times)?;
        ql_require!(
            rate_times.len() > 1,
            "Rate times must contain at least two values"
        );
        check_increasing_times(&exercise_times)?;
        ql_require!(
            swap_triggers.len() == exercise_times.len(),
            "swapTriggers/exerciseTimes mismatch"
        );
        Ok(Self {
            rate_index: rate_indices(rate_times, &exercise_times),
            swap_triggers,
            exercise_times,
            current_index: 0,
        })
    }
}

impl ExerciseStrategy for SwapRateTrigger {
    fn exercise_times(&self) -> Vec<Time> {
        self.exercise_times.clone()
    }
    fn relevant_times(&self) -> Vec<Time> {
        self.exercise_times.clone()
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn exercise(&mut self, current_state: &dyn CurveState) -> bool {
        let i = self.current_index - 1;
        self.swap_triggers[i] < current_state.coterminal_swap_rate(self.rate_index[i])
    }
    fn next_step(&mut self, _current_state: &dyn CurveState) {
        self.current_index += 1;
    }
    fn boxed_clone(&self) -> Box<dyn ExerciseStrategy> {
        Box::new(self.clone())
    }
}

/// Regression basis `{1, L_i, S_{i+1}}` (forward and next coterminal swap rate) at each
/// exercise (`QuantLib::SwapBasisSystem`).
#[derive(Debug, Clone)]
pub struct SwapBasisSystem {
    number_of_rate_times: Size,
    rate_index: Vec<Size>,
    evolution: EvolutionDescription,
    current_index: Size,
}

impl SwapBasisSystem {
    /// Creates the basis on `exercise_times`.
    ///
    /// # Errors
    /// Returns an error on invalid times.
    pub fn new(rate_times: &[Time], exercise_times: &[Time]) -> Result<Self> {
        Ok(Self {
            number_of_rate_times: rate_times.len(),
            rate_index: rate_indices(rate_times, exercise_times),
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                exercise_times.to_vec(),
            )?,
            current_index: 0,
        })
    }
}

impl MarketModelNodeDataProvider for SwapBasisSystem {
    fn number_of_exercises(&self) -> Size {
        self.rate_index.len()
    }
    fn number_of_data(&self) -> Vec<Size> {
        let mut sizes = vec![3; self.rate_index.len()];
        if self.rate_index.last() == Some(&(self.number_of_rate_times - 2)) {
            *sizes.last_mut().expect("checked non-empty above") = 2;
        }
        sizes
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn next_step(&mut self, _current_state: &dyn CurveState) {
        self.current_index += 1;
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn is_exercise_time(&self) -> Vec<bool> {
        vec![true; self.rate_index.len()]
    }
    fn values(&self, current_state: &dyn CurveState, results: &mut Vec<Real>) {
        let rate_index = self.rate_index[self.current_index - 1];
        results.clear();
        results.push(1.0);
        results.push(current_state.forward_rate(rate_index));
        if rate_index < self.number_of_rate_times - 2 {
            results.push(current_state.coterminal_swap_rate(rate_index + 1));
        }
    }
}

impl MarketModelBasisSystem for SwapBasisSystem {
    fn boxed_clone(&self) -> Box<dyn MarketModelBasisSystem> {
        Box::new(self.clone())
    }
}

/// Regression basis of the polynomials up to degree two in the forward rate, the next
/// coterminal swap rate and the discount over the remaining life
/// (`QuantLib::SwapForwardBasisSystem`).
///
/// With two rates left the variables are the two forwards, and with one the forward alone.
/// [`Self::number_of_data`](MarketModelNodeDataProvider::number_of_data) is the number of
/// functions at each exercise. C++ gives 10 instead of 6 for the one before the last.
#[derive(Debug, Clone)]
pub struct SwapForwardBasisSystem {
    number_of_rates: Size,
    rate_index: Vec<Size>,
    evolution: EvolutionDescription,
    current_index: Size,
}

impl SwapForwardBasisSystem {
    /// Creates the basis on `exercise_times`.
    ///
    /// # Errors
    /// Returns an error on invalid times, or if there is an exercise after the last rate
    /// has fixed.
    pub fn new(rate_times: &[Time], exercise_times: &[Time]) -> Result<Self> {
        let evolution = EvolutionDescription::with_evolution_times(
            rate_times.to_vec(),
            exercise_times.to_vec(),
        )?;
        let rate_index = rate_indices(rate_times, exercise_times);
        ql_require!(
            rate_index.iter().all(|&i| i < evolution.number_of_rates()),
            "exercise after the last fixing"
        );
        Ok(Self {
            number_of_rates: evolution.number_of_rates(),
            rate_index,
            evolution,
            current_index: 0,
        })
    }
}

impl MarketModelNodeDataProvider for SwapForwardBasisSystem {
    fn number_of_exercises(&self) -> Size {
        self.rate_index.len()
    }
    fn number_of_data(&self) -> Vec<Size> {
        self.rate_index
            .iter()
            .map(|i| match self.number_of_rates - i {
                1 => 3,
                2 => 6,
                _ => 10,
            })
            .collect()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn next_step(&mut self, _current_state: &dyn CurveState) {
        self.current_index += 1;
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn is_exercise_time(&self) -> Vec<bool> {
        vec![true; self.rate_index.len()]
    }
    fn values(&self, state: &dyn CurveState, results: &mut Vec<Real>) {
        let i = self.rate_index[self.current_index - 1];
        let x = state.forward_rate(i);
        results.clear();
        match self.number_of_rates - i {
            1 => results.extend([1.0, x, x * x]),
            2 => {
                let y = state.forward_rate(i + 1);
                results.extend([1.0, x, y, x * x, x * y, y * y]);
            }
            _ => {
                let y = state.coterminal_swap_rate(i + 1);
                let z = state.discount_ratio(i, self.number_of_rates);
                results.extend([1.0, x, y, z, x * y, y * z, z * x, x * x, y * y, z * z]);
            }
        }
    }
}

impl MarketModelBasisSystem for SwapForwardBasisSystem {
    fn boxed_clone(&self) -> Box<dyn MarketModelBasisSystem> {
        Box::new(self.clone())
    }
}

/// What a Bermudan swaption pays when exercised (`QuantLib::BermudanSwaptionExerciseValue`):
/// at each fixing, a payoff on the coterminal swap rate times the swap's annuity.
#[derive(Debug, Clone)]
pub struct BermudanSwaptionExerciseValue {
    payoffs: Vec<Arc<dyn Payoff>>,
    evolution: EvolutionDescription,
    cash_flow: MarketModelCashFlow,
    current_index: Size,
}

impl BermudanSwaptionExerciseValue {
    /// Exercisable into the swap from `rate_times[i]` to the last one with `payoffs[i]`.
    ///
    /// # Errors
    /// Returns an error on invalid rate times, or unless there is one payoff per rate.
    pub fn new(rate_times: &[Time], payoffs: Vec<Arc<dyn Payoff>>) -> Result<Self> {
        ql_require!(
            rate_times.len() >= 2,
            "Rate times must contain at least two values"
        );
        let n = rate_times.len() - 1;
        ql_require!(
            payoffs.len() == n,
            "{n} payoffs needed, {} given",
            payoffs.len()
        );
        Ok(Self {
            payoffs,
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                rate_times[..n].to_vec(),
            )?,
            cash_flow: MarketModelCashFlow::default(),
            current_index: 0,
        })
    }
}

impl MarketModelExerciseValue for BermudanSwaptionExerciseValue {
    fn number_of_exercises(&self) -> Size {
        self.payoffs.len()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.evolution.rate_times().to_vec()
    }
    fn next_step(&mut self, state: &dyn CurveState) {
        let i = self.current_index;
        let payoff = self.payoffs[i].value(state.coterminal_swap_rate(i));
        self.cash_flow = MarketModelCashFlow {
            time_index: i,
            amount: (state.coterminal_swap_annuity(i, i) * payoff).max(0.0),
        };
        self.current_index += 1;
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn is_exercise_time(&self) -> Vec<bool> {
        vec![true; self.payoffs.len()]
    }
    fn value(&self, _current_state: &dyn CurveState) -> MarketModelCashFlow {
        self.cash_flow
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelExerciseValue> {
        Box::new(self.clone())
    }
}

/// Exercises when the coterminal swap rate reaches a per-exercise threshold, the
/// threshold being the optimised parameter (`QuantLib::TriggeredSwapExercise`).
#[derive(Debug, Clone)]
pub struct TriggeredSwapExercise {
    strikes: Vec<Rate>,
    rate_index: Vec<Size>,
    evolution: EvolutionDescription,
    current_step: Size,
}

impl TriggeredSwapExercise {
    /// Creates the rule; `strikes` are the initial thresholds.
    ///
    /// # Errors
    /// Returns an error on invalid times.
    pub fn new(rate_times: &[Time], exercise_times: &[Time], strikes: Vec<Rate>) -> Result<Self> {
        Ok(Self {
            strikes,
            rate_index: rate_indices(rate_times, exercise_times),
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                exercise_times.to_vec(),
            )?,
            current_step: 0,
        })
    }
}

impl MarketModelNodeDataProvider for TriggeredSwapExercise {
    fn number_of_exercises(&self) -> Size {
        self.rate_index.len()
    }
    fn number_of_data(&self) -> Vec<Size> {
        self.number_of_variables()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn next_step(&mut self, _current_state: &dyn CurveState) {
        self.current_step += 1;
    }
    fn reset(&mut self) {
        self.current_step = 0;
    }
    fn is_exercise_time(&self) -> Vec<bool> {
        vec![true; self.rate_index.len()]
    }
    fn values(&self, state: &dyn CurveState, results: &mut Vec<Real>) {
        results.clear();
        results.push(state.coterminal_swap_rate(self.rate_index[self.current_step - 1]));
    }
}

impl ParametricExercise for TriggeredSwapExercise {
    fn number_of_variables(&self) -> Vec<Size> {
        vec![1; self.rate_index.len()]
    }
    fn number_of_parameters(&self) -> Vec<Size> {
        vec![1; self.rate_index.len()]
    }
    fn exercise(&self, _exercise_number: Size, parameters: &[Real], variables: &[Real]) -> bool {
        variables[0] >= parameters[0]
    }
    fn guess(&self, exercise_number: Size) -> Vec<Real> {
        vec![self.strikes[exercise_number]]
    }
}

impl MarketModelParametricExercise for TriggeredSwapExercise {
    fn boxed_clone(&self) -> Box<dyn MarketModelParametricExercise> {
        Box::new(self.clone())
    }
}

/// Exercise strategy from a parametric rule and its optimised parameters
/// (`QuantLib::ParametricExerciseAdapter`).
#[derive(Debug, Clone)]
pub struct ParametricExerciseAdapter {
    exercise: Box<dyn MarketModelParametricExercise>,
    parameters: Vec<Vec<Real>>,
    exercise_times: Vec<Time>,
    is_exercise_time: Vec<bool>,
    variables: Vec<Real>,
    current_step: Size,
    current_exercise: Size,
}

impl ParametricExerciseAdapter {
    /// Wraps `exercise` with `parameters` (one vector per exercise).
    pub fn new(
        exercise: Box<dyn MarketModelParametricExercise>,
        parameters: Vec<Vec<Real>>,
    ) -> Self {
        let is_exercise_time = exercise.is_exercise_time();
        let exercise_times = exercise
            .evolution()
            .evolution_times()
            .iter()
            .zip(&is_exercise_time)
            .filter_map(|(&t, &e)| e.then_some(t))
            .collect();
        Self {
            exercise,
            parameters,
            exercise_times,
            is_exercise_time,
            variables: Vec::new(),
            current_step: 0,
            current_exercise: 0,
        }
    }
}

impl ExerciseStrategy for ParametricExerciseAdapter {
    fn exercise_times(&self) -> Vec<Time> {
        self.exercise_times.clone()
    }
    fn relevant_times(&self) -> Vec<Time> {
        self.exercise.evolution().evolution_times().to_vec()
    }
    fn reset(&mut self) {
        self.exercise.reset();
        self.current_step = 0;
        self.current_exercise = 0;
    }
    fn exercise(&mut self, current_state: &dyn CurveState) -> bool {
        self.exercise.values(current_state, &mut self.variables);
        let i = self.current_exercise - 1;
        ParametricExercise::exercise(
            self.exercise.as_ref(),
            i,
            &self.parameters[i],
            &self.variables,
        )
    }
    fn next_step(&mut self, current_state: &dyn CurveState) {
        self.exercise.next_step(current_state);
        if self.is_exercise_time[self.current_step] {
            self.current_exercise += 1;
        }
        self.current_step += 1;
    }
    fn boxed_clone(&self) -> Box<dyn ExerciseStrategy> {
        Box::new(self.clone())
    }
}

/// Builds one discounter per possible cash-flow time.
fn discounters(times: &[Time], rate_times: &[Time]) -> Result<Vec<MarketModelDiscounter>> {
    times
        .iter()
        .map(|&t| MarketModelDiscounter::new(t, rate_times))
        .collect()
}

/// Longstaff–Schwartz exercise strategy: exercise when the exercise value beats the
/// regressed continuation value (`QuantLib::LongstaffSchwartzExerciseStrategy`).
#[derive(Debug, Clone)]
pub struct LongstaffSchwartzExerciseStrategy {
    basis_system: Box<dyn MarketModelBasisSystem>,
    basis_coefficients: Vec<Vec<Real>>,
    exercise: Box<dyn MarketModelExerciseValue>,
    control: Box<dyn MarketModelExerciseValue>,
    numeraires: Vec<Size>,
    relevant_times: Vec<Time>,
    is_basis_time: Vec<bool>,
    is_rebate_time: Vec<bool>,
    is_control_time: Vec<bool>,
    exercise_index: Vec<Size>,
    exercise_times: Vec<Time>,
    rebate_discounters: Vec<MarketModelDiscounter>,
    control_discounters: Vec<MarketModelDiscounter>,
    basis_values: Vec<Vec<Real>>,
    current_index: Size,
    principal_in_numeraire_portfolio: Real,
    new_principal: Real,
}

impl LongstaffSchwartzExerciseStrategy {
    /// Creates the strategy from regression coefficients (one vector per exercise).
    ///
    /// # Errors
    /// Returns an error if `numeraires` is incompatible with `evolution` or the times of
    /// the components are not on its grid.
    pub fn new(
        basis_system: Box<dyn MarketModelBasisSystem>,
        basis_coefficients: Vec<Vec<Real>>,
        evolution: &EvolutionDescription,
        numeraires: Vec<Size>,
        exercise: Box<dyn MarketModelExerciseValue>,
        control: Box<dyn MarketModelExerciseValue>,
    ) -> Result<Self> {
        check_compatibility(evolution, &numeraires)?;
        let relevant_times = evolution.evolution_times().to_vec();
        let is_basis_time =
            is_in_subset(&relevant_times, basis_system.evolution().evolution_times())?;
        let is_rebate_time = is_in_subset(&relevant_times, exercise.evolution().evolution_times())?;
        let is_control_time = is_in_subset(&relevant_times, control.evolution().evolution_times())?;
        let flags = exercise.is_exercise_time();
        let mut exercise_index = Vec::with_capacity(relevant_times.len());
        let mut exercise_times = Vec::new();
        let mut flag = flags.iter();
        for (i, &t) in relevant_times.iter().enumerate() {
            exercise_index.push(exercise_times.len());
            if is_rebate_time[i] && *flag.next().unwrap_or(&false) {
                exercise_times.push(t);
            }
        }
        let rate_times = evolution.rate_times();
        Ok(Self {
            rebate_discounters: discounters(&exercise.possible_cash_flow_times(), rate_times)?,
            control_discounters: discounters(&control.possible_cash_flow_times(), rate_times)?,
            basis_values: basis_system
                .number_of_data()
                .into_iter()
                .map(Vec::with_capacity)
                .collect(),
            basis_system,
            basis_coefficients,
            exercise,
            control,
            numeraires,
            relevant_times,
            is_basis_time,
            is_rebate_time,
            is_control_time,
            exercise_index,
            exercise_times,
            current_index: 0,
            principal_in_numeraire_portfolio: 1.0,
            new_principal: 1.0,
        })
    }
}

impl ExerciseStrategy for LongstaffSchwartzExerciseStrategy {
    fn exercise_times(&self) -> Vec<Time> {
        self.exercise_times.clone()
    }
    fn relevant_times(&self) -> Vec<Time> {
        self.relevant_times.clone()
    }
    fn reset(&mut self) {
        self.exercise.reset();
        self.control.reset();
        self.basis_system.reset();
        self.current_index = 0;
        self.principal_in_numeraire_portfolio = 1.0;
        self.new_principal = 1.0;
    }
    fn exercise(&mut self, current_state: &dyn CurveState) -> bool {
        let step = self.current_index - 1;
        let exercise_index = self.exercise_index[step];
        let numeraire = self.numeraires[step];
        let in_numeraire = |cf: MarketModelCashFlow, discounters: &[MarketModelDiscounter]| {
            cf.amount * discounters[cf.time_index].numeraire_bonds(current_state, numeraire)
                / self.principal_in_numeraire_portfolio
        };
        let exercise_value =
            in_numeraire(self.exercise.value(current_state), &self.rebate_discounters);
        let control_value =
            in_numeraire(self.control.value(current_state), &self.control_discounters);
        let basis = &mut self.basis_values[exercise_index];
        self.basis_system.values(current_state, basis);
        let continuation_value = self.basis_coefficients[exercise_index]
            .iter()
            .zip(basis.iter())
            .fold(control_value, |acc, (a, b)| acc + a * b);
        exercise_value >= continuation_value
    }
    fn next_step(&mut self, current_state: &dyn CurveState) {
        let i = self.current_index;
        self.principal_in_numeraire_portfolio = self.new_principal;
        if self.is_rebate_time[i] {
            self.exercise.next_step(current_state);
        }
        if self.is_control_time[i] {
            self.control.next_step(current_state);
        }
        if self.is_basis_time[i] {
            self.basis_system.next_step(current_state);
        }
        if i + 1 < self.numeraires.len() {
            self.new_principal *=
                current_state.discount_ratio(self.numeraires[i], self.numeraires[i + 1]);
        }
        self.current_index += 1;
    }
    fn boxed_clone(&self) -> Box<dyn ExerciseStrategy> {
        Box::new(self.clone())
    }
}

/// Simulates `number_of_paths` paths of a single `product`, recording at each exercise of
/// `rebate` the exercise value, the `data_provider` variables, the `control` value and the
/// product cash flows up to the next exercise, all in numeraire units
/// (`QuantLib::collectNodeData`).
///
/// The result has one entry per exercise plus a first one for the cash flows before the
/// first exercise; each holds one [`NodeData`] per path.
///
/// # Errors
/// Returns an error if the product is not single, its times are off the rate grid, or the
/// evolver fails.
pub fn collect_node_data(
    evolver: &mut dyn MarketModelEvolver,
    product: &mut dyn MarketModelMultiProduct,
    data_provider: &mut dyn MarketModelNodeDataProvider,
    rebate: &mut dyn MarketModelExerciseValue,
    control: &mut dyn MarketModelExerciseValue,
    number_of_paths: Size,
) -> Result<Vec<Vec<NodeData>>> {
    ql_require!(
        product.number_of_products() == 1,
        "a single product is required"
    );
    let mut number_cash_flows = vec![0];
    let mut cash_flows = vec![vec![
        MarketModelCashFlow::default();
        product.max_number_of_cash_flows_per_product_per_step()
    ]];
    let evolution = product.evolution().clone();
    let rate_times = evolution.rate_times();
    let product_discounters = discounters(&product.possible_cash_flow_times(), rate_times)?;
    let rebate_discounters = discounters(&rebate.possible_cash_flow_times(), rate_times)?;
    let control_discounters = discounters(&control.possible_cash_flow_times(), rate_times)?;
    let numeraires = evolver.numeraires().to_vec();
    let evolution_times = evolution.evolution_times();
    let is_product_time = vec![true; evolution_times.len()];
    let is_rebate_time = is_in_subset(evolution_times, rebate.evolution().evolution_times())?;
    let is_control_time = is_in_subset(evolution_times, control.evolution().evolution_times())?;
    let is_basis_time = is_in_subset(evolution_times, data_provider.evolution().evolution_times())?;
    let flags = rebate.is_exercise_time();
    let mut flag = flags.iter();
    let is_exercise_time: Vec<bool> = is_rebate_time
        .iter()
        .map(|&r| r && *flag.next().unwrap_or(&false))
        .collect();
    let exercises = is_exercise_time.iter().filter(|&&b| b).count();

    let mut collected = vec![vec![NodeData::default(); number_of_paths]; exercises + 1];
    let mut basis_buf = Vec::with_capacity(16);
    for path in 0..number_of_paths {
        evolver.start_new_path()?;
        product.reset();
        rebate.reset();
        control.reset();
        data_provider.reset();
        let mut principal = 1.0;
        let mut done = false;
        let mut next_exercise = 0;
        collected[0][path].cumulated_cash_flows = 0.0;
        while !done {
            let step = evolver.current_step();
            evolver.advance_step()?;
            let state = evolver.current_state();
            let numeraire = numeraires[step];
            if is_rebate_time[step] {
                rebate.next_step(state);
            }
            if is_control_time[step] {
                control.next_step(state);
            }
            if is_basis_time[step] {
                data_provider.next_step(state);
            }
            if is_exercise_time[step] {
                let data = &mut collected[next_exercise + 1][path];
                let ev = rebate.value(state);
                data.exercise_value = ev.amount
                    * rebate_discounters[ev.time_index].numeraire_bonds(state, numeraire)
                    / principal;
                data_provider.values(state, &mut basis_buf);
                data.values.copy_from_slice_or_assign(&basis_buf);
                let cv = control.value(state);
                data.control_value = cv.amount
                    * control_discounters[cv.time_index].numeraire_bonds(state, numeraire)
                    / principal;
                data.cumulated_cash_flows = 0.0;
                data.is_valid = true;
                next_exercise += 1;
            }
            if is_product_time[step] {
                done = product.next_time_step(state, &mut number_cash_flows, &mut cash_flows);
                let node = &mut collected[next_exercise][path];
                for cf in &cash_flows[0][..number_cash_flows[0]] {
                    node.cumulated_cash_flows += cf.amount
                        * product_discounters[cf.time_index].numeraire_bonds(state, numeraire)
                        / principal;
                }
            }
            if !done {
                principal *= state.discount_ratio(numeraire, numeraires[step + 1]);
            }
        }
        for node in &mut collected[next_exercise + 1..] {
            let data = &mut node[path];
            data.exercise_value = 0.0;
            data.control_value = 0.0;
            data.cumulated_cash_flows = 0.0;
            data.is_valid = false;
        }
    }
    Ok(collected)
}
