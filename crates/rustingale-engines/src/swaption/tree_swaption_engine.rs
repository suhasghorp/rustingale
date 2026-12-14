//! Swaptions on short-rate trees
//! (`ql/pricingengines/swaption/{treeswaptionengine,discretizedswaption}.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Time, close_enough, ql_require};
use rustingale_instruments::{Instrument, PricingEngine, Swaption, SwaptionResults};
use rustingale_math::Array;
use rustingale_methods::lattices::{AssetState, DiscretizedAsset, Lattice};
use rustingale_models::{
    DiscretizedSwap, ShortRateModel, SwaptionArguments, SwaptionPricer,
    TermStructureConsistentModel,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, ExerciseType, TimeGrid};

use super::pricer_engine::{reject_par_yield_curve, swaption_arguments};
use crate::lattice_steps::LatticeSteps;

/// A swaption on a lattice (`QuantLib::DiscretizedSwaption`): the
/// underlying swap is rolled back alongside and exercised into where it
/// is worth more.
struct DiscretizedSwaption {
    state: AssetState,
    lattice: Arc<dyn Lattice>,
    underlying: DiscretizedSwap,
    exercise_type: ExerciseType,
    exercise_times: Vec<Time>,
    last_payment: Time,
}

impl DiscretizedSwaption {
    fn is_on_time(&self, t: Time) -> Result<bool> {
        let grid = self.lattice.time_grid();
        Ok(close_enough(grid[grid.index(t)?], self.state.time))
    }

    fn apply_exercise_condition(&mut self) -> Result<()> {
        let underlying = &self.underlying.state().values;
        ql_require!(
            underlying.len() == self.state.values.len(),
            "underlying asset size ({}) != option size ({})",
            underlying.len(),
            self.state.values.len()
        );
        for (value, &u) in self.state.values.iter_mut().zip(underlying.iter()) {
            *value = value.max(u);
        }
        Ok(())
    }
}

impl DiscretizedAsset for DiscretizedSwaption {
    fn state(&self) -> &AssetState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }

    fn reset(&mut self, size: Size) -> Result<()> {
        let lattice = Arc::clone(&self.lattice);
        lattice.initialize(&mut self.underlying, self.last_payment)?;
        self.state.values = Array::new(size);
        self.adjust_values()
    }

    fn mandatory_times(&self) -> Vec<Time> {
        let mut times = self.underlying.mandatory_times();
        times.extend(self.exercise_times.iter().copied().filter(|&t| t >= 0.0));
        times
    }

    /// Exercise before the underlying's payments on the same date are
    /// settled (time flows backward).
    fn post_adjust_values_impl(&mut self) -> Result<()> {
        let lattice = Arc::clone(&self.lattice);
        lattice.partial_rollback(&mut self.underlying, self.state.time)?;
        self.underlying.pre_adjust_values()?;
        match self.exercise_type {
            ExerciseType::American => {
                rustingale_core::ql_require!(
                    self.exercise_times.len() >= 2,
                    "American swaption requires at least two exercise dates"
                );
                let t = self.state.time;
                if t >= self.exercise_times[0] && t <= self.exercise_times[1] {
                    self.apply_exercise_condition()?;
                }
            }
            ExerciseType::Bermudan | ExerciseType::European => {
                for i in 0..self.exercise_times.len() {
                    let t = self.exercise_times[i];
                    if t >= 0.0 && self.is_on_time(t)? {
                        self.apply_exercise_condition()?;
                    }
                }
            }
            _ => {
                return Err(rustingale_core::QlError::InvalidArgument(format!(
                    "unsupported exercise type: {:?}",
                    self.exercise_type
                )));
            }
        }
        self.underlying.post_adjust_values()
    }
}

/// Prices swaptions with European, Bermudan or American exercise on a
/// short-rate model's tree (`QuantLib::TreeSwaptionEngine`).
///
/// It is also a [`SwaptionPricer`], to calibrate a model on its tree.
#[derive(Clone)]
pub struct TreeSwaptionEngine {
    model: Arc<dyn ShortRateModel>,
    steps: LatticeSteps,
    term_structure: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for TreeSwaptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeSwaptionEngine")
            .field("steps", &self.steps)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl TreeSwaptionEngine {
    /// An engine on `model`'s tree with at least `time_steps` steps, timed
    /// on the model's term structure.
    pub fn new<M>(model: Arc<M>, time_steps: Size, evaluation_date: Date) -> Self
    where
        M: ShortRateModel + TermStructureConsistentModel + 'static,
    {
        let term_structure = Arc::clone(model.term_structure());
        Self::with_term_structure(model, time_steps, term_structure, evaluation_date)
    }

    /// An engine on a model without its own term structure, or one being
    /// calibrated (an `Arc<RwLock<_>>` is a model too), timed on
    /// `term_structure`.
    pub fn with_term_structure(
        model: Arc<dyn ShortRateModel>,
        time_steps: Size,
        term_structure: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            model,
            steps: LatticeSteps::AtLeast(time_steps),
            term_structure,
            evaluation_date,
        }
    }

    /// The same engine on the tree on `time_grid`, which must have the times
    /// of the swaptions to price.
    #[must_use]
    pub fn with_time_grid(mut self, time_grid: TimeGrid) -> Self {
        self.steps = LatticeSteps::On(time_grid);
        self
    }

    fn price(
        &self,
        args: &SwaptionArguments,
        exercise_type: ExerciseType,
        exercise_dates: &[Date],
    ) -> Result<Real> {
        let reference_date = self.term_structure.reference_date();
        let day_counter = self.term_structure.day_counter();
        let time = |d: Date| day_counter.year_fraction(reference_date, d);

        let snapped = args.snapped(exercise_dates)?;
        let exercise_times: Vec<Time> = exercise_dates.iter().map(|&d| time(d)).collect();
        let last_payment = snapped
            .dates()
            .map(time)
            .fold(Time::NEG_INFINITY, Time::max);
        let grid = self.steps.grid(
            snapped
                .dates()
                .map(time)
                .chain(exercise_times.iter().copied()),
        )?;
        let lattice = self.model.tree(&grid)?;

        let underlying = DiscretizedSwap::with_adjustments(
            &snapped.args,
            reference_date,
            day_counter,
            Arc::clone(&lattice),
            false,
            snapped.fixed_adjustments,
            snapped.floating_adjustments,
        )?;
        let last_exercise = *exercise_times
            .last()
            .ok_or_else(|| QlError::InvalidArgument("no exercise dates".into()))?;
        let next_exercise = exercise_times
            .iter()
            .copied()
            .find(|&t| t >= 0.0)
            .unwrap_or(last_exercise);
        let mut option = DiscretizedSwaption {
            state: AssetState::default(),
            lattice: Arc::clone(&lattice),
            underlying,
            exercise_type,
            exercise_times,
            last_payment,
        };
        lattice.initialize(&mut option, last_exercise)?;
        lattice.rollback(&mut option, next_exercise)?;
        lattice.present_value(&option)
    }
}

impl PricingEngine<Swaption> for TreeSwaptionEngine {
    type Results = SwaptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<SwaptionResults> {
        reject_par_yield_curve(swaption)?;
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(SwaptionResults::default());
        }
        let exercise = swaption.exercise();
        Ok(SwaptionResults {
            value: self.price(
                &swaption_arguments(swaption, self.evaluation_date)?,
                exercise.exercise_type(),
                exercise.dates(),
            )?,
            ..SwaptionResults::default()
        })
    }
}

impl SwaptionPricer for TreeSwaptionEngine {
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        self.price(args, ExerciseType::European, &[args.exercise_date])
    }
}
