//! Caps and floors on short-rate trees
//! (`ql/pricingengines/capfloor/{treecapfloorengine,discretizedcapfloor}.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Rate, Real, Result, Size, Time, close_enough};
use rustingale_instruments::{CapFloor, CapFloorResults, CapFloorType, Instrument, PricingEngine};
use rustingale_math::Array;
use rustingale_methods::lattices::{
    AssetState, DiscretizedAsset, DiscretizedDiscountBond, Lattice,
};
use rustingale_models::{ShortRateModel, TermStructureConsistentModel};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, DayCounter, TimeGrid};

use crate::lattice_steps::LatticeSteps;

/// One optionlet as a tree sees it.
#[derive(Debug, Clone, Copy)]
struct TimedOptionlet {
    start: Time,
    end: Time,
    accrual: Time,
    /// Nominal times gearing.
    notional: Real,
    /// The fixing, for an optionlet whose period has begun.
    forward: Option<Rate>,
    cap_rate: Option<Rate>,
    /// The floor strike, and the side the floorlet is on: short in a collar.
    floor_rate: Option<(Rate, Real)>,
}

/// A cap, floor or collar on a lattice (`QuantLib::DiscretizedCapFloor`).
///
/// An optionlet is an option on a zero-coupon bond expiring when its period
/// begins. One whose period has begun pays a known amount at its end.
pub struct DiscretizedCapFloor {
    state: AssetState,
    lattice: Arc<dyn Lattice>,
    optionlets: Vec<TimedOptionlet>,
}

impl std::fmt::Debug for DiscretizedCapFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscretizedCapFloor")
            .field("time", &self.state.time)
            .field("optionlets", &self.optionlets)
            .finish_non_exhaustive()
    }
}

/// The optionlets still to be paid, timed from `reference_date`.
fn timed_optionlets(
    cap_floor: &CapFloor,
    reference_date: Date,
    day_counter: &DayCounter,
    evaluation_date: Date,
) -> Result<Vec<TimedOptionlet>> {
    let floor_side = match cap_floor.cap_floor_type() {
        CapFloorType::Collar => -1.0,
        CapFloorType::Cap | CapFloorType::Floor => 1.0,
    };
    Ok(cap_floor
        .optionlets(evaluation_date)?
        .into_iter()
        .map(|o| TimedOptionlet {
            start: day_counter.year_fraction(reference_date, o.start_date),
            end: day_counter.year_fraction(reference_date, o.end_date),
            accrual: o.accrual_time,
            notional: o.nominal * o.gearing,
            forward: o.forward,
            cap_rate: o.cap_rate,
            floor_rate: o.floor_rate.map(|k| (k, floor_side)),
        })
        .filter(|o| o.end >= 0.0)
        .collect())
}

impl DiscretizedCapFloor {
    /// `cap_floor` on `lattice`, timed from `reference_date` on
    /// `day_counter`, with the fixings known as of `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if a fixing is missing.
    pub fn new(
        cap_floor: &CapFloor,
        reference_date: Date,
        day_counter: &DayCounter,
        evaluation_date: Date,
        lattice: Arc<dyn Lattice>,
    ) -> Result<Self> {
        Ok(Self::on(
            timed_optionlets(cap_floor, reference_date, day_counter, evaluation_date)?,
            lattice,
        ))
    }

    fn on(optionlets: Vec<TimedOptionlet>, lattice: Arc<dyn Lattice>) -> Self {
        Self {
            state: AssetState::default(),
            lattice,
            optionlets,
        }
    }

    fn is_on_time(&self, t: Time) -> Result<bool> {
        let grid = self.lattice.time_grid();
        Ok(close_enough(grid[grid.index(t)?], self.state.time))
    }
}

impl DiscretizedAsset for DiscretizedCapFloor {
    fn state(&self) -> &AssetState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }

    fn reset(&mut self, size: Size) -> Result<()> {
        self.state.values = Array::new(size);
        self.adjust_values()
    }

    fn mandatory_times(&self) -> Vec<Time> {
        mandatory_times(&self.optionlets).collect()
    }

    fn pre_adjust_values_impl(&mut self) -> Result<()> {
        for i in 0..self.optionlets.len() {
            let o = self.optionlets[i];
            if o.start < 0.0 || !self.is_on_time(o.start)? {
                continue;
            }
            let mut bond = DiscretizedDiscountBond::default();
            self.lattice.initialize(&mut bond, o.end)?;
            self.lattice.rollback(&mut bond, self.state.time)?;
            for (value, &discount) in self.state.values.iter_mut().zip(bond.state().values.iter()) {
                if let Some(strike) = o.cap_rate {
                    *value += o.notional * (1.0 - (1.0 + strike * o.accrual) * discount).max(0.0);
                }
                if let Some((strike, side)) = o.floor_rate {
                    *value +=
                        side * o.notional * ((1.0 + strike * o.accrual) * discount - 1.0).max(0.0);
                }
            }
        }
        Ok(())
    }

    fn post_adjust_values_impl(&mut self) -> Result<()> {
        for i in 0..self.optionlets.len() {
            let o = self.optionlets[i];
            if o.start >= 0.0 || !self.is_on_time(o.end)? {
                continue;
            }
            let fixing = o.forward.ok_or_else(|| {
                QlError::MissingData("no fixing for an optionlet still to be paid".into())
            })?;
            let caplet = o.cap_rate.map_or(0.0, |k| (fixing - k).max(0.0));
            let floorlet = o
                .floor_rate
                .map_or(0.0, |(k, side)| side * (k - fixing).max(0.0));
            let payoff = (caplet + floorlet) * o.accrual * o.notional;
            for value in &mut self.state.values {
                *value += payoff;
            }
        }
        Ok(())
    }
}

fn mandatory_times(optionlets: &[TimedOptionlet]) -> impl Iterator<Item = Time> {
    optionlets
        .iter()
        .flat_map(|o| [o.start, o.end])
        .filter(|&t| t >= 0.0)
}

/// Prices caps, floors and collars on a short-rate model's tree
/// (`QuantLib::TreeCapFloorEngine`).
///
/// C++ cannot price one whose first period has begun: it asks the tree for a
/// negative time. Here that optionlet pays its known amount.
#[derive(Clone)]
pub struct TreeCapFloorEngine {
    model: Arc<dyn ShortRateModel>,
    steps: LatticeSteps,
    term_structure: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for TreeCapFloorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeCapFloorEngine")
            .field("steps", &self.steps)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl TreeCapFloorEngine {
    /// An engine on `model`'s tree with at least `time_steps` steps, timed
    /// on the model's term structure.
    pub fn new<M>(model: Arc<M>, time_steps: Size, evaluation_date: Date) -> Self
    where
        M: ShortRateModel + TermStructureConsistentModel + 'static,
    {
        let term_structure = Arc::clone(model.term_structure());
        Self::with_term_structure(model, time_steps, term_structure, evaluation_date)
    }

    /// An engine on a model without its own term structure, timed on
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
    /// at which each period begins and ends.
    #[must_use]
    pub fn with_time_grid(mut self, time_grid: TimeGrid) -> Self {
        self.steps = LatticeSteps::On(time_grid);
        self
    }
}

impl PricingEngine<CapFloor> for TreeCapFloorEngine {
    type Results = CapFloorResults;

    fn calculate(&self, cap_floor: &CapFloor) -> Result<CapFloorResults> {
        if cap_floor.is_expired(self.evaluation_date)? {
            return Ok(CapFloorResults::default());
        }
        let optionlets = timed_optionlets(
            cap_floor,
            self.term_structure.reference_date(),
            self.term_structure.day_counter(),
            self.evaluation_date,
        )?;
        let times = || mandatory_times(&optionlets);
        let (Some(first), Some(last)) = (times().reduce(Time::min), times().reduce(Time::max))
        else {
            return Ok(CapFloorResults::default());
        };
        let lattice = self.model.tree(&self.steps.grid(times())?)?;
        let mut asset = DiscretizedCapFloor::on(optionlets, Arc::clone(&lattice));
        lattice.initialize(&mut asset, last)?;
        lattice.rollback(&mut asset, first)?;
        Ok(CapFloorResults {
            value: lattice.present_value(&asset)?,
            ..CapFloorResults::default()
        })
    }
}
