//! Step condition of a storage option
//! (`ql/methods/finitedifferences/stepconditions/fdmsimplestoragecondition.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Time, ql_require};
use rustingale_math::Array;

use super::meshers::FdmMesher;
use super::schemes::FdmInnerValueCalculator;
use super::tridiagonal_operator::StepCondition;

/// At each exercise time, buys or sells up to the change rate where that is
/// better than waiting (`QuantLib::FdmSimpleStorageCondition`).
///
/// The second direction of the 2-D mesh is the storage's content. The value
/// is linear between its points.
#[derive(Clone)]
pub struct FdmSimpleStorageCondition {
    exercise_times: Vec<Time>,
    mesher: Arc<dyn FdmMesher>,
    calculator: Arc<dyn FdmInnerValueCalculator>,
    change_rate: Real,
    /// The contents of the mesh.
    loads: Vec<Real>,
}

impl std::fmt::Debug for FdmSimpleStorageCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmSimpleStorageCondition")
            .field("exercise_times", &self.exercise_times)
            .field("change_rate", &self.change_rate)
            .finish_non_exhaustive()
    }
}

impl FdmSimpleStorageCondition {
    /// Condition trading at `calculator`'s inner value at each of the
    /// `exercise_times`.
    ///
    /// # Errors
    /// Returns an error if `mesher` is not 2-D.
    pub fn new(
        exercise_times: Vec<Time>,
        mesher: Arc<dyn FdmMesher>,
        calculator: Arc<dyn FdmInnerValueCalculator>,
        change_rate: Real,
    ) -> Result<Self> {
        let layout = mesher.layout();
        ql_require!(layout.dim().len() == 2, "2-D mesher required");
        let locations = mesher.locations(1);
        let spacing = layout.spacing()[1];
        let loads = (0..layout.dim()[1])
            .map(|i| locations[i * spacing])
            .collect();
        Ok(Self {
            exercise_times,
            mesher,
            calculator,
            change_rate,
            loads,
        })
    }

    /// The value at `load`, linear between those at the mesh's loads.
    fn interpolate(&self, values: &[Real], load: Real) -> Real {
        let y = &self.loads;
        let i = y.partition_point(|&y| y <= load).clamp(1, y.len() - 1);
        let weight = (load - y[i - 1]) / (y[i] - y[i - 1]);
        (1.0 - weight) * values[i - 1] + weight * values[i]
    }
}

impl StepCondition for FdmSimpleStorageCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        // a tolerance, as the stopping times are merged with `close`
        if !self.exercise_times.iter().any(|e| (e - t).abs() < 1.0e-12) {
            return Ok(());
        }
        let layout = self.mesher.layout();
        ql_require!(layout.size() == a.len(), "inconsistent array dimensions");
        let (nx, ny) = (layout.dim()[0], layout.dim()[1]);
        // the values at each price, over the loads
        let columns: Vec<Vec<Real>> = (0..nx)
            .map(|i| (0..ny).map(|j| a[i + j * nx]).collect())
            .collect();
        layout.try_for_each_point(|iter| {
            let values = &columns[iter.coordinates()[0]];
            let load = self.loads[iter.coordinates()[1]];
            let price = self.calculator.inner_value(iter, t)?;
            let low = load - (load - self.loads[0]).min(self.change_rate);
            let high = load + (self.loads[ny - 1] - load).min(self.change_rate);
            let traded = |to: Real| self.interpolate(values, to) - (to - load) * price;

            // the value is piecewise linear in the trade: its largest value
            // is at an end or at a point of the mesh
            let i = iter.index();
            let best = a[i].max(traded(low)).max(traded(high));
            a[i] = self
                .loads
                .iter()
                .zip(values)
                .skip_while(|(to, _)| **to <= low)
                .take_while(|(to, _)| **to < high)
                .map(|(to, value)| value - (to - load) * price)
                .fold(best, Real::max);
            Ok(())
        })?;
        Ok(())
    }
}
