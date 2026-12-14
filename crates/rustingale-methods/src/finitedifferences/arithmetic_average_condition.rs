//! Step condition that folds a fixing into a running arithmetic average
//! (`ql/methods/finitedifferences/stepconditions/fdmarithmeticaveragecondition.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, close, ql_require};
use rustingale_math::Array;
use rustingale_math::interpolations::MonotonicCubicNaturalSpline;

use super::meshers::FdmMesher;
use super::tridiagonal_operator::StepCondition;

/// At each fixing time, the value at average `A` becomes the value at the
/// average including the new fixing (`QuantLib::FdmArithmeticAverageCondition`).
///
/// The mesh is 2-D: `ln S` along `equity_direction` and `ln A` along the
/// other. With `k` fixings so far (past ones included), the value at node
/// `(S, A)` is read, by a monotonic natural cubic spline in `A` that
/// extrapolates, at `((k - 1) A + S) / k`.
#[derive(Clone)]
pub struct FdmArithmeticAverageCondition {
    spots: Vec<Real>,
    averages: Vec<Real>,
    average_times: Vec<Time>,
    past_fixings: Size,
    size: Size,
    spot_spacing: Size,
    average_spacing: Size,
}

impl std::fmt::Debug for FdmArithmeticAverageCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmArithmeticAverageCondition")
            .field("average_times", &self.average_times)
            .field("past_fixings", &self.past_fixings)
            .finish_non_exhaustive()
    }
}

impl FdmArithmeticAverageCondition {
    /// Condition fixing at `average_times`, after `past_fixings` fixings.
    ///
    /// # Errors
    /// Returns an error if `mesher` is not 2-D or `equity_direction` is
    /// neither 0 nor 1.
    pub fn new(
        average_times: Vec<Time>,
        past_fixings: Size,
        mesher: &Arc<dyn FdmMesher>,
        equity_direction: Size,
    ) -> Result<Self> {
        let layout = mesher.layout();
        ql_require!(layout.dim().len() == 2, "2D allowed only");
        ql_require!(equity_direction <= 1, "equityDirection has to be 0 or 1");
        let average_direction = 1 - equity_direction;
        let axis = |direction: Size| -> Vec<Real> {
            let locations = mesher.locations(direction);
            let spacing = layout.spacing()[direction];
            (0..layout.dim()[direction])
                .map(|i| locations[i * spacing].exp())
                .collect()
        };
        Ok(Self {
            spots: axis(equity_direction),
            averages: axis(average_direction),
            average_times,
            past_fixings,
            size: layout.size(),
            spot_spacing: layout.spacing()[equity_direction],
            average_spacing: layout.spacing()[average_direction],
        })
    }
}

impl StepCondition for FdmArithmeticAverageCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(self.size == a.len(), "inconsistent array dimensions");
        let Some(first) = self.average_times.iter().position(|&s| close(s, t)) else {
            return Ok(());
        };
        // a date given more than once fixes more than once
        let fixings_now = self.average_times.iter().filter(|&&s| close(s, t)).count() as Real;
        let fixings = (first + 1 + self.past_fixings) as Real;
        let (old_weight, new_weight) = ((fixings - fixings_now) / fixings, fixings_now / fixings);

        let before = a.clone();
        let mut row = vec![0.0; self.averages.len()];
        for (i, &spot) in self.spots.iter().enumerate() {
            let index = |j: Size| i * self.spot_spacing + j * self.average_spacing;
            for (j, value) in row.iter_mut().enumerate() {
                *value = before[index(j)];
            }
            let mut spline = MonotonicCubicNaturalSpline::new(self.averages.clone(), row.clone())?;
            spline.enable_extrapolation();
            for (j, &average) in self.averages.iter().enumerate() {
                a[index(j)] = spline.value(old_weight * average + new_weight * spot)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::finitedifferences::{FdmMesherComposite, Uniform1dMesher};

    const SPOTS: (Real, Real, Size) = (80.0, 120.0, 5);
    const AVERAGES: (Real, Real, Size) = (70.0, 130.0, 6);

    fn log_mesher((low, high, size): (Real, Real, Size)) -> Arc<Uniform1dMesher> {
        Arc::new(Uniform1dMesher::new(low.ln(), high.ln(), size).unwrap())
    }

    /// The mesh with the spot along `equity_direction`.
    fn mesher(equity_direction: Size) -> Arc<dyn FdmMesher> {
        let (spot, average) = (log_mesher(SPOTS), log_mesher(AVERAGES));
        Arc::new(if equity_direction == 0 {
            FdmMesherComposite::from_2d(spot, average).unwrap()
        } else {
            FdmMesherComposite::from_2d(average, spot).unwrap()
        })
    }

    /// `f(S, A)` on every node.
    fn on_mesh(
        mesher: &Arc<dyn FdmMesher>,
        equity_direction: Size,
        f: impl Fn(Real, Real) -> Real,
    ) -> Array {
        let (spots, averages) = (
            mesher.locations(equity_direction),
            mesher.locations(1 - equity_direction),
        );
        Array::from_vec(
            spots
                .as_slice()
                .iter()
                .zip(averages.as_slice())
                .map(|(s, a)| f(s.exp(), a.exp()))
                .collect(),
        )
    }

    /// A value linear in the average is moved exactly: the spline is
    /// natural, so it reproduces straight lines, beyond the grid too.
    #[test]
    fn folds_fixings_into_the_average() {
        for equity_direction in [0, 1] {
            let mesher = mesher(equity_direction);
            // fixings at 0.25 (one) and 0.5 (twice), after 2 past fixings
            let condition = FdmArithmeticAverageCondition::new(
                vec![0.25, 0.5, 0.5],
                2,
                &mesher,
                equity_direction,
            )
            .unwrap();
            let start = on_mesh(&mesher, equity_direction, |_, a| 2.0 * a - 50.0);

            let mut values = start.clone();
            condition.apply_to(&mut values, 0.75).unwrap();
            assert_eq!(values, start, "no fixing at 0.75");

            for (t, fixings, new) in [(0.25, 3.0, 1.0), (0.5, 4.0, 2.0)] {
                let mut values = start.clone();
                condition.apply_to(&mut values, t).unwrap();
                let expected = on_mesh(&mesher, equity_direction, |s, a| {
                    2.0 * ((fixings - new) / fixings * a + new / fixings * s) - 50.0
                });
                for (v, e) in values.as_slice().iter().zip(expected.as_slice()) {
                    assert!(
                        (v - e).abs() < 1e-10,
                        "direction {equity_direction}, t={t}: {v} vs {e}"
                    );
                }
            }
        }
        let debug = format!(
            "{:?}",
            FdmArithmeticAverageCondition::new(vec![0.5], 1, &mesher(0), 0).unwrap()
        );
        assert!(debug.contains("past_fixings: 1"), "{debug}");
    }

    #[test]
    fn refuses_bad_meshes_and_arrays() {
        let one_d: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(log_mesher(SPOTS)).unwrap());
        let err = |r: Result<FdmArithmeticAverageCondition>| r.unwrap_err().to_string();
        assert!(
            err(FdmArithmeticAverageCondition::new(vec![0.5], 0, &one_d, 0))
                .contains("2D allowed only")
        );
        assert!(
            err(FdmArithmeticAverageCondition::new(
                vec![0.5],
                0,
                &mesher(0),
                2
            ))
            .contains("equityDirection has to be 0 or 1")
        );
        let condition = FdmArithmeticAverageCondition::new(vec![0.5], 0, &mesher(0), 0).unwrap();
        let mut short = Array::new(3);
        assert!(
            condition
                .apply_to(&mut short, 0.5)
                .unwrap_err()
                .to_string()
                .contains("inconsistent array dimensions")
        );
    }
}
