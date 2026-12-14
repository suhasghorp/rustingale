//! Dispatch of a virtual power plant
//! (`ql/experimental/finitedifferences/fdmvppstepcondition.{hpp,cpp}`,
//! `fdmvppstartlimitstepcondition.{hpp,cpp}` and
//! `fdmvppstepconditionfactory.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_methods::finitedifferences::{FdmInnerValueCalculator, FdmMesher, StepCondition};

use super::VppTerms;

/// The prices a plant is dispatched on.
#[derive(Clone)]
pub struct VppPrices {
    /// The fuel's price.
    pub fuel: Arc<dyn FdmInnerValueCalculator>,
    /// The power's price less that of the fuel burnt for it.
    pub spark_spread: Arc<dyn FdmInnerValueCalculator>,
    /// Cost added to each unit of fuel, such as emission rights.
    pub fuel_cost_addon: Real,
}

impl std::fmt::Debug for VppPrices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VppPrices")
            .field("fuel_cost_addon", &self.fuel_cost_addon)
            .finish_non_exhaustive()
    }
}

/// At each step, pays the spark spread of a period's generation and moves
/// the plant to its best next state
/// (`QuantLib::FdmVPPStartLimitStepCondition`).
///
/// One direction of the mesh holds the plant's state. The first `t_min_up`
/// states are the periods since the start at minimum load, the next
/// `t_min_up` those at maximum load and the last `t_min_down` the periods
/// since the stop. With a limit of starts the states repeat for each number
/// of starts left.
#[derive(Debug, Clone)]
pub struct FdmVppStepCondition {
    terms: VppTerms,
    prices: VppPrices,
    mesher: MesherDirection,
}

#[derive(Clone)]
struct MesherDirection {
    mesher: Arc<dyn FdmMesher>,
    direction: Size,
}

impl std::fmt::Debug for MesherDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MesherDirection")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmVppStepCondition {
    /// Condition of a plant with `terms` on `mesher`, whose direction
    /// `state_direction` has the plant's states.
    ///
    /// # Errors
    /// Returns an error if that direction does not have
    /// [`Self::number_of_states`] points.
    pub fn new(
        terms: VppTerms,
        prices: VppPrices,
        mesher: Arc<dyn FdmMesher>,
        state_direction: Size,
    ) -> Result<Self> {
        ql_require!(
            terms.t_min_up > 0 && terms.t_min_down > 0,
            "VPP t_min_up and t_min_down must be positive"
        );
        ql_require!(
            mesher.layout().dim().get(state_direction) == Some(&Self::number_of_states(&terms)),
            "mesher does not fit to vpp arguments"
        );
        Ok(Self {
            terms,
            prices,
            mesher: MesherDirection {
                mesher,
                direction: state_direction,
            },
        })
    }

    /// The number of states of a plant with `terms`.
    #[must_use]
    pub fn number_of_states(terms: &VppTerms) -> Size {
        (2 * terms.t_min_up + terms.t_min_down) * terms.max_starts.map_or(1, |n| n + 1)
    }

    /// What a period in `state` earns at `spark_spread`.
    fn earnings(&self, state: Size, spark_spread: Real) -> Real {
        let VppTerms {
            t_min_up,
            t_min_down,
            p_min,
            p_max,
            heat_rate,
            ..
        } = self.terms;
        let state = state % (2 * t_min_up + t_min_down);
        let load = if state < t_min_up {
            p_min
        } else if state < 2 * t_min_up {
            p_max
        } else {
            return 0.0;
        };
        load * (spark_spread - heat_rate * self.prices.fuel_cost_addon)
    }

    /// The value in each state, given those after the choice of the next.
    fn change_state(&self, fuel_price: Real, next: &[Real]) -> Vec<Real> {
        let VppTerms {
            t_min_up: up,
            t_min_down: down,
            max_starts,
            ..
        } = self.terms;
        let start_up_cost = self.terms.start_up_fix_cost
            + (fuel_price + self.prices.fuel_cost_addon) * self.terms.start_up_fuel;
        let states = 2 * up + down;
        (0..next.len())
            .map(|i| {
                let state = i % states;
                let block = i - state;
                // the states at either load with the same time since the start
                let running = state % up;
                if state < 2 * up {
                    let low = block + running;
                    if running < up - 1 {
                        next[low + 1].max(next[low + up + 1])
                    } else {
                        // free to stop
                        next[low].max(next[low + up]).max(next[block + 2 * up])
                    }
                } else if state < states - 1 {
                    next[i + 1]
                } else {
                    let started = match max_starts {
                        None => 0,
                        Some(_) if block >= states => block - states,
                        // no starts left
                        Some(_) => return next[i],
                    };
                    next[i].max(next[started].max(next[started + up]) - start_up_cost)
                }
            })
            .collect()
    }
}

impl StepCondition for FdmVppStepCondition {
    /// Applied at any time: the caller picks the exercise times.
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        let MesherDirection { mesher, direction } = &self.mesher;
        let layout = mesher.layout();
        ql_require!(layout.size() == a.len(), "inconsistent array dimensions");
        let states = layout.dim()[*direction];
        let spacing = layout.spacing()[*direction];
        for iter in layout {
            let spark_spread = self.prices.spark_spread.inner_value(&iter, t)?;
            a[iter.index()] += self.earnings(iter.coordinates()[*direction], spark_spread);
        }
        for iter in layout {
            if iter.coordinates()[*direction] == 0 {
                let origin = iter.index();
                let next: Vec<Real> = (0..states).map(|i| a[origin + i * spacing]).collect();
                let fuel_price = self.prices.fuel.inner_value(&iter, t)?;
                for (i, value) in self.change_state(fuel_price, &next).into_iter().enumerate() {
                    a[origin + i * spacing] = value;
                }
            }
        }
        Ok(())
    }
}
