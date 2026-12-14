//! Projected constraint matching `ql/math/optimization/projectedconstraint.hpp`.

use crate::array::Array;
use crate::optimization::constraint::Constraint;
use crate::optimization::projection::Projection;
use rustingale_core::Result;
use std::sync::Arc;

/// Constraint restricted to the free subspace of a [`Projection`]
/// (`QuantLib::ProjectedConstraint`).
#[derive(Clone)]
pub struct ProjectedConstraint {
    constraint: Arc<dyn Constraint>,
    projection: Projection,
}

impl std::fmt::Debug for ProjectedConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectedConstraint")
            .field("projection", &self.projection)
            .finish_non_exhaustive()
    }
}

impl ProjectedConstraint {
    /// Creates a `ProjectedConstraint` from a constraint, parameter vector, and fixed-parameter mask.
    pub fn new<C: Constraint + 'static>(
        constraint: C,
        parameter_values: &Array,
        fix_parameters: Vec<bool>,
    ) -> Result<Self> {
        let projection = Projection::new(parameter_values, fix_parameters)?;
        Ok(Self {
            constraint: Arc::new(constraint),
            projection,
        })
    }

    /// Creates a `ProjectedConstraint` from a constraint and an existing [`Projection`].
    pub fn with_projection<C: Constraint + 'static>(constraint: C, projection: Projection) -> Self {
        Self {
            constraint: Arc::new(constraint),
            projection,
        }
    }
}

impl Constraint for ProjectedConstraint {
    fn test(&self, params: &Array) -> bool {
        self.projection
            .include(params)
            .is_ok_and(|full| self.constraint.test(&full))
    }

    fn upper_bound(&self, params: &Array) -> Array {
        match self.projection.include(params) {
            Ok(full) => {
                let ub = self.constraint.upper_bound(&full);
                self.projection.project(&ub).unwrap_or_default()
            }
            Err(_) => Array::default(),
        }
    }

    fn lower_bound(&self, params: &Array) -> Array {
        match self.projection.include(params) {
            Ok(full) => {
                let lb = self.constraint.lower_bound(&full);
                self.projection.project(&lb).unwrap_or_default()
            }
            Err(_) => Array::default(),
        }
    }
}
