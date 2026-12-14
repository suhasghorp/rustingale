//! Projected cost function matching `ql/math/optimization/projectedcostfunction.{hpp,cpp}`.

use crate::array::Array;
use crate::optimization::cost_function::CostFunction;
use crate::optimization::projection::Projection;
use rustingale_core::{Real, Result};

/// Proxy [`CostFunction`] depending only on the free subset of parameters defined by a
/// [`Projection`] (`QuantLib::ProjectedCostFunction`).
pub struct ProjectedCostFunction<'a> {
    cost_function: &'a dyn CostFunction,
    projection: Projection,
}

impl std::fmt::Debug for ProjectedCostFunction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectedCostFunction")
            .field("projection", &self.projection)
            .finish_non_exhaustive()
    }
}

impl<'a> ProjectedCostFunction<'a> {
    /// Creates a `ProjectedCostFunction` from a base cost function, parameter values, and mask.
    pub fn new(
        cost_function: &'a dyn CostFunction,
        parameter_values: &Array,
        fix_parameters: Vec<bool>,
    ) -> Result<Self> {
        let projection = Projection::new(parameter_values, fix_parameters)?;
        Ok(Self {
            cost_function,
            projection,
        })
    }

    /// Creates a `ProjectedCostFunction` from a base cost function and an existing [`Projection`].
    pub const fn with_projection(
        cost_function: &'a dyn CostFunction,
        projection: Projection,
    ) -> Self {
        Self {
            cost_function,
            projection,
        }
    }

    /// Returns a reference to the underlying [`Projection`].
    pub const fn projection(&self) -> &Projection {
        &self.projection
    }
}

impl CostFunction for ProjectedCostFunction<'_> {
    fn value(&self, free_parameters: &Array) -> Result<Real> {
        let full = self.projection.include(free_parameters)?;
        self.cost_function.value(&full)
    }

    fn values(&self, free_parameters: &Array) -> Result<Array> {
        let full = self.projection.include(free_parameters)?;
        self.cost_function.values(&full)
    }
}
