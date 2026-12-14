//! Abstract optimization method trait matching `ql/math/optimization/method.hpp`.

use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::problem::Problem;
use rustingale_core::Result;

/// Abstract interface for multi-dimensional constrained optimization algorithms
/// (`QuantLib::OptimizationMethod`).
pub trait OptimizationMethod: Send + Sync {
    /// Minimizes the given [`Problem`] subject to `end_criteria`.
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType>;
}
