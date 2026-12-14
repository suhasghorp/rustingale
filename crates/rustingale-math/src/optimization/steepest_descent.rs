//! Steepest-descent optimizer matching `ql/math/optimization/steepestdescent.{hpp,cpp}`.

use crate::array::Array;
use crate::optimization::armijo::ArmijoLineSearch;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::line_search::LineSearch;
use crate::optimization::line_search_based_method::{
    LineSearchBasedMethod, minimize_with_line_search,
};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{Real, Result};

/// Multi-dimensional steepest-descent optimizer (`QuantLib::SteepestDescent`).
pub struct SteepestDescent {
    line_search: Box<dyn LineSearch>,
}

impl std::fmt::Debug for SteepestDescent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SteepestDescent").finish_non_exhaustive()
    }
}

impl Default for SteepestDescent {
    fn default() -> Self {
        Self::new(None)
    }
}

impl SteepestDescent {
    /// Creates a `SteepestDescent` optimizer with an optional [`LineSearch`]
    /// (defaults to [`ArmijoLineSearch`]).
    pub fn new(line_search: Option<Box<dyn LineSearch>>) -> Self {
        Self {
            line_search: line_search.unwrap_or_else(|| Box::new(ArmijoLineSearch::default())),
        }
    }
}

impl LineSearchBasedMethod for SteepestDescent {
    fn get_updated_direction(
        &mut self,
        _problem: &Problem<'_>,
        _gold2: Real,
        _old_gradient: &Array,
    ) -> Array {
        -self.line_search.last_gradient()
    }

    fn line_search_mut(&mut self) -> &mut dyn LineSearch {
        &mut *self.line_search
    }
}

impl OptimizationMethod for SteepestDescent {
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        minimize_with_line_search(self, problem, end_criteria)
    }
}
