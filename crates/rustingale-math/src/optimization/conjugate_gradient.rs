//! Conjugate gradient optimizer matching `ql/math/optimization/conjugategradient.{hpp,cpp}`.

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

/// Fletcher-Reeves conjugate gradient optimizer (`QuantLib::ConjugateGradient`).
pub struct ConjugateGradient {
    line_search: Box<dyn LineSearch>,
}

impl std::fmt::Debug for ConjugateGradient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConjugateGradient").finish_non_exhaustive()
    }
}

impl Default for ConjugateGradient {
    fn default() -> Self {
        Self::new(None)
    }
}

impl ConjugateGradient {
    /// Creates a `ConjugateGradient` optimizer with an optional [`LineSearch`]
    /// (defaults to [`ArmijoLineSearch`]).
    pub fn new(line_search: Option<Box<dyn LineSearch>>) -> Self {
        Self {
            line_search: line_search.unwrap_or_else(|| Box::new(ArmijoLineSearch::default())),
        }
    }
}

impl LineSearchBasedMethod for ConjugateGradient {
    fn get_updated_direction(
        &mut self,
        problem: &Problem<'_>,
        gold2: Real,
        _old_gradient: &Array,
    ) -> Array {
        let beta = problem.gradient_norm_value() / gold2;
        -self.line_search.last_gradient() + &(self.line_search.search_direction() * beta)
    }

    fn line_search_mut(&mut self) -> &mut dyn LineSearch {
        &mut *self.line_search
    }
}

impl OptimizationMethod for ConjugateGradient {
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        minimize_with_line_search(self, problem, end_criteria)
    }
}
