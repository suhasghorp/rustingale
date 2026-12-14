//! Line search trait and shared state matching `ql/math/optimization/linesearch.{hpp,cpp}`.

use crate::array::Array;
use crate::optimization::constraint::Constraint;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::problem::Problem;
use rustingale_core::{QlError, Real, Result};

/// Common state shared by line-search implementations (`QuantLib::LineSearch` fields).
#[derive(Debug, Clone)]
pub struct LineSearchState {
    /// Current search direction.
    pub search_direction: Array,
    /// Last accepted point $x + t d$.
    pub xtd: Array,
    /// Last evaluated gradient at `xtd`.
    pub gradient: Array,
    /// Cost function value at `xtd`.
    pub qt: Real,
    /// Directional derivative / squared gradient norm at `xtd`.
    pub qpt: Real,
    /// Whether the last line search succeeded.
    pub succeed: bool,
}

impl Default for LineSearchState {
    fn default() -> Self {
        Self {
            search_direction: Array::default(),
            xtd: Array::default(),
            gradient: Array::default(),
            qt: 0.0,
            qpt: 0.0,
            succeed: true,
        }
    }
}

/// Abstract 1-D line search interface (`QuantLib::LineSearch`).
pub trait LineSearch: Send + Sync {
    /// Performs a line search along [`search_direction`](Self::search_direction) starting at `t_ini`.
    fn search(
        &mut self,
        problem: &mut Problem<'_>,
        ec_type: &mut EndCriteriaType,
        end_criteria: &EndCriteria,
        t_ini: Real,
    ) -> Result<Real>;

    /// Last point visited by the line search.
    fn last_x(&self) -> &Array;

    /// Last cost function value at [`last_x`](Self::last_x).
    fn last_function_value(&self) -> Real;

    /// Last gradient at [`last_x`](Self::last_x).
    fn last_gradient(&self) -> &Array;

    /// Squared Euclidean norm of [`last_gradient`](Self::last_gradient).
    fn last_gradient_norm2(&self) -> Real;

    /// Returns `true` if the last line search succeeded.
    fn succeed(&self) -> bool;

    /// Current search direction.
    fn search_direction(&self) -> &Array;

    /// Mutable access to the search direction.
    fn search_direction_mut(&mut self) -> &mut Array;
}

/// Steps `params` along `direction` by `beta`, halving up to 200 times until `constraint`
/// is satisfied (`QuantLib::LineSearch::update`).
pub fn line_search_update(
    params: &mut Array,
    direction: &Array,
    beta: Real,
    constraint: &dyn Constraint,
) -> Result<Real> {
    let mut diff = beta;
    let mut new_params = &*params + &(direction * diff);
    let mut valid = constraint.test(&new_params);
    let mut count = 0;
    while !valid {
        if count > 200 {
            return Err(QlError::InvalidOperation(
                "can't update linesearch".to_string(),
            ));
        }
        diff *= 0.5;
        count += 1;
        new_params = &*params + &(direction * diff);
        valid = constraint.test(&new_params);
    }
    *params = new_params;
    Ok(diff)
}
