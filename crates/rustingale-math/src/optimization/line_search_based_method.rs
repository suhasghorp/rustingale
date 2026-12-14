//! Shared line-search optimization driver matching `ql/math/optimization/linesearchbasedmethod.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::line_search::LineSearch;
use crate::optimization::problem::Problem;
use rustingale_core::{QL_EPSILON, Real, Result, Size};

/// Trait implemented by line-search-based gradient optimization methods
/// (`QuantLib::LineSearchBasedMethod`).
pub trait LineSearchBasedMethod: Send + Sync {
    /// Computes the updated search direction after a successful line search step.
    fn get_updated_direction(
        &mut self,
        problem: &Problem<'_>,
        gold2: Real,
        old_gradient: &Array,
    ) -> Array;

    /// Returns mutable access to the underlying line search.
    fn line_search_mut(&mut self) -> &mut dyn LineSearch;
}

/// Runs the line-search-based minimization loop (`QuantLib::LineSearchBasedMethod::minimize`).
pub fn minimize_with_line_search<M: LineSearchBasedMethod + ?Sized>(
    method: &mut M,
    problem: &mut Problem<'_>,
    end_criteria: &EndCriteria,
) -> Result<EndCriteriaType> {
    let ftol = end_criteria.function_epsilon();
    let mut max_stationary_state_iterations = end_criteria.max_stationary_state_iterations();
    let mut ec_type = EndCriteriaType::None;
    problem.reset();

    let mut x = problem.current_value().clone();
    let mut iteration_number: Size = 0;

    let sz = x.len();
    *method.line_search_mut().search_direction_mut() = Array::new(sz);

    let mut t: Real = 1.0;
    let mut prev_gradient = Array::new(sz);

    let init_val = problem.value_and_gradient(&mut prev_gradient, &x)?;
    problem.set_function_value(init_val);
    problem.set_gradient_norm_value(dot_product(&prev_gradient, &prev_gradient));
    *method.line_search_mut().search_direction_mut() = -&prev_gradient;

    let mut first_time = true;
    loop {
        if !first_time {
            prev_gradient = method.line_search_mut().last_gradient().clone();
        }
        t = method
            .line_search_mut()
            .search(problem, &mut ec_type, end_criteria, t)?;

        if method.line_search_mut().succeed() {
            x = method.line_search_mut().last_x().clone();
            let fold = problem.function_value();
            let last_f = method.line_search_mut().last_function_value();
            problem.set_function_value(last_f);

            let gold2 = problem.gradient_norm_value();
            let last_g2 = method.line_search_mut().last_gradient_norm2();
            problem.set_gradient_norm_value(last_g2);

            let direction = method.get_updated_direction(problem, gold2, &prev_gradient);
            *method.line_search_mut().search_direction_mut() = direction;

            let fnew = problem.function_value();
            let fdiff = 2.0 * (fnew - fold).abs() / (fnew.abs() + fold.abs() + QL_EPSILON);
            if fdiff < ftol || end_criteria.check_max_iterations(iteration_number, &mut ec_type) {
                end_criteria.check_stationary_function_value(
                    0.0,
                    0.0,
                    &mut max_stationary_state_iterations,
                    &mut ec_type,
                );
                end_criteria.check_max_iterations(iteration_number, &mut ec_type);
                problem.set_current_value(x);
                return Ok(ec_type);
            }
            problem.set_current_value(x.clone());
            iteration_number += 1;
            first_time = false;
        } else {
            break;
        }
    }

    problem.set_current_value(x);
    Ok(ec_type)
}
