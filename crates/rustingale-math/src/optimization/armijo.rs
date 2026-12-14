//! Armijo line search matching `ql/math/optimization/armijo.{hpp,cpp}`.

use crate::array::{Array, dot_product};
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::line_search::{LineSearch, LineSearchState, line_search_update};
use crate::optimization::problem::Problem;
use rustingale_core::{Real, Result, Size};

/// Armijo (Polak) backtracking line search (`QuantLib::ArmijoLineSearch`).
///
/// Finds a step $t$ satisfying:
/// $$f(x + t d) - f(x) \le -\alpha t \text{qpt}$$
/// and
/// $$f(x + \tfrac{t}{\beta} d) - f(x) > -\tfrac{\alpha}{\beta} t \text{qpt}.$$
#[derive(Debug, Clone)]
pub struct ArmijoLineSearch {
    alpha: Real,
    beta: Real,
    state: LineSearchState,
}

impl Default for ArmijoLineSearch {
    fn default() -> Self {
        Self::new(1e-8, 0.05, 0.65)
    }
}

impl ArmijoLineSearch {
    /// Creates an `ArmijoLineSearch` with parameters `(_eps, alpha, beta)`.
    pub fn new(_eps: Real, alpha: Real, beta: Real) -> Self {
        Self {
            alpha,
            beta,
            state: LineSearchState::default(),
        }
    }
}

impl LineSearch for ArmijoLineSearch {
    fn search(
        &mut self,
        problem: &mut Problem<'_>,
        ec_type: &mut EndCriteriaType,
        end_criteria: &EndCriteria,
        t_ini: Real,
    ) -> Result<Real> {
        self.state.succeed = true;
        let mut max_iter = false;
        let mut qtold = 0.0;
        let mut t = t_ini;
        let mut loop_number: Size = 0;

        let q0 = problem.function_value();
        let qp0 = problem.gradient_norm_value();

        self.state.qt = q0;
        self.state.qpt = if self.state.gradient.is_empty() {
            qp0
        } else {
            -dot_product(&self.state.gradient, &self.state.search_direction)
        };

        let dim = problem.current_value().len();
        self.state.gradient = Array::new(dim);
        self.state.xtd = problem.current_value().clone();
        t = line_search_update(
            &mut self.state.xtd,
            &self.state.search_direction,
            t,
            problem.constraint(),
        )?;
        self.state.qt = problem.value(&self.state.xtd)?;

        if (self.state.qt - q0) > -self.alpha * t * self.state.qpt {
            loop {
                loop_number += 1;
                t *= self.beta;
                qtold = self.state.qt;
                self.state.xtd = problem.current_value().clone();
                t = line_search_update(
                    &mut self.state.xtd,
                    &self.state.search_direction,
                    t,
                    problem.constraint(),
                )?;
                self.state.qt = problem.value(&self.state.xtd)?;
                problem.gradient(&mut self.state.gradient, &self.state.xtd)?;
                max_iter = end_criteria.check_max_iterations(loop_number, ec_type);

                let cond = ((self.state.qt - q0) > (-self.alpha * t * self.state.qpt))
                    || ((qtold - q0) <= (-self.alpha * t * self.state.qpt / self.beta));
                if !cond || max_iter {
                    break;
                }
            }
        }
        let _ = qtold;

        if max_iter {
            self.state.succeed = false;
        }

        problem.gradient(&mut self.state.gradient, &self.state.xtd)?;
        self.state.qpt = dot_product(&self.state.gradient, &self.state.gradient);

        Ok(t)
    }

    fn last_x(&self) -> &Array {
        &self.state.xtd
    }

    fn last_function_value(&self) -> Real {
        self.state.qt
    }

    fn last_gradient(&self) -> &Array {
        &self.state.gradient
    }

    fn last_gradient_norm2(&self) -> Real {
        self.state.qpt
    }

    fn succeed(&self) -> bool {
        self.state.succeed
    }

    fn search_direction(&self) -> &Array {
        &self.state.search_direction
    }

    fn search_direction_mut(&mut self) -> &mut Array {
        &mut self.state.search_direction
    }
}
