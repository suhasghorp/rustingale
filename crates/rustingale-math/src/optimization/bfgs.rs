//! Broyden-Fletcher-Goldfarb-Shanno (BFGS) optimizer matching `ql/math/optimization/bfgs.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use crate::optimization::armijo::ArmijoLineSearch;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::line_search::LineSearch;
use crate::optimization::line_search_based_method::{
    LineSearchBasedMethod, minimize_with_line_search,
};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{Real, Result};
use std::fmt;

/// Broyden-Fletcher-Goldfarb-Shanno quasi-Newton optimizer (`QuantLib::BFGS`).
pub struct Bfgs {
    line_search: Box<dyn LineSearch>,
    inverse_hessian: Matrix,
}

impl fmt::Debug for Bfgs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bfgs")
            .field("inverse_hessian", &self.inverse_hessian)
            .finish_non_exhaustive()
    }
}

/// Alias matching QuantLib's `BFGS` class name.
pub type BFGS = Bfgs;

impl Default for Bfgs {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Bfgs {
    /// Creates a `Bfgs` optimizer with an optional [`LineSearch`]
    /// (defaults to [`ArmijoLineSearch`]).
    pub fn new(line_search: Option<Box<dyn LineSearch>>) -> Self {
        Self {
            line_search: line_search.unwrap_or_else(|| Box::new(ArmijoLineSearch::default())),
            inverse_hessian: Matrix::default(),
        }
    }
}

impl LineSearchBasedMethod for Bfgs {
    fn get_updated_direction(
        &mut self,
        problem: &Problem<'_>,
        _gold2: Real,
        old_gradient: &Array,
    ) -> Array {
        let n = problem.current_value().len();
        if self.inverse_hessian.rows() != n {
            self.inverse_hessian = Matrix::identity(n);
        }

        let last_grad = self.line_search.last_gradient();
        let search_dir = self.line_search.search_direction();

        let mut diff_gradient = last_grad - old_gradient;
        let diff_grad_hess = &self.inverse_hessian * &diff_gradient;

        let mut fac = 0.0;
        let mut fae = 0.0;
        let mut sum_dg = 0.0;
        let mut sum_xi = 0.0;

        for i in 0..n {
            fac += diff_gradient[i] * search_dir[i];
            fae += diff_gradient[i] * diff_grad_hess[i];
            sum_dg += diff_gradient[i] * diff_gradient[i];
            sum_xi += search_dir[i] * search_dir[i];
        }

        if fac > (1e-8 * sum_dg * sum_xi).sqrt() && fae != 0.0 {
            fac = 1.0 / fac;
            let fad = 1.0 / fae;

            for i in 0..n {
                diff_gradient[i] = fac * search_dir[i] - fad * diff_grad_hess[i];
            }

            // Column-major update matching nalgebra::DMatrix storage order.
            let hess_mut = self.inverse_hessian.as_dmatrix_mut().as_mut_slice();
            for j in 0..n {
                let col = &mut hess_mut[j * n..(j + 1) * n];
                let fs_j = fac * search_dir[j];
                let fd_j = fad * diff_grad_hess[j];
                let fe_j = fae * diff_gradient[j];
                for i in 0..n {
                    col[i] +=
                        fs_j * search_dir[i] - fd_j * diff_grad_hess[i] + fe_j * diff_gradient[i];
                }
            }
        }

        -(&self.inverse_hessian * last_grad)
    }

    fn line_search_mut(&mut self) -> &mut dyn LineSearch {
        &mut *self.line_search
    }
}

impl OptimizationMethod for Bfgs {
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        self.inverse_hessian = Matrix::default();
        minimize_with_line_search(self, problem, end_criteria)
    }
}
