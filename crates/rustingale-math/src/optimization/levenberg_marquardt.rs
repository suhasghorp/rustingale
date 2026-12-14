//! Levenberg-Marquardt optimizer matching `ql/math/optimization/levenbergmarquardt.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::lmdif::lmdif;
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{QlError, Real, Result, Size, ql_require};

/// Levenberg-Marquardt nonlinear least-squares optimizer (`QuantLib::LevenbergMarquardt`).
///
/// # Examples
///
/// ```
/// use rustingale_core::Result;
/// use rustingale_math::{
///     Array, CostFunction, EndCriteria, LevenbergMarquardt, NoConstraint, OptimizationMethod,
///     Problem,
/// };
///
/// struct LineFit;
/// impl CostFunction for LineFit {
///     fn values(&self, x: &Array) -> Result<Array> {
///         Ok(Array::from_slice(&[x[0] - 3.0]))
///     }
/// }
///
/// let cost = LineFit;
/// let constraint = NoConstraint;
/// let mut problem = Problem::new(&cost, &constraint, Array::from_slice(&[0.0]));
/// let criteria = EndCriteria::new(100, Some(20), 1e-10, 1e-10, None)?;
/// let mut lm = LevenbergMarquardt::default();
/// lm.minimize(&mut problem, &criteria)?;
/// assert!((problem.current_value()[0] - 3.0).abs() < 1e-8);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone)]
pub struct LevenbergMarquardt {
    epsfcn: Real,
    xtol: Real,
    gtol: Real,
    use_cost_functions_jacobian: bool,
    info: i32,
}

impl Default for LevenbergMarquardt {
    fn default() -> Self {
        Self::new(1.0e-8, 1.0e-8, 1.0e-8, false)
    }
}

impl LevenbergMarquardt {
    /// Creates a `LevenbergMarquardt` optimizer.
    pub const fn new(
        epsfcn: Real,
        xtol: Real,
        gtol: Real,
        use_cost_functions_jacobian: bool,
    ) -> Self {
        Self {
            epsfcn,
            xtol,
            gtol,
            use_cost_functions_jacobian,
            info: 0,
        }
    }

    /// Returns the MINPACK status code (`info`) from the last [`minimize`](OptimizationMethod::minimize) call.
    pub const fn info(&self) -> i32 {
        self.info
    }
}

impl OptimizationMethod for LevenbergMarquardt {
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        problem.reset();
        let init_x = problem.current_value().clone();
        let init_cost_values = problem.cost_function().values(&init_x)?;
        let m = init_cost_values.len();
        let n = init_x.len();

        let init_jacobian = if self.use_cost_functions_jacobian {
            let mut jac = Matrix::zeros(m, n);
            problem.cost_function().jacobian(&mut jac, &init_x)?;
            Some(jac)
        } else {
            None
        };

        let maxfev: Size = end_criteria.max_iterations() * (n + 1);
        ql_require!(n > 0, "no variables given");
        ql_require!(
            m >= n,
            "less functions ({m}) than available variables ({n})"
        );
        ql_require!(
            end_criteria.function_epsilon() >= 0.0,
            "negative f tolerance"
        );
        ql_require!(self.xtol >= 0.0, "negative x tolerance");
        ql_require!(self.gtol >= 0.0, "negative g tolerance");
        ql_require!(maxfev > 0, "null number of evaluations");

        let mut xx = init_x;
        let mut fvec = vec![0.0; m];
        let mut diag = vec![0.0; n];

        let result = {
            // Note: when use_cost_functions_jacobian is true, jac_closure borrows `problem`
            // and `fcn` also needs `problem`. To avoid simultaneous mutable + immutable borrows
            // across two closures, wrap `problem` in `RefCell` locally (single-threaded inside
            // minimize).
            let prob_cell = std::cell::RefCell::new(&mut *problem);
            // Reused argument buffer: lmdif calls fcn many times per iteration.
            let mut xt = Array::new(n);
            let fcn = |x: &[Real], out_fvec: &mut [Real]| -> Result<()> {
                let mut p = prob_cell.borrow_mut();
                xt.as_mut_slice().copy_from_slice(x);
                if p.constraint().test(&xt) {
                    let tmp = p.values(&xt)?;
                    if tmp.iter().all(|v| v.is_finite()) {
                        out_fvec[..tmp.len()].copy_from_slice(tmp.as_slice());
                        return Ok(());
                    }
                }
                out_fvec[..m].fill(1.0e10);
                Ok(())
            };

            let prob_ref = &prob_cell;
            let jac_closure = self.use_cost_functions_jacobian.then(|| {
                let init_jac_ref = init_jacobian.as_ref().expect("initialized above");
                // Reused buffers: the Jacobian is evaluated once per lmdif iteration.
                let mut xt = Array::new(n);
                let mut tmp = Matrix::zeros(m, n);
                move |x: &[Real], fjac: &mut [Real]| -> Result<()> {
                    let p = prob_ref.borrow();
                    xt.as_mut_slice().copy_from_slice(x);
                    if p.constraint().test(&xt) {
                        tmp.as_dmatrix_mut().fill(0.0);
                        p.cost_function().jacobian(&mut tmp, &xt)?;
                        let valid = tmp.as_dmatrix().as_slice().iter().all(|v| v.is_finite());
                        if valid {
                            fjac[..m * n].copy_from_slice(tmp.as_dmatrix().as_slice());
                            return Ok(());
                        }
                    }
                    fjac[..m * n].copy_from_slice(init_jac_ref.as_dmatrix().as_slice());
                    Ok(())
                }
            });

            lmdif(
                m,
                n,
                xx.as_mut_slice(),
                &mut fvec,
                end_criteria.function_epsilon(),
                self.xtol,
                self.gtol,
                maxfev,
                self.epsfcn,
                &mut diag,
                1,
                100.0,
                fcn,
                jac_closure,
            )?
        };

        self.info = result.info;
        ql_require!(self.info != 0, "MINPACK: improper input parameters");
        ql_require!(
            self.info != 7,
            "MINPACK: xtol is too small. no further improvement in the approximate solution x is possible."
        );
        ql_require!(
            self.info != 8,
            "MINPACK: gtol is too small. fvec is orthogonal to the columns of the jacobian to machine precision."
        );

        let ec_type = match self.info {
            1..=4 => EndCriteriaType::StationaryFunctionValue,
            5 => EndCriteriaType::MaxIterations,
            6 => EndCriteriaType::FunctionEpsilonTooSmall,
            other => {
                return Err(QlError::NotConverged(format!(
                    "unknown MINPACK result: {other}"
                )));
            }
        };

        let val = problem.cost_function().value(&xx)?;
        problem.set_current_value(xx);
        problem.set_function_value(val);

        Ok(ec_type)
    }
}
