//! Matrix exponential $\exp(t M)$ based on adaptive Runge-Kutta ODE integration,
//! matching `ql/math/matrixutilities/expm.{hpp,cpp}`.

use crate::matrix::Matrix;
use crate::ode::AdaptiveRungeKutta;
use rustingale_core::{QL_EPSILON, Real, Result, ql_require};

/// Computes the matrix exponential $\exp(t M)$ of a square matrix $M$ by integrating
/// $y'(s) = M y(s)$ column-by-column using [`AdaptiveRungeKutta`],
/// matching `QuantLib::Expm`.
///
/// If `tol` is `None`, defaults to [`QL_EPSILON`].
pub fn expm(m: &Matrix, t: Real, tol: Option<Real>) -> Result<Matrix> {
    let n = m.rows();
    ql_require!(n == m.columns(), "expm expects a square matrix");

    let rk = AdaptiveRungeKutta::<Real>::new(tol.unwrap_or(QL_EPSILON), 1.0e-4, 0.0);
    let ode_fct = |_s: Real, y: &[Real]| -> Vec<Real> {
        let mut res = vec![0.0; n];
        for (i, ri) in res.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &yj) in y.iter().enumerate() {
                sum += m[(i, j)] * yj;
            }
            *ri = sum;
        }
        res
    };

    let mut result = Matrix::zeros(n, n);
    for i in 0..n {
        let mut x0 = vec![0.0; n];
        x0[i] = 1.0;
        let col = rk.integrate(ode_fct, &x0, 0.0, t)?;
        for (row, &val) in col.iter().enumerate() {
            result[(row, i)] = val;
        }
    }

    Ok(result)
}
