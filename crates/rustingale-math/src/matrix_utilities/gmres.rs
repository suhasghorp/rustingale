//! Generalized Minimal Residual (GMRES) iterative linear solver,
//! matching `ql/math/matrixutilities/gmres.{hpp,cpp}`.

use crate::array::{Array, dot_product, norm2};
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};
use std::fmt;

/// Result returned by [`GMRES::solve`] and [`GMRES::solve_with_restart`],
/// matching `QuantLib::GMRESResult`.
#[derive(Debug, Clone)]
pub struct GMRESResult {
    /// Sequence of relative residual errors recorded after each Arnoldi step.
    pub errors: Vec<Real>,
    /// Approximate solution vector $x$.
    pub x: Array,
}

/// Alias for [`GMRESResult`].
pub type GmresResult = GMRESResult;

type MatrixMult<'a> = Box<dyn Fn(&Array) -> Array + 'a>;

/// Generalized Minimal Residual (GMRES) solver with optional right preconditioning,
/// matching `QuantLib::GMRES`.
pub struct GMRES<'a> {
    a: MatrixMult<'a>,
    m: Option<MatrixMult<'a>>,
    max_iter: Size,
    rel_tol: Real,
}

impl fmt::Debug for GMRES<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GMRES")
            .field("has_preconditioner", &self.m.is_some())
            .field("max_iter", &self.max_iter)
            .field("rel_tol", &self.rel_tol)
            .finish_non_exhaustive()
    }
}

/// Alias for [`GMRES`].
pub type Gmres<'a> = GMRES<'a>;

impl<'a> GMRES<'a> {
    /// Creates a new GMRES solver without preconditioning.
    pub fn new<F>(a: F, max_iter: Size, rel_tol: Real) -> Result<Self>
    where
        F: Fn(&Array) -> Array + 'a,
    {
        ql_require!(max_iter > 0, "max_iter must be greater than zero");
        Ok(Self {
            a: Box::new(a),
            m: None,
            max_iter,
            rel_tol,
        })
    }

    /// Creates a new GMRES solver with a right preconditioner `preconditioner`.
    pub fn with_preconditioner<F, P>(
        a: F,
        max_iter: Size,
        rel_tol: Real,
        preconditioner: P,
    ) -> Result<Self>
    where
        F: Fn(&Array) -> Array + 'a,
        P: Fn(&Array) -> Array + 'a,
    {
        ql_require!(max_iter > 0, "max_iter must be greater than zero");
        Ok(Self {
            a: Box::new(a),
            m: Some(Box::new(preconditioner)),
            max_iter,
            rel_tol,
        })
    }

    /// Solves $A x = b$ with optional initial guess `x0` (defaults to the zero vector).
    pub fn solve(&self, b: &Array, x0: Option<&Array>) -> Result<GMRESResult> {
        let result = self.solve_impl(b, x0);
        let err = result.errors.last().copied().unwrap_or(Real::INFINITY);
        if err.is_nan() || err >= self.rel_tol {
            return Err(QlError::NotConverged("GMRES: could not converge".into()));
        }
        Ok(result)
    }

    /// Solves $A x = b$ using restarted GMRES with up to `restart` cycles.
    pub fn solve_with_restart(
        &self,
        restart: Size,
        b: &Array,
        x0: Option<&Array>,
    ) -> Result<GMRESResult> {
        ql_require!(restart > 0, "restart must be greater than zero");
        let mut result = self.solve_impl(b, x0);
        let mut errors = result.errors.clone();

        for _ in 0..(restart - 1) {
            if errors.last().copied().unwrap_or(Real::INFINITY) < self.rel_tol {
                break;
            }
            result = self.solve_impl(b, Some(&result.x));
            errors.extend_from_slice(&result.errors);
        }

        let final_err = errors.last().copied().unwrap_or(Real::INFINITY);
        if final_err.is_nan() || final_err >= self.rel_tol {
            return Err(QlError::NotConverged(
                "GMRES: could not converge after restarts".into(),
            ));
        }

        result.errors = errors;
        Ok(result)
    }

    fn solve_impl(&self, b: &Array, x0: Option<&Array>) -> GMRESResult {
        let bn = norm2(b);
        if bn == 0.0 {
            return GMRESResult {
                errors: vec![0.0],
                x: b.clone(),
            };
        }

        let x = match x0 {
            Some(init) if !init.is_empty() => init.clone(),
            _ => Array::new(b.len()),
        };
        let r = b - &(self.a)(&x);

        let g = norm2(&r);
        if g / bn < self.rel_tol {
            return GMRESResult {
                errors: vec![g / bn],
                x,
            };
        }

        let mut v: Vec<Array> = Vec::with_capacity(self.max_iter + 1);
        v.push(&r / g);
        let mut h: Vec<Array> = Vec::with_capacity(self.max_iter + 1);
        h.push(Array::new(self.max_iter));
        let mut c = vec![0.0; self.max_iter + 1];
        let mut s = vec![0.0; self.max_iter + 1];
        let mut z = vec![0.0; self.max_iter + 1];
        z[0] = g;

        let mut errors = Vec::with_capacity(self.max_iter + 1);
        errors.push(g / bn);
        let mut k_final: Option<Size> = None;

        for j in 0..self.max_iter {
            if errors.last().copied().unwrap_or(Real::INFINITY) < self.rel_tol {
                break;
            }
            h.push(Array::new(self.max_iter));
            let mut w = match &self.m {
                Some(m) => (self.a)(&m(&v[j])),
                None => (self.a)(&v[j]),
            };

            for i in 0..=j {
                h[i][j] = dot_product(&w, &v[i]);
                w.as_dvector_mut().axpy(-h[i][j], v[i].as_dvector(), 1.0);
            }

            h[j + 1][j] = norm2(&w);

            let lucky_breakdown = h[j + 1][j] < QL_EPSILON * QL_EPSILON;
            if !lucky_breakdown {
                v.push(&w / h[j + 1][j]);
            }

            for i in 0..j {
                let h0 = c[i] * h[i][j] + s[i] * h[i + 1][j];
                let h1 = -s[i] * h[i][j] + c[i] * h[i + 1][j];
                h[i][j] = h0;
                h[i + 1][j] = h1;
            }

            if lucky_breakdown {
                errors.push(0.0);
                k_final = Some(j + 1);
                break;
            }

            let nu = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt();
            c[j] = h[j][j] / nu;
            s[j] = h[j + 1][j] / nu;

            h[j][j] = nu;
            h[j + 1][j] = 0.0;

            z[j + 1] = -s[j] * z[j];
            z[j] *= c[j];

            errors.push((z[j + 1] / bn).abs());
        }

        let k = k_final.unwrap_or_else(|| v.len() - 1);
        if k == 0 {
            return GMRESResult { errors, x };
        }

        let mut y = Array::new(k);
        y[k - 1] = z[k - 1] / h[k - 1][k - 1];

        for i in (0..(k - 1)).rev() {
            let mut sum = 0.0;
            for l in (i + 1)..k {
                sum += h[i][l] * y[l];
            }
            y[i] = (z[i] - sum) / h[i][i];
        }

        let mut xm = Array::new(x.len());
        for i in 0..k {
            xm.as_dvector_mut().axpy(y[i], v[i].as_dvector(), 1.0);
        }

        let xm = match &self.m {
            Some(m) => x + m(&xm),
            None => x + xm,
        };

        GMRESResult { errors, x: xm }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;

    #[test]
    fn test_gmres_basic_and_preconditioned() {
        let m1 = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.4, 0.7, 0.4, 1.0]);
        let b = Array::from_slice(&[1.0, 0.5, 3.0]);
        let rel_tol = 1e4 * QL_EPSILON;

        let u = GMRES::new(|x| &m1 * x, 3, rel_tol)
            .unwrap()
            .solve(&b, Some(&b))
            .unwrap();
        assert!(norm2(&(&(&m1 * &u.x) - &b)) / norm2(&b) <= rel_tol);

        let inv_m1 = m1.inverse().unwrap();
        let v = GMRES::with_preconditioner(|x| &m1 * x, 1, rel_tol, |x| &inv_m1 * x)
            .unwrap()
            .solve(&b, Some(&b))
            .unwrap();
        assert!(norm2(&(&(&m1 * &v.x) - &b)) / norm2(&b) <= rel_tol);
    }
}
