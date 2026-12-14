//! Biconjugate gradient stabilized (BiCGSTAB) iterative linear solver,
//! matching `ql/math/matrixutilities/bicgstab.{hpp,cpp}`.

use crate::array::{Array, dot_product, norm2};
use rustingale_core::{QlError, Real, Result, Size};
use std::fmt;

/// Result returned by [`BiCGStab::solve`], matching `QuantLib::BiCGStabResult`.
#[derive(Debug, Clone)]
pub struct BiCGStabResult {
    /// Number of iterations performed.
    pub iterations: Size,
    /// Final relative residual error $\|r\|_2 / \|b\|_2$.
    pub error: Real,
    /// Solution vector $x$.
    pub x: Array,
}

/// Matrix-vector operator trait object type.
type MatrixMult<'a> = Box<dyn Fn(&Array) -> Array + 'a>;

/// Biconjugate gradient stabilized iterative solver for general non-symmetric linear
/// systems $A x = b$, matching `QuantLib::BiCGstab`.
pub struct BiCGStab<'a> {
    a: MatrixMult<'a>,
    m: Option<MatrixMult<'a>>,
    max_iter: Size,
    rel_tol: Real,
}

impl fmt::Debug for BiCGStab<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BiCGStab")
            .field("has_preconditioner", &self.m.is_some())
            .field("max_iter", &self.max_iter)
            .field("rel_tol", &self.rel_tol)
            .finish_non_exhaustive()
    }
}

/// QuantLib-style alias for [`BiCGStab`].
pub type BiCGstab<'a> = BiCGStab<'a>;

impl<'a> BiCGStab<'a> {
    /// Creates a new BiCGSTAB solver without preconditioning.
    pub fn new<F>(a: F, max_iter: Size, rel_tol: Real) -> Self
    where
        F: Fn(&Array) -> Array + 'a,
    {
        Self {
            a: Box::new(a),
            m: None,
            max_iter,
            rel_tol,
        }
    }

    /// Creates a new BiCGSTAB solver with a right preconditioner `preconditioner`.
    pub fn with_preconditioner<F, P>(a: F, max_iter: Size, rel_tol: Real, preconditioner: P) -> Self
    where
        F: Fn(&Array) -> Array + 'a,
        P: Fn(&Array) -> Array + 'a,
    {
        Self {
            a: Box::new(a),
            m: Some(Box::new(preconditioner)),
            max_iter,
            rel_tol,
        }
    }

    /// Solves $A x = b$ with optional initial guess `x0` (defaults to the zero vector).
    pub fn solve(&self, b: &Array, x0: Option<&Array>) -> Result<BiCGStabResult> {
        let bnorm2 = norm2(b);
        if bnorm2 == 0.0 {
            return Ok(BiCGStabResult {
                iterations: 0,
                error: 0.0,
                x: b.clone(),
            });
        }

        let mut x = match x0 {
            Some(init) if !init.is_empty() => init.clone(),
            _ => Array::new(b.len()),
        };
        let mut r = b - &(self.a)(&x);
        let r_tld = r.clone();

        let n = b.len();
        let mut p = Array::new(n);
        let mut s = Array::new(n);
        let mut v = Array::new(n);
        let mut omega = 1.0;
        let mut rho_tld = 1.0;
        let mut alpha = 0.0;
        let mut error = norm2(&r) / bnorm2;

        let mut i: Size = 0;
        while i < self.max_iter && error.is_finite() && error >= self.rel_tol {
            let rho = dot_product(&r_tld, &r);
            if rho == 0.0 || omega == 0.0 {
                break;
            }

            if i != 0 {
                let beta = (rho / rho_tld) * (alpha / omega);
                // p = r + beta * (p - omega * v)
                for ((pi, &ri), &vi) in p.iter_mut().zip(r.iter()).zip(v.iter()) {
                    *pi = ri + beta * (*pi - omega * vi);
                }
            } else {
                p.as_mut_slice().copy_from_slice(r.as_slice());
            }

            let p_tld_buf;
            let p_tld: &Array = match &self.m {
                Some(m) => {
                    p_tld_buf = m(&p);
                    &p_tld_buf
                }
                None => &p,
            };
            v = (self.a)(p_tld);

            let r_tld_dot_v = dot_product(&r_tld, &v);
            if r_tld_dot_v == 0.0 {
                error = Real::NAN;
                break;
            }
            alpha = rho / r_tld_dot_v;
            // s = r - alpha * v
            for ((si, &ri), &vi) in s.iter_mut().zip(r.iter()).zip(v.iter()) {
                *si = ri - alpha * vi;
            }
            let snorm = norm2(&s);
            if snorm < self.rel_tol * bnorm2 {
                x.as_dvector_mut().axpy(alpha, p_tld.as_dvector(), 1.0);
                error = snorm / bnorm2;
                break;
            }

            let s_tld_buf;
            let s_tld: &Array = match &self.m {
                Some(m) => {
                    s_tld_buf = m(&s);
                    &s_tld_buf
                }
                None => &s,
            };
            let t = (self.a)(s_tld);
            let t_dot_t = dot_product(&t, &t);
            if t_dot_t == 0.0 {
                error = Real::NAN;
                break;
            }
            omega = dot_product(&t, &s) / t_dot_t;
            // x += alpha * p_tld + omega * s_tld
            x.as_dvector_mut().axpy(alpha, p_tld.as_dvector(), 1.0);
            x.as_dvector_mut().axpy(omega, s_tld.as_dvector(), 1.0);
            // r = s - omega * t
            for ((ri, &si), &ti) in r.iter_mut().zip(s.iter()).zip(t.iter()) {
                *ri = si - omega * ti;
            }
            error = norm2(&r) / bnorm2;
            rho_tld = rho;
            i += 1;
        }

        if i >= self.max_iter {
            return Err(QlError::NotConverged(
                "BiCGStab: max number of iterations exceeded".into(),
            ));
        }
        if !error.is_finite() || error >= self.rel_tol {
            return Err(QlError::NotConverged("BiCGStab: could not converge".into()));
        }

        Ok(BiCGStabResult {
            iterations: i,
            error,
            x,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use rustingale_core::QL_EPSILON;

    #[test]
    fn test_bicgstab_basic() {
        let m1 = Matrix::from_row_slice(3, 3, &[1.0, 0.9, 0.7, 0.9, 1.0, 0.4, 0.7, 0.4, 1.0]);
        let b = Array::from_slice(&[1.0, 0.5, 3.0]);
        let rel_tol = 1e4 * QL_EPSILON;
        let res = BiCGStab::new(|x| &m1 * x, 3, rel_tol)
            .solve(&b, None)
            .unwrap();
        assert!(norm2(&(&(&m1 * &res.x) - &b)) / norm2(&b) <= rel_tol);
    }
}
