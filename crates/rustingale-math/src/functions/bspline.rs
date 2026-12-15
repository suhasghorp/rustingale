//! B-spline basis functions matching `ql/math/bspline.{hpp,cpp}`.

use rustingale_core::{Natural, Real, Result, ql_require};

/// B-spline basis functions (`QuantLib::BSpline`).
///
/// $(p + 1)$-th order B-spline (degree $p$ polynomial) basis functions
/// $N_{i,p}(x)$ for $i = 0, 1, \ldots, n$ with $n + 1$ control points and a
/// nondecreasing knot vector of length $p + n + 2$.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BSpline {
    p: Natural,
    n: Natural,
    knots: Vec<Real>,
}

impl BSpline {
    /// Constructs a B-spline basis of degree `p` with `n + 1` control points
    /// and knot vector `knots` of length `p + n + 2`.
    pub fn new(p: Natural, n: Natural, knots: Vec<Real>) -> Result<Self> {
        ql_require!(p >= 1, "lowest degree B-spline has p = 1");
        ql_require!(n >= 1, "number of control points n+1 >= 2");
        ql_require!(p <= n, "must have p <= n");
        ql_require!(
            knots.len() == (p + n + 2) as usize,
            "number of knots must equal p+n+2"
        );

        for i in 0..knots.len() - 1 {
            ql_require!(
                knots[i] <= knots[i + 1],
                "knots points must be nondecreasing"
            );
        }

        Ok(Self { p, n, knots })
    }

    /// Returns the polynomial degree `p`.
    pub const fn degree(&self) -> Natural {
        self.p
    }

    /// Returns `n` (where `n + 1` is the number of control points / basis functions).
    pub const fn n(&self) -> Natural {
        self.n
    }

    /// Returns the knot vector.
    pub fn knots(&self) -> &[Real] {
        &self.knots
    }

    /// Evaluates the $i$-th B-spline basis function $N_{i,p}(x)$.
    pub fn value(&self, i: Natural, x: Real) -> Result<Real> {
        ql_require!(i <= self.n, "i must not be greater than n");
        Ok(self.n_basis(i as usize, self.p as usize, x))
    }

    fn n_basis(&self, i: usize, p: usize, x: Real) -> Real {
        if !(self.knots[i] <= x && x < self.knots[i + p + 1]) {
            return 0.0;
        }
        let mut stack_buf = [0.0; 9];
        let mut heap_buf;
        let n: &mut [Real] = if p < stack_buf.len() {
            &mut stack_buf[..=p]
        } else {
            heap_buf = vec![0.0; p + 1];
            &mut heap_buf
        };
        for (k, val) in n.iter_mut().enumerate() {
            *val = if self.knots[i + k] <= x && x < self.knots[i + k + 1] {
                1.0
            } else {
                0.0
            };
        }
        for d in 1..=p {
            for k in 0..=(p - d) {
                let denom1 = self.knots[i + k + d] - self.knots[i + k];
                let term1 = if denom1 == 0.0 {
                    0.0
                } else {
                    ((x - self.knots[i + k]) / denom1) * n[k]
                };
                let denom2 = self.knots[i + k + d + 1] - self.knots[i + k + 1];
                let term2 = if denom2 == 0.0 {
                    0.0
                } else {
                    ((self.knots[i + k + d + 1] - x) / denom2) * n[k + 1]
                };
                n[k] = term1 + term2;
            }
        }
        n[0]
    }
}
