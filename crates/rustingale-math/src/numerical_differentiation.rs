//! Numerical differentiation on arbitrarily spaced grids matching
//! `ql/methods/finitedifferences/operators/numericaldifferentiation.{hpp,cpp}`.

use crate::Array;
use rustingale_core::{Integer, QL_EPSILON, Real, Result, Size, ql_require};

/// Finite-difference stencil scheme (`QuantLib::NumericalDifferentiation::Scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Scheme {
    /// Symmetric central stencil around 0 (requires an odd number of steps > 2).
    Central,
    /// Backward stencil `0, -h, -2h, ...`.
    Backward,
    /// Forward stencil `0, h, 2h, ...`.
    Forward,
}

/// Computes stencil offsets for a regular finite-difference scheme.
pub fn calc_offsets(h: Real, n: Size, scheme: Scheme) -> Result<Array> {
    ql_require!(n > 1, "number of steps must be greater than one");

    let mut ret = Array::new(n);
    match scheme {
        Scheme::Central => {
            ql_require!(
                n > 2 && (n % 2 == 1),
                "number of steps must be an odd number greater than two"
            );
            let half = (n / 2) as Integer;
            for i in 0..n {
                ret[i] = Real::from((i as Integer) - half) * h;
            }
        }
        Scheme::Backward => {
            for i in 0..n {
                ret[i] = -((i as Real) * h);
            }
        }
        Scheme::Forward => {
            for i in 0..n {
                ret[i] = (i as Real) * h;
            }
        }
    }
    Ok(ret)
}

/// Computes finite-difference weights for derivative order `order` on arbitrary offsets `x`
/// using B. Fornberg's (1998) algorithm.
pub fn calc_weights(x: &Array, order: Size) -> Result<Array> {
    let n_pts = x.len();
    ql_require!(
        n_pts > order,
        "number of points must be greater than the order of the derivative"
    );

    // 3-D array d[m][n][nu] flattened into row-major storage of shape (order + 1, n_pts, n_pts).
    let stride_n = n_pts;
    let stride_m = n_pts * n_pts;
    let mut d = vec![0.0_f64; (order + 1) * stride_m];
    let idx = |m: Size, n: Size, nu: Size| -> Size { m * stride_m + n * stride_n + nu };

    d[idx(0, 0, 0)] = 1.0;
    let mut c1 = 1.0;

    for n in 1..n_pts {
        let mut c2 = 1.0;
        for nu in 0..n {
            let c3 = x[n] - x[nu];
            c2 *= c3;

            for m in 0..=n.min(order) {
                let prev = if m > 0 {
                    (m as Real) * d[idx(m - 1, n - 1, nu)]
                } else {
                    0.0
                };
                d[idx(m, n, nu)] = (x[n] * d[idx(m, n - 1, nu)] - prev) / c3;
            }
        }

        for m in 0..=order {
            let prev = if m > 0 {
                (m as Real) * d[idx(m - 1, n - 1, n - 1)]
            } else {
                0.0
            };
            d[idx(m, n, n)] = (c1 / c2) * (prev - x[n - 1] * d[idx(m, n - 1, n - 1)]);
        }
        c1 = c2;
    }

    Ok(Array::from_fn(n_pts, |i| d[idx(order, n_pts - 1, i)]))
}

/// Numerical differentiation on arbitrarily spaced grids (`QuantLib::NumericalDifferentiation`).
///
/// Implements Fornberg's (1988, 1998) algorithm for generating finite-difference weights
/// of arbitrary derivative order on regular or irregular stencils.
#[derive(Debug, Clone)]
pub struct NumericalDifferentiation<F> {
    offsets: Array,
    weights: Array,
    f: F,
}

impl<F: Fn(Real) -> Real> NumericalDifferentiation<F> {
    /// Creates a numerical differentiator using arbitrary grid offsets `x_offsets`.
    pub fn from_offsets(f: F, order_of_derivative: Size, x_offsets: Array) -> Result<Self> {
        let weights = calc_weights(&x_offsets, order_of_derivative)?;
        Ok(Self {
            offsets: x_offsets,
            weights,
            f,
        })
    }

    /// Creates a numerical differentiator using a regular stencil of `steps` points with
    /// spacing `step_size` and the given `scheme`.
    pub fn new(
        f: F,
        order_of_derivative: Size,
        step_size: Real,
        steps: Size,
        scheme: Scheme,
    ) -> Result<Self> {
        let offsets = calc_offsets(step_size, steps, scheme)?;
        let weights = calc_weights(&offsets, order_of_derivative)?;
        Ok(Self {
            offsets,
            weights,
            f,
        })
    }

    /// Evaluates the finite-difference approximation of the derivative at `x`.
    pub fn value(&self, x: Real) -> Real {
        let eps_sq = QL_EPSILON * QL_EPSILON;
        let mut s = 0.0;
        for i in 0..self.weights.len() {
            let w = self.weights[i];
            if w.abs() > eps_sq {
                s += w * (self.f)(x + self.offsets[i]);
            }
        }
        s
    }

    /// Returns the grid offsets.
    pub const fn offsets(&self) -> &Array {
        &self.offsets
    }

    /// Returns the finite-difference weights.
    pub const fn weights(&self) -> &Array {
        &self.weights
    }
}
