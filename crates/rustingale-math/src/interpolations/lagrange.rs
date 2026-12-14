//! Barycentric Lagrange 1-D interpolation matching
//! `ql/math/interpolations/lagrangeinterpolation.hpp`.

use crate::array::Array;
use crate::interpolations::interpolation::{
    GridData, InterpolationImpl, impl_interpolation1d_boilerplate,
};
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, close_enough, ql_require};

/// Barycentric Lagrange interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LagrangeInterpolationImpl {
    grid: GridData,
    n: Size,
    lambda: Array,
}

impl LagrangeInterpolationImpl {
    pub(crate) fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let grid = GridData::new_unordered(x, y, 2)?;
        let n = grid.len();
        Ok(Self {
            grid,
            n,
            lambda: Array::new(n),
        })
    }

    pub(crate) fn value_with_y(&self, y: &[Real], x: Real) -> Real {
        let eps = 10.0 * QL_EPSILON * x.abs();
        let idx = self.grid.x.partition_point(|&xi| xi < x - eps);
        if idx < self.n && self.grid.x[idx] - x < eps {
            return y[idx];
        }

        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..self.n {
            let alpha = self.lambda[i] / (x - self.grid.x[i]);
            num += alpha * y[i];
            den += alpha;
        }
        num / den
    }
}

impl InterpolationImpl for LagrangeInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        let c_m1 = 4.0 / (self.grid.x[self.n - 1] - self.grid.x[0]);
        for i in 0..self.n {
            let mut prod = 1.0;
            let x_i = self.grid.x[i];
            for (j, &x_j) in self.grid.x.iter().enumerate().take(self.n) {
                if i != j {
                    prod *= c_m1 * (x_i - x_j);
                }
            }
            self.lambda[i] = 1.0 / prod;
        }
        Ok(())
    }

    fn x_min(&self) -> Real {
        self.grid.x_min()
    }

    fn x_max(&self) -> Real {
        self.grid.x_max()
    }

    fn x_values(&self) -> &[Real] {
        &self.grid.x
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.grid.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        Ok(self.value_with_y(&self.grid.y, x))
    }

    fn primitive(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "LagrangeInterpolation primitive is not implemented".to_string(),
        ))
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        let mut n = 0.0;
        let mut d = 0.0;
        let mut nd = 0.0;
        let mut dd = 0.0;
        for i in 0..self.n {
            let x_i = self.grid.x[i];
            if close_enough(x, x_i) {
                let mut p = 0.0;
                for j in 0..self.n {
                    if i != j {
                        p += self.lambda[j] / (x - self.grid.x[j])
                            * (self.grid.y[j] - self.grid.y[i]);
                    }
                }
                return Ok(p / self.lambda[i]);
            }
            let alpha = self.lambda[i] / (x - x_i);
            let alpha_d = -alpha / (x - x_i);
            n += alpha * self.grid.y[i];
            d += alpha;
            nd += alpha_d * self.grid.y[i];
            dd += alpha_d;
        }
        Ok((nd * d - n * dd) / (d * d))
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "LagrangeInterpolation secondDerivative is not implemented".to_string(),
        ))
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Barycentric Lagrange interpolation between discrete points
/// (`QuantLib::LagrangeInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct LagrangeInterpolation {
    impl_: LagrangeInterpolationImpl,
    extrapolate: bool,
}

impl LagrangeInterpolation {
    /// Creates and initializes a `LagrangeInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let mut impl_ = LagrangeInterpolationImpl::new(x, y)?;
        impl_.update()?;
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Evaluates the Lagrange interpolant at `x` using a new vector of `y` values
    /// without mutating this instance.
    pub fn value_with_y(&self, y: &Array, x: Real) -> Result<Real> {
        ql_require!(
            y.len() == self.impl_.n,
            "y values length ({}) must match grid size ({})",
            y.len(),
            self.impl_.n
        );
        Ok(self.impl_.value_with_y(y.as_slice(), x))
    }
}

impl_interpolation1d_boilerplate!(LagrangeInterpolation, LagrangeInterpolationImpl);
