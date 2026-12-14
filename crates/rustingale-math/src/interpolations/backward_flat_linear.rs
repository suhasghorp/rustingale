//! Backward-flat in 1st component, linear in 2nd component 2-D interpolation matching
//! `ql/math/interpolations/backwardflatlinearinterpolation.hpp`.

use crate::interpolations::interpolation2d::{
    GridData2D, Interpolation2D, Interpolation2DImpl, Interpolator2D,
    impl_interpolation2d_boilerplate,
};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Backward-flat / linear 2-D interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BackwardflatLinearInterpolationImpl {
    grid: GridData2D,
}

impl BackwardflatLinearInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        ql_require!(
            z.rows() == y.len() && z.columns() == x.len(),
            "z matrix dimensions ({}x{}) do not match y ({}) x x ({})",
            z.rows(),
            z.columns(),
            y.len(),
            x.len()
        );
        let grid = GridData2D::new(x, y, z)?;
        Ok(Self { grid })
    }
}

impl Interpolation2DImpl for BackwardflatLinearInterpolationImpl {
    fn calculate(&mut self) -> Result<()> {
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

    fn locate_x(&self, x: Real) -> Size {
        self.grid.locate_x(x)
    }

    fn y_min(&self) -> Real {
        self.grid.y_min()
    }

    fn y_max(&self) -> Real {
        self.grid.y_max()
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn locate_y(&self, y: Real) -> Size {
        self.grid.locate_y(y)
    }

    fn z_data(&self) -> &Matrix {
        &self.grid.z
    }

    fn z_data_mut(&mut self) -> &mut Matrix {
        &mut self.grid.z
    }

    fn set_data(&mut self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<()> {
        ql_require!(
            z.rows() == y.len() && z.columns() == x.len(),
            "z matrix dimensions ({}x{}) do not match y ({}) x x ({})",
            z.rows(),
            z.columns(),
            y.len(),
            x.len()
        );
        self.grid = GridData2D::new(x, y, z)?;
        Ok(())
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.grid.is_in_range(x, y)
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    fn value(&self, x: Real, y: Real) -> Result<Real> {
        let j = self.grid.locate_y(y);
        let (z1, z2) = if x <= self.grid.x[0] {
            (self.grid.z[(j, 0)], self.grid.z[(j + 1, 0)])
        } else {
            let i = self.grid.locate_x(x);
            if x == self.grid.x[i] {
                (self.grid.z[(j, i)], self.grid.z[(j + 1, i)])
            } else {
                (self.grid.z[(j, i + 1)], self.grid.z[(j + 1, i + 1)])
            }
        };
        let u = (y - self.grid.y[j]) / (self.grid.y[j + 1] - self.grid.y[j]);
        Ok((1.0 - u) * z1 + u * z2)
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// Backward-flat in `x`, linear in `y` 2-D interpolation
/// (`QuantLib::BackwardflatLinearInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct BackwardflatLinearInterpolation {
    impl_: BackwardflatLinearInterpolationImpl,
    extrapolate: bool,
}

impl BackwardflatLinearInterpolation {
    /// Creates a `BackwardflatLinearInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        Ok(Self {
            impl_: BackwardflatLinearInterpolationImpl::new(x, y, z)?,
            extrapolate: false,
        })
    }
}

impl_interpolation2d_boilerplate!(
    BackwardflatLinearInterpolation,
    BackwardflatLinearInterpolationImpl
);

/// Backward-flat / linear 2-D interpolation factory (`QuantLib::BackwardflatLinear`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackwardflatLinear;

impl Interpolator2D for BackwardflatLinear {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Interpolation2D> {
        Ok(BackwardflatLinearInterpolation::new(x, y, z)?.into_interpolation2d())
    }
}
