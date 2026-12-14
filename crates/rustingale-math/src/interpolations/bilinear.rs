//! Bilinear 2-D interpolation matching `ql/math/interpolations/bilinearinterpolation.hpp`.

use crate::interpolations::interpolation2d::{
    GridData2D, Interpolation2D, Interpolation2DImpl, Interpolator2D,
    impl_interpolation2d_boilerplate,
};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Bilinear interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BilinearInterpolationImpl {
    grid: GridData2D,
}

impl BilinearInterpolationImpl {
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

impl Interpolation2DImpl for BilinearInterpolationImpl {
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

    fn value(&self, x: Real, y: Real) -> Result<Real> {
        let i = self.grid.locate_x(x);
        let j = self.grid.locate_y(y);

        let z1 = self.grid.z[(j, i)];
        let z2 = self.grid.z[(j, i + 1)];
        let z3 = self.grid.z[(j + 1, i)];
        let z4 = self.grid.z[(j + 1, i + 1)];

        let t = (x - self.grid.x[i]) / (self.grid.x[i + 1] - self.grid.x[i]);
        let u = (y - self.grid.y[j]) / (self.grid.y[j + 1] - self.grid.y[j]);

        Ok((1.0 - t) * (1.0 - u) * z1 + t * (1.0 - u) * z2 + (1.0 - t) * u * z3 + t * u * z4)
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// Bilinear interpolation between discrete points (`QuantLib::BilinearInterpolation`).
///
/// The matrix `z` has `y.len()` rows and `x.len()` columns (`z[(j, i)]` corresponds to `(x[i], y[j])`).
#[derive(Debug, Clone, PartialEq)]
pub struct BilinearInterpolation {
    impl_: BilinearInterpolationImpl,
    extrapolate: bool,
}

impl BilinearInterpolation {
    /// Creates a `BilinearInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        Ok(Self {
            impl_: BilinearInterpolationImpl::new(x, y, z)?,
            extrapolate: false,
        })
    }
}

impl_interpolation2d_boilerplate!(BilinearInterpolation, BilinearInterpolationImpl);

/// Bilinear interpolation factory (`QuantLib::Bilinear`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bilinear;

impl Interpolator2D for Bilinear {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Interpolation2D> {
        Ok(BilinearInterpolation::new(x, y, z)?.into_interpolation2d())
    }
}
