//! Bicubic spline 2-D interpolation matching
//! `ql/math/interpolations/bicubicsplineinterpolation.hpp`.

use crate::interpolations::cubic::{BoundaryCondition, CubicInterpolation, DerivativeApprox};
use crate::interpolations::interpolation2d::{
    GridData2D, Interpolation2D, Interpolation2DImpl, Interpolator2D,
    impl_interpolation2d_boilerplate,
};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Bicubic spline interpolation implementation.
#[derive(Debug, Clone)]
pub(crate) struct BicubicSplineImpl {
    grid: GridData2D,
    splines: Vec<CubicInterpolation>,
}

impl BicubicSplineImpl {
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
        let mut me = Self {
            grid,
            splines: Vec::new(),
        };
        me.calculate()?;
        Ok(me)
    }

    fn natural_spline(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }

    fn y_section(&self, x: Real) -> Result<CubicInterpolation> {
        let mut section = Vec::with_capacity(self.splines.len());
        for s in &self.splines {
            section.push(s.value_with_extrapolation(x, true)?);
        }
        Self::natural_spline(self.grid.y.clone(), section)
    }

    fn derivative_x(&self, x: Real, y: Real) -> Result<Real> {
        let mut section = Vec::with_capacity(self.grid.z.columns());
        for i in 0..self.grid.z.columns() {
            section.push(self.value(self.grid.x[i], y)?);
        }
        Self::natural_spline(self.grid.x.clone(), section)?.derivative(x)
    }

    fn second_derivative_x(&self, x: Real, y: Real) -> Result<Real> {
        let mut section = Vec::with_capacity(self.grid.z.columns());
        for i in 0..self.grid.z.columns() {
            section.push(self.value(self.grid.x[i], y)?);
        }
        Self::natural_spline(self.grid.x.clone(), section)?.second_derivative(x)
    }

    fn derivative_y(&self, x: Real, y: Real) -> Result<Real> {
        self.y_section(x)?.derivative(y)
    }

    fn second_derivative_y(&self, x: Real, y: Real) -> Result<Real> {
        self.y_section(x)?.second_derivative(y)
    }

    fn derivative_xy(&self, x: Real, y: Real) -> Result<Real> {
        let mut section = Vec::with_capacity(self.grid.z.columns());
        for i in 0..self.grid.z.columns() {
            section.push(self.derivative_y(self.grid.x[i], y)?);
        }
        Self::natural_spline(self.grid.x.clone(), section)?.derivative(x)
    }
}

impl Interpolation2DImpl for BicubicSplineImpl {
    fn calculate(&mut self) -> Result<()> {
        let rows = self.grid.z.rows();
        let cols = self.grid.z.columns();
        self.splines.clear();
        self.splines.reserve(rows);
        for i in 0..rows {
            let mut row_vals = Vec::with_capacity(cols);
            for j in 0..cols {
                row_vals.push(self.grid.z[(i, j)]);
            }
            self.splines
                .push(Self::natural_spline(self.grid.x.clone(), row_vals)?);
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
        self.calculate()
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.grid.is_in_range(x, y)
    }

    fn value(&self, x: Real, y: Real) -> Result<Real> {
        self.y_section(x)?.value_with_extrapolation(y, true)
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// Bicubic spline interpolation between discrete points (`QuantLib::BicubicSpline`).
#[derive(Debug, Clone)]
pub struct BicubicSpline {
    impl_: BicubicSplineImpl,
    extrapolate: bool,
}

impl BicubicSpline {
    /// Creates and initializes a `BicubicSpline` from `x`, `y`, and `z` (`y.len() x x.len()`).
    pub fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        Ok(Self {
            impl_: BicubicSplineImpl::new(x, y, z)?,
            extrapolate: false,
        })
    }

    /// Evaluates $\partial f / \partial x$ at `(x, y)`.
    pub fn derivative_x(&self, x: Real, y: Real) -> Result<Real> {
        self.impl_.derivative_x(x, y)
    }

    /// Evaluates $\partial f / \partial y$ at `(x, y)`.
    pub fn derivative_y(&self, x: Real, y: Real) -> Result<Real> {
        self.impl_.derivative_y(x, y)
    }

    /// Evaluates $\partial^2 f / \partial x^2$ at `(x, y)`.
    pub fn second_derivative_x(&self, x: Real, y: Real) -> Result<Real> {
        self.impl_.second_derivative_x(x, y)
    }

    /// Evaluates $\partial^2 f / \partial y^2$ at `(x, y)`.
    pub fn second_derivative_y(&self, x: Real, y: Real) -> Result<Real> {
        self.impl_.second_derivative_y(x, y)
    }

    /// Evaluates the mixed derivative $\partial^2 f / (\partial x \partial y)$ at `(x, y)`.
    pub fn derivative_xy(&self, x: Real, y: Real) -> Result<Real> {
        self.impl_.derivative_xy(x, y)
    }
}

impl_interpolation2d_boilerplate!(BicubicSpline, BicubicSplineImpl);

/// Bicubic spline interpolation factory (`QuantLib::Bicubic`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bicubic;

impl Interpolator2D for Bicubic {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Interpolation2D> {
        Ok(BicubicSpline::new(x, y, z)?.into_interpolation2d())
    }
}
