//! Polynomial-spline 2-D interpolation matching
//! `ql/experimental/inflation/polynomial2Dspline.hpp`.

use crate::interpolations::cubic::{
    BoundaryCondition, CubicInterpolation, DerivativeApprox, MonotonicCubicNaturalSpline,
};
use crate::interpolations::interpolation2d::{
    GridData2D, Interpolation2D, Interpolation2DImpl, Interpolator2D,
    impl_interpolation2d_boilerplate,
};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, ql_require};

/// Polynomial-spline interpolation implementation.
#[derive(Debug, Clone)]
pub(crate) struct Polynomial2DSplineImpl {
    grid: GridData2D,
    /// One interpolation along `y` for each `x`.
    polynomials: Vec<CubicInterpolation>,
}

impl Polynomial2DSplineImpl {
    fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        Self::check_sizes(&x, &y, &z)?;
        let mut me = Self {
            grid: GridData2D::new(x, y, z)?,
            polynomials: Vec::new(),
        };
        me.calculate()?;
        Ok(me)
    }

    fn check_sizes(x: &[Real], y: &[Real], z: &Matrix) -> Result<()> {
        ql_require!(
            z.rows() == y.len() && z.columns() == x.len(),
            "z matrix dimensions ({}x{}) do not match y ({}) x x ({})",
            z.rows(),
            z.columns(),
            y.len(),
            x.len()
        );
        Ok(())
    }
}

impl Interpolation2DImpl for Polynomial2DSplineImpl {
    fn calculate(&mut self) -> Result<()> {
        let grid = &self.grid;
        self.polynomials = (0..grid.z.columns())
            .map(|j| {
                CubicInterpolation::new(
                    grid.y.clone(),
                    (0..grid.z.rows()).map(|i| grid.z[(i, j)]).collect(),
                    DerivativeApprox::Parabolic,
                    false,
                    BoundaryCondition::SecondDerivative,
                    0.0,
                    BoundaryCondition::SecondDerivative,
                    0.0,
                )
            })
            .collect::<Result<_>>()?;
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
        Self::check_sizes(&x, &y, &z)?;
        self.grid = GridData2D::new(x, y, z)?;
        self.calculate()
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.grid.is_in_range(x, y)
    }

    fn value(&self, x: Real, y: Real) -> Result<Real> {
        let section = self
            .polynomials
            .iter()
            .map(|p| p.value_with_extrapolation(y, true))
            .collect::<Result<Vec<_>>>()?;
        MonotonicCubicNaturalSpline::new(self.grid.x.clone(), section)?
            .value_with_extrapolation(x, true)
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// Interpolation by parabolas along `y` and a monotonic natural cubic spline
/// along `x` (`QuantLib::Polynomial2DSpline`).
#[derive(Debug, Clone)]
pub struct Polynomial2DSpline {
    impl_: Polynomial2DSplineImpl,
    extrapolate: bool,
}

impl Polynomial2DSpline {
    /// Creates the interpolation of `z`, whose rows belong to the values of
    /// `y` and whose columns to those of `x`.
    ///
    /// # Errors
    /// Returns an error if the sizes do not match, or `x` or `y` is not
    /// increasing.
    pub fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        Ok(Self {
            impl_: Polynomial2DSplineImpl::new(x, y, z)?,
            extrapolate: false,
        })
    }
}

impl_interpolation2d_boilerplate!(Polynomial2DSpline, Polynomial2DSplineImpl);

/// Factory of [`Polynomial2DSpline`]s (`QuantLib::Polynomial`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Polynomial2D;

impl Interpolator2D for Polynomial2D {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Interpolation2D> {
        Ok(Polynomial2DSpline::new(x, y, z)?.into_interpolation2d())
    }
}
