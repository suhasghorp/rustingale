//! Linear 1-D interpolation matching `ql/math/interpolations/linearinterpolation.hpp`.

use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use rustingale_core::{Real, Result, Size};

/// Linear interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinearInterpolationImpl {
    grid: GridData,
    primitive_const: Vec<Real>,
    s: Vec<Real>,
}

impl LinearInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let grid = GridData::new(x, y, Linear::REQUIRED_POINTS)?;
        let n = grid.len();
        Ok(Self {
            grid,
            primitive_const: vec![0.0; n],
            s: vec![0.0; n],
        })
    }
}

impl InterpolationImpl for LinearInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        self.primitive_const[0] = 0.0;
        for i in 1..self.grid.len() {
            let dx = self.grid.x[i] - self.grid.x[i - 1];
            self.s[i - 1] = (self.grid.y[i] - self.grid.y[i - 1]) / dx;
            self.primitive_const[i] =
                self.primitive_const[i - 1] + dx * (self.grid.y[i - 1] + 0.5 * dx * self.s[i - 1]);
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
        let i = self.grid.locate(x);
        Ok(self.grid.y[i] + (x - self.grid.x[i]) * self.s[i])
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        let i = self.grid.locate(x);
        let dx = x - self.grid.x[i];
        Ok(self.primitive_const[i] + dx * (self.grid.y[i] + 0.5 * dx * self.s[i]))
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        let i = self.grid.locate(x);
        Ok(self.s[i])
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Ok(0.0)
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Linear interpolation between discrete points (`QuantLib::LinearInterpolation`).
///
/// # Examples
///
/// ```
/// use rustingale_math::LinearInterpolation;
///
/// let interp = LinearInterpolation::new(vec![0.0, 1.0, 2.0], vec![0.0, 2.0, 4.0])?;
/// assert!((interp.value(1.5)? - 3.0).abs() < 1e-12);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LinearInterpolation {
    impl_: LinearInterpolationImpl,
    extrapolate: bool,
}

impl LinearInterpolation {
    /// Creates and initializes a `LinearInterpolation` from sorted `x` and corresponding `y` values.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        Self::with_update(x, y, true)
    }

    /// Creates a `LinearInterpolation`, optionally deferring coefficient computation until `update()`.
    pub fn with_update(x: Vec<Real>, y: Vec<Real>, update: bool) -> Result<Self> {
        let mut impl_ = LinearInterpolationImpl::new(x, y)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(LinearInterpolation, LinearInterpolationImpl);

/// Linear interpolation factory and traits (`QuantLib::Linear`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Linear;

impl Linear {
    /// Whether this scheme is global (`false`).
    pub const GLOBAL: bool = false;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;
}

impl Interpolator for Linear {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LinearInterpolation::new(x, y)?.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LinearInterpolation::with_update(x, y, false)?.into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
