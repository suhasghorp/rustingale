//! Forward-flat 1-D interpolation matching `ql/math/interpolations/forwardflatinterpolation.hpp`.

use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use rustingale_core::{Real, Result, Size};

/// Forward-flat interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForwardFlatInterpolationImpl {
    grid: GridData,
    primitive: Vec<Real>,
    n: Size,
}

impl ForwardFlatInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let grid = GridData::new(x, y, ForwardFlat::REQUIRED_POINTS)?;
        let n = grid.len();
        Ok(Self {
            grid,
            primitive: vec![0.0; n],
            n,
        })
    }
}

impl InterpolationImpl for ForwardFlatInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        self.primitive[0] = 0.0;
        for i in 1..self.n {
            let dx = self.grid.x[i] - self.grid.x[i - 1];
            self.primitive[i] = self.primitive[i - 1] + dx * self.grid.y[i - 1];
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
        if x >= self.grid.x[self.n - 1] {
            return Ok(self.grid.y[self.n - 1]);
        }
        let i = self.grid.locate(x);
        Ok(self.grid.y[i])
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        let i = self.grid.locate(x);
        let dx = x - self.grid.x[i];
        Ok(self.primitive[i] + dx * self.grid.y[i])
    }

    fn derivative(&self, _x: Real) -> Result<Real> {
        Ok(0.0)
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

/// Forward-flat interpolation between discrete points (`QuantLib::ForwardFlatInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardFlatInterpolation {
    impl_: ForwardFlatInterpolationImpl,
    extrapolate: bool,
}

impl ForwardFlatInterpolation {
    /// Creates and initializes a `ForwardFlatInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        Self::with_update(x, y, true)
    }

    /// Creates a `ForwardFlatInterpolation`, optionally deferring `update()`.
    pub fn with_update(x: Vec<Real>, y: Vec<Real>, update: bool) -> Result<Self> {
        let mut impl_ = ForwardFlatInterpolationImpl::new(x, y)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(ForwardFlatInterpolation, ForwardFlatInterpolationImpl);

/// Forward-flat interpolation factory and traits (`QuantLib::ForwardFlat`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ForwardFlat;

impl ForwardFlat {
    /// Whether this scheme is global (`false`).
    pub const GLOBAL: bool = false;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;
}

impl Interpolator for ForwardFlat {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(ForwardFlatInterpolation::new(x, y)?.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(ForwardFlatInterpolation::with_update(x, y, false)?.into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
