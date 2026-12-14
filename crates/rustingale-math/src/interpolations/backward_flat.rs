//! Backward-flat 1-D interpolation matching `ql/math/interpolations/backwardflatinterpolation.hpp`.

use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use rustingale_core::{Real, Result, Size};

/// Backward-flat interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BackwardFlatInterpolationImpl {
    grid: GridData,
    primitive: Vec<Real>,
}

impl BackwardFlatInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let grid = GridData::new(x, y, BackwardFlat::REQUIRED_POINTS)?;
        let n = grid.len();
        Ok(Self {
            grid,
            primitive: vec![0.0; n],
        })
    }
}

impl InterpolationImpl for BackwardFlatInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        let n = self.grid.len();
        self.primitive[0] = 0.0;
        for i in 1..n {
            let dx = self.grid.x[i] - self.grid.x[i - 1];
            self.primitive[i] = self.primitive[i - 1] + dx * self.grid.y[i];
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

    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    fn value(&self, x: Real) -> Result<Real> {
        if x <= self.grid.x[0] || self.grid.len() == 1 {
            return Ok(self.grid.y[0]);
        }
        let i = self.grid.locate(x);
        if x == self.grid.x[i] {
            Ok(self.grid.y[i])
        } else {
            Ok(self.grid.y[i + 1])
        }
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        if self.grid.len() == 1 {
            return Ok((x - self.grid.x[0]) * self.grid.y[0]);
        }
        let i = self.grid.locate(x);
        let dx = x - self.grid.x[i];
        Ok(self.primitive[i] + dx * self.grid.y[i + 1])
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

/// Backward-flat interpolation between discrete points (`QuantLib::BackwardFlatInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct BackwardFlatInterpolation {
    impl_: BackwardFlatInterpolationImpl,
    extrapolate: bool,
}

impl BackwardFlatInterpolation {
    /// Creates and initializes a `BackwardFlatInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        Self::with_update(x, y, true)
    }

    /// Creates a `BackwardFlatInterpolation`, optionally deferring `update()`.
    pub fn with_update(x: Vec<Real>, y: Vec<Real>, update: bool) -> Result<Self> {
        let mut impl_ = BackwardFlatInterpolationImpl::new(x, y)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(BackwardFlatInterpolation, BackwardFlatInterpolationImpl);

/// Backward-flat interpolation factory and traits (`QuantLib::BackwardFlat`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackwardFlat;

impl BackwardFlat {
    /// Whether this scheme is global (`false`).
    pub const GLOBAL: bool = false;
    /// Minimum number of points required (`1`).
    pub const REQUIRED_POINTS: Size = 1;
}

impl Interpolator for BackwardFlat {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(BackwardFlatInterpolation::new(x, y)?.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(BackwardFlatInterpolation::with_update(x, y, false)?.into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
