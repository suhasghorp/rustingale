//! Linear 1-D interpolation with flat extrapolation, matching `LinearFlat` in
//! `ql/experimental/shortrate/generalizedhullwhite.hpp`.

use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use rustingale_core::{Real, Result, Size};

/// Linear interpolation with flat extrapolation, implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinearFlatInterpolationImpl {
    grid: GridData,
    primitive_const: Vec<Real>,
    s: Vec<Real>,
}

impl LinearFlatInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        let grid = GridData::new(x, y, LinearFlat::REQUIRED_POINTS)?;
        let n = grid.len();
        Ok(Self {
            grid,
            primitive_const: vec![0.0; n],
            s: vec![0.0; n],
        })
    }
}

impl InterpolationImpl for LinearFlatInterpolationImpl {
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
        let last = self.grid.len() - 1;
        Ok(if x <= self.x_min() {
            self.grid.y[0]
        } else if x >= self.x_max() {
            self.grid.y[last]
        } else {
            let i = self.grid.locate(x);
            self.grid.y[i] + (x - self.grid.x[i]) * self.s[i]
        })
    }

    /// Outside the points, that of the flat extrapolation; C++ goes on with
    /// the slope of the first and last segments.
    fn primitive(&self, x: Real) -> Result<Real> {
        let last = self.grid.len() - 1;
        Ok(if x <= self.x_min() {
            (x - self.x_min()) * self.grid.y[0]
        } else if x >= self.x_max() {
            self.primitive_const[last] + (x - self.x_max()) * self.grid.y[last]
        } else {
            let i = self.grid.locate(x);
            let dx = x - self.grid.x[i];
            self.primitive_const[i] + dx * (self.grid.y[i] + 0.5 * dx * self.s[i])
        })
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        if self.grid.len() == 1 || !self.is_in_range(x) {
            return Ok(0.0);
        }
        Ok(self.s[self.grid.locate(x)])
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

/// Linear interpolation between discrete points, flat outside them
/// (`QuantLib::LinearFlatInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFlatInterpolation {
    impl_: LinearFlatInterpolationImpl,
    extrapolate: bool,
}

impl LinearFlatInterpolation {
    /// Creates and initializes a `LinearFlatInterpolation` from sorted `x` and corresponding `y` values.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        Self::with_update(x, y, true)
    }

    /// Creates a `LinearFlatInterpolation`, optionally deferring coefficient computation until `update()`.
    pub fn with_update(x: Vec<Real>, y: Vec<Real>, update: bool) -> Result<Self> {
        let mut impl_ = LinearFlatInterpolationImpl::new(x, y)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(LinearFlatInterpolation, LinearFlatInterpolationImpl);

/// Factory of linear interpolations with flat extrapolation (`QuantLib::LinearFlat`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LinearFlat;

impl LinearFlat {
    /// Whether this scheme is global (`false`).
    pub const GLOBAL: bool = false;
    /// Minimum number of points required (`1`).
    pub const REQUIRED_POINTS: Size = 1;
}

impl Interpolator for LinearFlat {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LinearFlatInterpolation::new(x, y)?.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LinearFlatInterpolation::with_update(x, y, false)?.into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrapolates_flat() {
        let mut f = LinearFlatInterpolation::new(vec![1.0, 2.0, 4.0], vec![1.0, 3.0, 2.0]).unwrap();
        assert!(f.value(6.0).is_err());
        f.enable_extrapolation();
        for (x, value, primitive, derivative) in [
            (0.0, 1.0, -1.0, 0.0),
            (1.0, 1.0, 0.0, 2.0),
            (1.5, 2.0, 0.75, 2.0),
            (3.0, 2.5, 4.75, -0.5),
            (4.0, 2.0, 7.0, -0.5),
            // QuantLib's primitives are 0 at 0 and 10 at 6
            (6.0, 2.0, 11.0, 0.0),
        ] {
            assert_eq!(f.value(x), Ok(value), "{x}");
            assert_eq!(f.primitive(x), Ok(primitive), "{x}");
            assert_eq!(f.derivative(x), Ok(derivative), "{x}");
            assert_eq!(f.second_derivative(x), Ok(0.0), "{x}");
        }
    }

    #[test]
    fn one_point_is_a_constant() {
        let mut f = LinearFlatInterpolation::new(vec![1.0], vec![3.0]).unwrap();
        f.enable_extrapolation();
        for x in [0.0, 1.0, 4.0] {
            assert_eq!(f.value(x), Ok(3.0));
            assert_eq!(f.primitive(x), Ok(3.0 * (x - 1.0)));
            assert_eq!(f.derivative(x), Ok(0.0));
        }
    }
}
