//! Flat extrapolation decorator for 2-D interpolations matching
//! `ql/math/interpolations/flatextrapolation2d.hpp`.

use crate::interpolations::extrapolation::Extrapolator;
use crate::interpolations::interpolation2d::{
    Interpolation2D, Interpolation2DImpl, Interpolation2DTrait, check_range_2d,
};
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size};

#[derive(Debug, Clone)]
struct FlatExtrapolator2DImpl {
    decorated: Interpolation2D,
}

impl FlatExtrapolator2DImpl {
    fn new(mut decorated: Interpolation2D) -> Result<Self> {
        decorated.update()?;
        Ok(Self { decorated })
    }

    #[inline]
    fn bind_x(&self, x: Real) -> Real {
        x.clamp(self.decorated.x_min(), self.decorated.x_max())
    }

    #[inline]
    fn bind_y(&self, y: Real) -> Real {
        y.clamp(self.decorated.y_min(), self.decorated.y_max())
    }
}

impl Interpolation2DImpl for FlatExtrapolator2DImpl {
    fn calculate(&mut self) -> Result<()> {
        self.decorated.update()
    }

    fn x_min(&self) -> Real {
        self.decorated.x_min()
    }

    fn x_max(&self) -> Real {
        self.decorated.x_max()
    }

    fn x_values(&self) -> &[Real] {
        self.decorated.x_values()
    }

    fn locate_x(&self, x: Real) -> Size {
        self.decorated.locate_x(x)
    }

    fn y_min(&self) -> Real {
        self.decorated.y_min()
    }

    fn y_max(&self) -> Real {
        self.decorated.y_max()
    }

    fn y_values(&self) -> &[Real] {
        self.decorated.y_values()
    }

    fn locate_y(&self, y: Real) -> Size {
        self.decorated.locate_y(y)
    }

    fn z_data(&self) -> &Matrix {
        self.decorated.z_data()
    }

    fn z_data_mut(&mut self) -> &mut Matrix {
        self.decorated.z_data_mut()
    }

    fn set_data(&mut self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<()> {
        self.decorated.set_data(x, y, z)
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.decorated.is_in_range(x, y)
    }

    fn value(&self, x: Real, y: Real) -> Result<Real> {
        let bx = self.bind_x(x);
        let by = self.bind_y(y);
        self.decorated.value_with_extrapolation(bx, by, true)
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// Decorator that turns any 2-D interpolation into one that extrapolates flat
/// outside the original `[x_min, x_max] x [y_min, y_max]` domain (`QuantLib::FlatExtrapolator2D`).
#[derive(Debug, Clone)]
pub struct FlatExtrapolator2D {
    impl_: FlatExtrapolator2DImpl,
    extrapolate: bool,
}

impl FlatExtrapolator2D {
    /// Creates a `FlatExtrapolator2D` wrapping `decorated`.
    pub fn new(decorated: Interpolation2D) -> Result<Self> {
        Ok(Self {
            impl_: FlatExtrapolator2DImpl::new(decorated)?,
            extrapolate: false,
        })
    }

    /// Converts this wrapper into a polymorphic [`Interpolation2D`] handle.
    pub fn into_interpolation2d(self) -> Interpolation2D {
        let mut interp = Interpolation2D::from_impl(Box::new(self.impl_));
        if self.extrapolate {
            Extrapolator::enable_extrapolation(&mut interp);
        }
        interp
    }

    /// Enables extrapolation in subsequent evaluation calls.
    pub fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    /// Disables extrapolation in subsequent evaluation calls.
    pub fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    /// Returns `true` if extrapolation is currently enabled.
    pub const fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }

    /// Minimum `x` coordinate.
    pub fn x_min(&self) -> Real {
        self.impl_.x_min()
    }

    /// Maximum `x` coordinate.
    pub fn x_max(&self) -> Real {
        self.impl_.x_max()
    }

    /// Slice of `x` coordinates.
    pub fn x_values(&self) -> &[Real] {
        self.impl_.x_values()
    }

    /// Locates interval index for `x`.
    pub fn locate_x(&self, x: Real) -> Size {
        self.impl_.locate_x(x)
    }

    /// Minimum `y` coordinate.
    pub fn y_min(&self) -> Real {
        self.impl_.y_min()
    }

    /// Maximum `y` coordinate.
    pub fn y_max(&self) -> Real {
        self.impl_.y_max()
    }

    /// Slice of `y` coordinates.
    pub fn y_values(&self) -> &[Real] {
        self.impl_.y_values()
    }

    /// Locates interval index for `y`.
    pub fn locate_y(&self, y: Real) -> Size {
        self.impl_.locate_y(y)
    }

    /// Reference to the tabulated `z` matrix.
    pub fn z_data(&self) -> &Matrix {
        self.impl_.z_data()
    }

    /// Returns `true` if `(x, y)` lies in range.
    pub fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.impl_.is_in_range(x, y)
    }

    /// Evaluates the interpolated value at `(x, y)` (respecting `allows_extrapolation()`).
    pub fn value(&self, x: Real, y: Real) -> Result<Real> {
        self.value_with_extrapolation(x, y, false)
    }

    /// Evaluates the interpolated value at `(x, y)`, optionally allowing extrapolation.
    pub fn value_with_extrapolation(
        &self,
        x: Real,
        y: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        check_range_2d(
            x,
            y,
            allow_extrapolation,
            self.extrapolate,
            self.x_min(),
            self.x_max(),
            self.y_min(),
            self.y_max(),
            self.is_in_range(x, y),
        )?;
        self.impl_.value(x, y)
    }

    /// Recomputes internal interpolation state.
    pub fn update(&mut self) -> Result<()> {
        self.impl_.calculate()
    }
}

impl From<FlatExtrapolator2D> for Interpolation2D {
    fn from(value: FlatExtrapolator2D) -> Self {
        value.into_interpolation2d()
    }
}

impl Extrapolator for FlatExtrapolator2D {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl Interpolation2DTrait for FlatExtrapolator2D {
    fn x_min(&self) -> Real {
        Self::x_min(self)
    }

    fn x_max(&self) -> Real {
        Self::x_max(self)
    }

    fn x_values(&self) -> &[Real] {
        Self::x_values(self)
    }

    fn locate_x(&self, x: Real) -> Size {
        Self::locate_x(self, x)
    }

    fn y_min(&self) -> Real {
        Self::y_min(self)
    }

    fn y_max(&self) -> Real {
        Self::y_max(self)
    }

    fn y_values(&self) -> &[Real] {
        Self::y_values(self)
    }

    fn locate_y(&self, y: Real) -> Size {
        Self::locate_y(self, y)
    }

    fn z_data(&self) -> &Matrix {
        Self::z_data(self)
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        Self::is_in_range(self, x, y)
    }

    fn value_with_extrapolation(
        &self,
        x: Real,
        y: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        Self::value_with_extrapolation(self, x, y, allow_extrapolation)
    }

    fn update(&mut self) -> Result<()> {
        Self::update(self)
    }
}
