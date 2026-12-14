//! Flat extrapolation decorator for 1-D interpolations matching
//! `ql/math/interpolations/flatextrapolation.hpp`.

use crate::interpolations::extrapolation::Extrapolator;
use crate::interpolations::interpolation::{
    Interpolation, Interpolation1D, InterpolationImpl, check_range_1d,
};
use rustingale_core::{Real, Result};

#[derive(Debug, Clone)]
struct FlatExtrapolatorImpl {
    decorated: Interpolation,
}

impl FlatExtrapolatorImpl {
    fn new(mut decorated: Interpolation) -> Result<Self> {
        decorated.update()?;
        Ok(Self { decorated })
    }

    #[inline]
    fn bind(&self, x: Real) -> Real {
        x.clamp(self.decorated.x_min(), self.decorated.x_max())
    }
}

impl InterpolationImpl for FlatExtrapolatorImpl {
    fn update(&mut self) -> Result<()> {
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

    fn y_values(&self) -> &[Real] {
        self.decorated.y_values()
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.decorated.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        self.decorated.value_with_extrapolation(self.bind(x), true)
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        let x_min = self.x_min();
        let x_max = self.x_max();
        if x < x_min {
            let p_min = self.decorated.primitive_with_extrapolation(x_min, true)?;
            let v_min = self.decorated.value_with_extrapolation(x_min, true)?;
            return Ok(p_min + v_min * (x - x_min));
        }
        if x > x_max {
            let p_max = self.decorated.primitive_with_extrapolation(x_max, true)?;
            let v_max = self.decorated.value_with_extrapolation(x_max, true)?;
            return Ok(p_max + v_max * (x - x_max));
        }
        self.decorated.primitive_with_extrapolation(x, true)
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        if x < self.x_min() || x > self.x_max() {
            return Ok(0.0);
        }
        self.decorated.derivative_with_extrapolation(x, true)
    }

    fn second_derivative(&self, x: Real) -> Result<Real> {
        if x < self.x_min() || x > self.x_max() {
            return Ok(0.0);
        }
        self.decorated.second_derivative_with_extrapolation(x, true)
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.decorated.set_y_values(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Decorator that turns any 1-D interpolation into one that extrapolates flat
/// (clamping to boundary values) outside the original data range (`QuantLib::FlatExtrapolator`).
#[derive(Debug, Clone)]
pub struct FlatExtrapolator {
    impl_: FlatExtrapolatorImpl,
    extrapolate: bool,
}

impl FlatExtrapolator {
    /// Creates a `FlatExtrapolator` wrapping `decorated` (calling `decorated.update()`).
    pub fn new(decorated: Interpolation) -> Result<Self> {
        Ok(Self {
            impl_: FlatExtrapolatorImpl::new(decorated)?,
            extrapolate: false,
        })
    }

    /// Converts this wrapper into a polymorphic [`Interpolation`] handle.
    pub fn into_interpolation(self) -> Interpolation {
        let mut interp = Interpolation::from_impl(Box::new(self.impl_));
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

    /// Minimum `x` coordinate in the grid.
    pub fn x_min(&self) -> Real {
        self.impl_.x_min()
    }

    /// Maximum `x` coordinate in the grid.
    pub fn x_max(&self) -> Real {
        self.impl_.x_max()
    }

    /// Returns a slice of the `x` coordinates.
    pub fn x_values(&self) -> &[Real] {
        self.impl_.x_values()
    }

    /// Returns a slice of the `y` coordinates.
    pub fn y_values(&self) -> &[Real] {
        self.impl_.y_values()
    }

    /// Returns `true` if `x` lies within `[x_min, x_max]`.
    pub fn is_in_range(&self, x: Real) -> bool {
        self.impl_.is_in_range(x)
    }

    /// Evaluates the interpolated value at `x` (respecting `allows_extrapolation()`).
    pub fn value(&self, x: Real) -> Result<Real> {
        self.value_with_extrapolation(x, false)
    }

    /// Evaluates the interpolated value at `x`, optionally allowing extrapolation.
    pub fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.x_min(),
            self.x_max(),
            self.is_in_range(x),
        )?;
        self.impl_.value(x)
    }

    /// Evaluates the primitive at `x` (respecting `allows_extrapolation()`).
    pub fn primitive(&self, x: Real) -> Result<Real> {
        self.primitive_with_extrapolation(x, false)
    }

    /// Evaluates the primitive at `x`, optionally allowing extrapolation.
    pub fn primitive_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.x_min(),
            self.x_max(),
            self.is_in_range(x),
        )?;
        self.impl_.primitive(x)
    }

    /// Evaluates the first derivative at `x` (respecting `allows_extrapolation()`).
    pub fn derivative(&self, x: Real) -> Result<Real> {
        self.derivative_with_extrapolation(x, false)
    }

    /// Evaluates the first derivative at `x`, optionally allowing extrapolation.
    pub fn derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.x_min(),
            self.x_max(),
            self.is_in_range(x),
        )?;
        self.impl_.derivative(x)
    }

    /// Evaluates the second derivative at `x` (respecting `allows_extrapolation()`).
    pub fn second_derivative(&self, x: Real) -> Result<Real> {
        self.second_derivative_with_extrapolation(x, false)
    }

    /// Evaluates the second derivative at `x`, optionally allowing extrapolation.
    pub fn second_derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.x_min(),
            self.x_max(),
            self.is_in_range(x),
        )?;
        self.impl_.second_derivative(x)
    }

    /// Recomputes internal interpolation state.
    pub fn update(&mut self) -> Result<()> {
        self.impl_.update()
    }
}

impl From<FlatExtrapolator> for Interpolation {
    fn from(value: FlatExtrapolator) -> Self {
        value.into_interpolation()
    }
}

impl Extrapolator for FlatExtrapolator {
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

impl Interpolation1D for FlatExtrapolator {
    fn x_min(&self) -> Real {
        Self::x_min(self)
    }

    fn x_max(&self) -> Real {
        Self::x_max(self)
    }

    fn x_values(&self) -> &[Real] {
        Self::x_values(self)
    }

    fn y_values(&self) -> &[Real] {
        Self::y_values(self)
    }

    fn is_in_range(&self, x: Real) -> bool {
        Self::is_in_range(self, x)
    }

    fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        Self::value_with_extrapolation(self, x, allow_extrapolation)
    }

    fn primitive_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        Self::primitive_with_extrapolation(self, x, allow_extrapolation)
    }

    fn derivative_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        Self::derivative_with_extrapolation(self, x, allow_extrapolation)
    }

    fn second_derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        Self::second_derivative_with_extrapolation(self, x, allow_extrapolation)
    }

    fn update(&mut self) -> Result<()> {
        Self::update(self)
    }
}
