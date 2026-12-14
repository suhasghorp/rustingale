//! Base 2-D interpolation traits, grid utilities, and handle matching
//! `ql/math/interpolations/interpolation2d.hpp`.

use crate::interpolations::extrapolation::Extrapolator;
use crate::matrix::Matrix;
use rustingale_core::{Real, Result, Size, close, ql_require};
use std::fmt;

/// Shared 2-D grid storage `(x, y, z)` matching `Interpolation2D::templateImpl`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GridData2D {
    pub(crate) x: Vec<Real>,
    pub(crate) y: Vec<Real>,
    pub(crate) z: Matrix,
}

impl GridData2D {
    /// Creates validated 2-D grid storage requiring at least 2 points in both `x` and `y`.
    pub(crate) fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Self> {
        ql_require!(
            x.len() >= 2,
            "not enough x points to interpolate: at least 2 required, {} provided",
            x.len()
        );
        ql_require!(
            y.len() >= 2,
            "not enough y points to interpolate: at least 2 required, {} provided",
            y.len()
        );
        ql_require!(
            x.iter().all(|xi| xi.is_finite()) && x.windows(2).all(|w| w[0] < w[1]),
            "x coordinates must be finite and strictly increasing"
        );
        ql_require!(
            y.iter().all(|yi| yi.is_finite()) && y.windows(2).all(|w| w[0] < w[1]),
            "y coordinates must be finite and strictly increasing"
        );
        Ok(Self { x, y, z })
    }

    #[inline]
    pub(crate) fn x_min(&self) -> Real {
        self.x[0]
    }

    #[inline]
    pub(crate) fn x_max(&self) -> Real {
        self.x[self.x.len() - 1]
    }

    #[inline]
    pub(crate) fn y_min(&self) -> Real {
        self.y[0]
    }

    #[inline]
    pub(crate) fn y_max(&self) -> Real {
        self.y[self.y.len() - 1]
    }

    #[inline]
    pub(crate) fn locate_x(&self, val: Real) -> Size {
        let n = self.x.len();
        if val < self.x[0] {
            0
        } else if val > self.x[n - 1] {
            n - 2
        } else {
            let upper = self.x[..n - 1].partition_point(|&xi| xi <= val);
            upper.saturating_sub(1)
        }
    }

    #[inline]
    pub(crate) fn locate_y(&self, val: Real) -> Size {
        let n = self.y.len();
        if val < self.y[0] {
            0
        } else if val > self.y[n - 1] {
            n - 2
        } else {
            let upper = self.y[..n - 1].partition_point(|&yi| yi <= val);
            upper.saturating_sub(1)
        }
    }

    #[inline]
    pub(crate) fn is_in_range(&self, x: Real, y: Real) -> bool {
        let x1 = self.x_min();
        let x2 = self.x_max();
        let x_ok = (x >= x1 && x <= x2) || close(x, x1) || close(x, x2);
        if !x_ok {
            return false;
        }
        let y1 = self.y_min();
        let y2 = self.y_max();
        (y >= y1 && y <= y2) || close(y, y1) || close(y, y2)
    }
}

/// Object-safe implementation trait for 2-D interpolations (`Interpolation2D::Impl`).
pub trait Interpolation2DImpl: Send + Sync {
    /// Recomputes internal interpolation state.
    fn calculate(&mut self) -> Result<()>;

    /// Minimum `x` coordinate.
    fn x_min(&self) -> Real;

    /// Maximum `x` coordinate.
    fn x_max(&self) -> Real;

    /// Slice of `x` coordinates.
    fn x_values(&self) -> &[Real];

    /// Locates interval index for `x`.
    fn locate_x(&self, x: Real) -> Size;

    /// Minimum `y` coordinate.
    fn y_min(&self) -> Real;

    /// Maximum `y` coordinate.
    fn y_max(&self) -> Real;

    /// Slice of `y` coordinates.
    fn y_values(&self) -> &[Real];

    /// Locates interval index for `y`.
    fn locate_y(&self, y: Real) -> Size;

    /// Reference to the tabulated `z` matrix.
    fn z_data(&self) -> &Matrix;

    /// Mutable reference to the tabulated `z` matrix.
    fn z_data_mut(&mut self) -> &mut Matrix;

    /// Updates `(x, y, z)` data in place.
    fn set_data(&mut self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<()>;

    /// Returns `true` if `(x, y)` lies within `[x_min, x_max] x [y_min, y_max]`.
    fn is_in_range(&self, x: Real, y: Real) -> bool;

    /// Evaluates the interpolated value at `(x, y)` without checking range bounds.
    fn value(&self, x: Real, y: Real) -> Result<Real>;

    /// Clones this implementation into a boxed trait object.
    fn clone_box(&self) -> Box<dyn Interpolation2DImpl>;
}

/// Polymorphic 2-D interpolation trait implemented by [`Interpolation2D`] and all concrete
/// 2-D interpolation types.
pub trait Interpolation2DTrait: Extrapolator + Send + Sync {
    /// Minimum `x` coordinate.
    fn x_min(&self) -> Real;

    /// Maximum `x` coordinate.
    fn x_max(&self) -> Real;

    /// Slice of `x` coordinates.
    fn x_values(&self) -> &[Real];

    /// Locates interval index for `x`.
    fn locate_x(&self, x: Real) -> Size;

    /// Minimum `y` coordinate.
    fn y_min(&self) -> Real;

    /// Maximum `y` coordinate.
    fn y_max(&self) -> Real;

    /// Slice of `y` coordinates.
    fn y_values(&self) -> &[Real];

    /// Locates interval index for `y`.
    fn locate_y(&self, y: Real) -> Size;

    /// Reference to the tabulated `z` matrix.
    fn z_data(&self) -> &Matrix;

    /// Returns `true` if `(x, y)` is in range.
    fn is_in_range(&self, x: Real, y: Real) -> bool;

    /// Evaluates the interpolated value at `(x, y)` (respecting `allows_extrapolation()`).
    fn value(&self, x: Real, y: Real) -> Result<Real> {
        self.value_with_extrapolation(x, y, false)
    }

    /// Evaluates the interpolated value at `(x, y)`, optionally allowing extrapolation.
    fn value_with_extrapolation(&self, x: Real, y: Real, allow_extrapolation: bool)
    -> Result<Real>;

    /// Recomputes internal interpolation state.
    fn update(&mut self) -> Result<()>;
}

/// Checks that `(x, y)` is in range or extrapolation is allowed.
#[inline]
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub(crate) fn check_range_2d(
    x: Real,
    y: Real,
    allow_extrapolation: bool,
    instance_extrapolates: bool,
    x_min: Real,
    x_max: Real,
    y_min: Real,
    y_max: Real,
    in_range: bool,
) -> Result<()> {
    ql_require!(
        allow_extrapolation || instance_extrapolates || in_range,
        "interpolation range is [{x_min}, {x_max}] x [{y_min}, {y_max}]: extrapolation at ({x}, {y}) not allowed"
    );
    Ok(())
}

/// Polymorphic 2-D interpolation handle (`QuantLib::Interpolation2D`).
pub struct Interpolation2D {
    impl_: Box<dyn Interpolation2DImpl>,
    extrapolate: bool,
}

impl Clone for Interpolation2D {
    fn clone(&self) -> Self {
        Self {
            impl_: self.impl_.clone_box(),
            extrapolate: self.extrapolate,
        }
    }
}

impl fmt::Debug for Interpolation2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interpolation2D")
            .field("x_min", &self.impl_.x_min())
            .field("x_max", &self.impl_.x_max())
            .field("y_min", &self.impl_.y_min())
            .field("y_max", &self.impl_.y_max())
            .field("extrapolate", &self.extrapolate)
            .finish()
    }
}

impl Interpolation2D {
    /// Creates an [`Interpolation2D`] from a boxed [`Interpolation2DImpl`].
    pub fn from_impl(impl_: Box<dyn Interpolation2DImpl>) -> Self {
        Self {
            impl_,
            extrapolate: false,
        }
    }

    /// Evaluates the interpolated value at `(x, y)` (respecting `allows_extrapolation()`).
    pub fn value(&self, x: Real, y: Real) -> Result<Real> {
        Interpolation2DTrait::value(self, x, y)
    }

    /// Evaluates the interpolated value at `(x, y)`, optionally allowing extrapolation.
    pub fn value_with_extrapolation(
        &self,
        x: Real,
        y: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        Interpolation2DTrait::value_with_extrapolation(self, x, y, allow_extrapolation)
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

    /// Mutable reference to the tabulated `z` matrix.
    pub fn z_data_mut(&mut self) -> &mut Matrix {
        self.impl_.z_data_mut()
    }

    /// Replaces `(x, y, z)` data in place.
    pub fn set_data(&mut self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<()> {
        self.impl_.set_data(x, y, z)
    }

    /// Returns `true` if `(x, y)` is in range.
    pub fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.impl_.is_in_range(x, y)
    }

    /// Recomputes internal interpolation state.
    pub fn update(&mut self) -> Result<()> {
        self.impl_.calculate()
    }
}

impl Extrapolator for Interpolation2D {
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

impl Interpolation2DTrait for Interpolation2D {
    fn x_min(&self) -> Real {
        self.impl_.x_min()
    }

    fn x_max(&self) -> Real {
        self.impl_.x_max()
    }

    fn x_values(&self) -> &[Real] {
        self.impl_.x_values()
    }

    fn locate_x(&self, x: Real) -> Size {
        self.impl_.locate_x(x)
    }

    fn y_min(&self) -> Real {
        self.impl_.y_min()
    }

    fn y_max(&self) -> Real {
        self.impl_.y_max()
    }

    fn y_values(&self) -> &[Real] {
        self.impl_.y_values()
    }

    fn locate_y(&self, y: Real) -> Size {
        self.impl_.locate_y(y)
    }

    fn z_data(&self) -> &Matrix {
        self.impl_.z_data()
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.impl_.is_in_range(x, y)
    }

    fn value_with_extrapolation(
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
            self.impl_.x_min(),
            self.impl_.x_max(),
            self.impl_.y_min(),
            self.impl_.y_max(),
            self.impl_.is_in_range(x, y),
        )?;
        self.impl_.value(x, y)
    }

    fn update(&mut self) -> Result<()> {
        self.impl_.calculate()
    }
}

/// Factory interface for 2-D interpolation schemes (e.g. [`Bilinear`](super::Bilinear),
/// [`Bicubic`](super::Bicubic)).
pub trait Interpolator2D: Send + Sync {
    /// Creates and initializes an [`Interpolation2D`] from `(x, y, z)` data.
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<Interpolation2D>;
}

/// Macro implementing [`Extrapolator`], [`Interpolation2DTrait`], `From<T> for Interpolation2D`,
/// and inherent forwarding methods for concrete 2-D interpolation wrappers.
macro_rules! impl_interpolation2d_boilerplate {
    ($name:ident, $impl_type:ty) => {
        impl $name {
            /// Converts this interpolation into a polymorphic
            /// [`Interpolation2D`](crate::interpolations::Interpolation2D) handle.
            pub fn into_interpolation2d(
                self,
            ) -> $crate::interpolations::interpolation2d::Interpolation2D {
                let mut interp =
                    $crate::interpolations::interpolation2d::Interpolation2D::from_impl(Box::new(
                        self.impl_,
                    ));
                if self.extrapolate {
                    $crate::interpolations::extrapolation::Extrapolator::enable_extrapolation(
                        &mut interp,
                    );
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

            /// Sets whether extrapolation is enabled.
            pub fn set_extrapolation(&mut self, allow: bool) {
                self.extrapolate = allow;
            }

            /// Returns `true` if extrapolation is currently enabled.
            pub const fn allows_extrapolation(&self) -> bool {
                self.extrapolate
            }

            /// Minimum `x` coordinate.
            pub fn x_min(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::x_min(
                    &self.impl_,
                )
            }

            /// Maximum `x` coordinate.
            pub fn x_max(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::x_max(
                    &self.impl_,
                )
            }

            /// Slice of `x` coordinates.
            pub fn x_values(&self) -> &[rustingale_core::Real] {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::x_values(
                    &self.impl_,
                )
            }

            /// Locates interval index for `x`.
            pub fn locate_x(&self, x: rustingale_core::Real) -> rustingale_core::Size {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::locate_x(
                    &self.impl_,
                    x,
                )
            }

            /// Minimum `y` coordinate.
            pub fn y_min(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::y_min(
                    &self.impl_,
                )
            }

            /// Maximum `y` coordinate.
            pub fn y_max(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::y_max(
                    &self.impl_,
                )
            }

            /// Slice of `y` coordinates.
            pub fn y_values(&self) -> &[rustingale_core::Real] {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::y_values(
                    &self.impl_,
                )
            }

            /// Locates interval index for `y`.
            pub fn locate_y(&self, y: rustingale_core::Real) -> rustingale_core::Size {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::locate_y(
                    &self.impl_,
                    y,
                )
            }

            /// Reference to the tabulated `z` matrix.
            pub fn z_data(&self) -> &$crate::matrix::Matrix {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::z_data(
                    &self.impl_,
                )
            }

            /// Mutable reference to the tabulated `z` matrix.
            pub fn z_data_mut(&mut self) -> &mut $crate::matrix::Matrix {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::z_data_mut(
                    &mut self.impl_,
                )
            }

            /// Replaces `(x, y, z)` data in place.
            pub fn set_data(
                &mut self,
                x: Vec<rustingale_core::Real>,
                y: Vec<rustingale_core::Real>,
                z: $crate::matrix::Matrix,
            ) -> rustingale_core::Result<()> {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::set_data(
                    &mut self.impl_,
                    x,
                    y,
                    z,
                )
            }

            /// Returns `true` if `(x, y)` lies in range.
            pub fn is_in_range(&self, x: rustingale_core::Real, y: rustingale_core::Real) -> bool {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::is_in_range(
                    &self.impl_,
                    x,
                    y,
                )
            }

            /// Evaluates the interpolated value at `(x, y)` (respecting `allows_extrapolation()`).
            pub fn value(&self, x: rustingale_core::Real, y: rustingale_core::Real) -> rustingale_core::Result<rustingale_core::Real> {
                self.value_with_extrapolation(x, y, false)
            }

            /// Evaluates the interpolated value at `(x, y)`, optionally allowing extrapolation.
            pub fn value_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                y: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                $crate::interpolations::interpolation2d::check_range_2d(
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
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::value(
                    &self.impl_,
                    x,
                    y,
                )
            }

            /// Recomputes internal interpolation state.
            pub fn update(&mut self) -> rustingale_core::Result<()> {
                <$impl_type as $crate::interpolations::interpolation2d::Interpolation2DImpl>::calculate(
                    &mut self.impl_,
                )
            }
        }

        impl From<$name> for $crate::interpolations::interpolation2d::Interpolation2D {
            fn from(value: $name) -> Self {
                value.into_interpolation2d()
            }
        }

        impl $crate::interpolations::extrapolation::Extrapolator for $name {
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

        impl $crate::interpolations::interpolation2d::Interpolation2DTrait for $name {
            fn x_min(&self) -> rustingale_core::Real {
                Self::x_min(self)
            }

            fn x_max(&self) -> rustingale_core::Real {
                Self::x_max(self)
            }

            fn x_values(&self) -> &[rustingale_core::Real] {
                Self::x_values(self)
            }

            fn locate_x(&self, x: rustingale_core::Real) -> rustingale_core::Size {
                Self::locate_x(self, x)
            }

            fn y_min(&self) -> rustingale_core::Real {
                Self::y_min(self)
            }

            fn y_max(&self) -> rustingale_core::Real {
                Self::y_max(self)
            }

            fn y_values(&self) -> &[rustingale_core::Real] {
                Self::y_values(self)
            }

            fn locate_y(&self, y: rustingale_core::Real) -> rustingale_core::Size {
                Self::locate_y(self, y)
            }

            fn z_data(&self) -> &$crate::matrix::Matrix {
                Self::z_data(self)
            }

            fn is_in_range(&self, x: rustingale_core::Real, y: rustingale_core::Real) -> bool {
                Self::is_in_range(self, x, y)
            }

            fn value_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                y: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                Self::value_with_extrapolation(self, x, y, allow_extrapolation)
            }

            fn update(&mut self) -> rustingale_core::Result<()> {
                Self::update(self)
            }
        }
    };
}

pub(crate) use impl_interpolation2d_boilerplate;
