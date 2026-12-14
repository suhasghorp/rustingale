//! Base 1-D interpolation traits, grid utilities, and handle matching `ql/math/interpolation.hpp`.

use crate::interpolations::extrapolation::Extrapolator;
use rustingale_core::{Real, Result, Size, close, ql_require};
use std::fmt;

/// Shared grid storage `(x, y)` for 1-D interpolations matching `Interpolation::templateImpl`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GridData {
    pub(crate) x: Vec<Real>,
    pub(crate) y: Vec<Real>,
}

impl GridData {
    /// Creates validated grid storage requiring at least `required_points` points.
    pub(crate) fn new(x: Vec<Real>, y: Vec<Real>, required_points: Size) -> Result<Self> {
        ql_require!(
            x.windows(2).all(|w| w[0] < w[1]),
            "x coordinates must be strictly increasing"
        );
        Self::new_unordered(x, y, required_points)
    }

    /// Creates validated grid storage allowing non-ascending distinct `x` coordinates.
    pub(crate) fn new_unordered(
        x: Vec<Real>,
        mut y: Vec<Real>,
        required_points: Size,
    ) -> Result<Self> {
        ql_require!(
            x.len() >= required_points,
            "not enough points to interpolate: at least {required_points} required, {} provided",
            x.len()
        );
        ql_require!(
            x.iter().all(|xi| xi.is_finite()),
            "x coordinates must be finite"
        );
        ql_require!(
            y.len() >= x.len(),
            "y values length ({}) must be at least x values length ({})",
            y.len(),
            x.len()
        );
        y.truncate(x.len());
        Ok(Self { x, y })
    }

    pub(crate) fn set_y(&mut self, mut y: Vec<Real>) -> Result<()> {
        ql_require!(
            y.len() >= self.x.len(),
            "y values length ({}) must be at least x values length ({})",
            y.len(),
            self.x.len()
        );
        y.truncate(self.x.len());
        self.y = y;
        Ok(())
    }

    #[inline]
    pub(crate) fn len(&self) -> Size {
        self.x.len()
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
    pub(crate) fn is_in_range(&self, x: Real) -> bool {
        let x1 = self.x_min();
        let x2 = self.x_max();
        (x >= x1 && x <= x2) || close(x, x1) || close(x, x2)
    }

    /// Locates the interval index `i` such that `x[i] <= val < x[i + 1]`
    /// (clamped to `[0, n - 2]` when outside range), matching `templateImpl::locate`.
    #[inline]
    pub(crate) fn locate(&self, val: Real) -> Size {
        let n = self.x.len();
        if val < self.x[0] {
            0
        } else if val > self.x[n - 1] {
            n - 2
        } else {
            // std::upper_bound(xBegin, xEnd - 1, x) - xBegin - 1
            let upper = self.x[..n - 1].partition_point(|&xi| xi <= val);
            upper.saturating_sub(1)
        }
    }
}

/// Internal object-safe implementation trait for 1-D interpolations (`Interpolation::Impl`).
pub trait InterpolationImpl: Send + Sync {
    /// Recomputes cached interpolation coefficients from underlying `(x, y)` data.
    fn update(&mut self) -> Result<()>;

    /// Minimum `x` coordinate in the grid.
    fn x_min(&self) -> Real;

    /// Maximum `x` coordinate in the grid.
    fn x_max(&self) -> Real;

    /// Returns a slice of the `x` coordinates.
    fn x_values(&self) -> &[Real];

    /// Returns a slice of the `y` coordinates.
    fn y_values(&self) -> &[Real];

    /// Returns `true` if `x` lies within `[x_min, x_max]` (up to floating-point tolerance).
    fn is_in_range(&self, x: Real) -> bool;

    /// Evaluates the interpolated value at `x` without checking range bounds.
    fn value(&self, x: Real) -> Result<Real>;

    /// Evaluates the primitive $\int_{x_{\min}}^x f(t)\,dt$ without checking range bounds.
    fn primitive(&self, x: Real) -> Result<Real>;

    /// Evaluates the first derivative $f'(x)$ without checking range bounds.
    fn derivative(&self, x: Real) -> Result<Real>;

    /// Evaluates the second derivative $f''(x)$ without checking range bounds.
    fn second_derivative(&self, x: Real) -> Result<Real>;

    /// Replaces the `y` values stored in this interpolation (used by updatable curves).
    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()>;

    /// Clones this implementation into a boxed trait object.
    fn clone_box(&self) -> Box<dyn InterpolationImpl>;
}

/// Polymorphic 1-D interpolation trait implemented by [`Interpolation`] and all concrete
/// 1-D interpolation types.
pub trait Interpolation1D: Extrapolator + Send + Sync {
    /// Minimum `x` coordinate in the grid.
    fn x_min(&self) -> Real;

    /// Maximum `x` coordinate in the grid.
    fn x_max(&self) -> Real;

    /// Returns a slice of the `x` coordinates.
    fn x_values(&self) -> &[Real];

    /// Returns a slice of the `y` coordinates.
    fn y_values(&self) -> &[Real];

    /// Returns `true` if `x` lies within `[x_min, x_max]` (up to floating-point tolerance).
    fn is_in_range(&self, x: Real) -> bool;

    /// Evaluates the interpolated value at `x`, respecting `allows_extrapolation()`.
    fn value(&self, x: Real) -> Result<Real> {
        self.value_with_extrapolation(x, false)
    }

    /// Evaluates the interpolated value at `x`, optionally allowing extrapolation.
    fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real>;

    /// Evaluates the primitive at `x`, respecting `allows_extrapolation()`.
    fn primitive(&self, x: Real) -> Result<Real> {
        self.primitive_with_extrapolation(x, false)
    }

    /// Evaluates the primitive at `x`, optionally allowing extrapolation.
    fn primitive_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real>;

    /// Evaluates the first derivative at `x`, respecting `allows_extrapolation()`.
    fn derivative(&self, x: Real) -> Result<Real> {
        self.derivative_with_extrapolation(x, false)
    }

    /// Evaluates the first derivative at `x`, optionally allowing extrapolation.
    fn derivative_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real>;

    /// Evaluates the second derivative at `x`, respecting `allows_extrapolation()`.
    fn second_derivative(&self, x: Real) -> Result<Real> {
        self.second_derivative_with_extrapolation(x, false)
    }

    /// Evaluates the second derivative at `x`, optionally allowing extrapolation.
    fn second_derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real>;

    /// Recomputes internal interpolation state.
    fn update(&mut self) -> Result<()>;
}

/// Checks that `x` is in range or extrapolation is allowed, matching `Interpolation::checkRange`.
#[inline]
pub(crate) fn check_range_1d(
    x: Real,
    allow_extrapolation: bool,
    instance_extrapolates: bool,
    x_min: Real,
    x_max: Real,
    in_range: bool,
) -> Result<()> {
    ql_require!(
        allow_extrapolation || instance_extrapolates || in_range,
        "interpolation range is [{x_min}, {x_max}]: extrapolation at {x} not allowed"
    );
    Ok(())
}

/// Polymorphic 1-D interpolation handle (`QuantLib::Interpolation`).
///
/// Wraps any [`InterpolationImpl`] together with its extrapolation flag.
pub struct Interpolation {
    impl_: Box<dyn InterpolationImpl>,
    extrapolate: bool,
}

impl Clone for Interpolation {
    fn clone(&self) -> Self {
        Self {
            impl_: self.impl_.clone_box(),
            extrapolate: self.extrapolate,
        }
    }
}

impl fmt::Debug for Interpolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interpolation")
            .field("x_min", &self.impl_.x_min())
            .field("x_max", &self.impl_.x_max())
            .field("extrapolate", &self.extrapolate)
            .finish()
    }
}

impl Interpolation {
    /// Creates an [`Interpolation`] from a boxed [`InterpolationImpl`].
    pub fn from_impl(impl_: Box<dyn InterpolationImpl>) -> Self {
        Self {
            impl_,
            extrapolate: false,
        }
    }

    /// Replaces the `y` values in the underlying implementation (without calling `update`).
    pub fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.impl_.set_y_values(y)
    }

    /// Evaluates the interpolated value at `x` (respecting `allows_extrapolation()`).
    pub fn value(&self, x: Real) -> Result<Real> {
        Interpolation1D::value(self, x)
    }

    /// Evaluates the interpolated value at `x`, optionally allowing extrapolation.
    pub fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        Interpolation1D::value_with_extrapolation(self, x, allow_extrapolation)
    }

    /// Evaluates the primitive at `x` (respecting `allows_extrapolation()`).
    pub fn primitive(&self, x: Real) -> Result<Real> {
        Interpolation1D::primitive(self, x)
    }

    /// Evaluates the primitive at `x`, optionally allowing extrapolation.
    pub fn primitive_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        Interpolation1D::primitive_with_extrapolation(self, x, allow_extrapolation)
    }

    /// Evaluates the first derivative at `x` (respecting `allows_extrapolation()`).
    pub fn derivative(&self, x: Real) -> Result<Real> {
        Interpolation1D::derivative(self, x)
    }

    /// Evaluates the first derivative at `x`, optionally allowing extrapolation.
    pub fn derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        Interpolation1D::derivative_with_extrapolation(self, x, allow_extrapolation)
    }

    /// Evaluates the second derivative at `x` (respecting `allows_extrapolation()`).
    pub fn second_derivative(&self, x: Real) -> Result<Real> {
        Interpolation1D::second_derivative(self, x)
    }

    /// Evaluates the second derivative at `x`, optionally allowing extrapolation.
    pub fn second_derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        Interpolation1D::second_derivative_with_extrapolation(self, x, allow_extrapolation)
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

    /// Returns `true` if `x` lies within `[x_min, x_max]` (up to floating-point tolerance).
    pub fn is_in_range(&self, x: Real) -> bool {
        self.impl_.is_in_range(x)
    }

    /// Recomputes internal interpolation state.
    pub fn update(&mut self) -> Result<()> {
        self.impl_.update()
    }

    fn check_range(&self, x: Real, allow_extrapolation: bool) -> Result<()> {
        check_range_1d(
            x,
            allow_extrapolation,
            self.extrapolate,
            self.impl_.x_min(),
            self.impl_.x_max(),
            self.impl_.is_in_range(x),
        )
    }
}

impl Extrapolator for Interpolation {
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

impl Interpolation1D for Interpolation {
    fn x_min(&self) -> Real {
        self.impl_.x_min()
    }

    fn x_max(&self) -> Real {
        self.impl_.x_max()
    }

    fn x_values(&self) -> &[Real] {
        self.impl_.x_values()
    }

    fn y_values(&self) -> &[Real] {
        self.impl_.y_values()
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.impl_.is_in_range(x)
    }

    fn value_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        self.check_range(x, allow_extrapolation)?;
        self.impl_.value(x)
    }

    fn primitive_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        self.check_range(x, allow_extrapolation)?;
        self.impl_.primitive(x)
    }

    fn derivative_with_extrapolation(&self, x: Real, allow_extrapolation: bool) -> Result<Real> {
        self.check_range(x, allow_extrapolation)?;
        self.impl_.derivative(x)
    }

    fn second_derivative_with_extrapolation(
        &self,
        x: Real,
        allow_extrapolation: bool,
    ) -> Result<Real> {
        self.check_range(x, allow_extrapolation)?;
        self.impl_.second_derivative(x)
    }

    fn update(&mut self) -> Result<()> {
        self.impl_.update()
    }
}

/// Factory and traits interface for 1-D interpolation schemes (e.g., [`Linear`](super::Linear),
/// [`Cubic`](super::Cubic)).
pub trait Interpolator: Send + Sync {
    /// Creates and initializes an [`Interpolation`] from `(x, y)` data.
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation>;

    /// Creates an [`Interpolation`] without calling `update()` if the scheme supports deferred
    /// initialization; otherwise falls back to [`interpolate`](Self::interpolate).
    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        self.interpolate(x, y)
    }

    /// Whether this interpolation scheme is global (depends on all points).
    fn is_global(&self) -> bool;

    /// Minimum number of points required by this scheme.
    fn required_points(&self) -> Size;
}

/// Calls `interpolator.interpolate_without_update(x, y)` (matching `QuantLib::detail::interpolateWithoutUpdate`).
pub fn interpolate_without_update<I: Interpolator>(
    interpolator: &I,
    x: Vec<Real>,
    y: Vec<Real>,
) -> Result<Interpolation> {
    interpolator.interpolate_without_update(x, y)
}

/// Macro implementing [`Extrapolator`], [`Interpolation1D`], `From<T> for Interpolation`, and
/// inherent forwarding methods for any concrete wrapper struct storing `impl_: ImplType` and
/// `extrapolate: bool`.
macro_rules! impl_interpolation1d_boilerplate {
    ($name:ident, $impl_type:ty) => {
        impl $name {
            /// Converts this interpolation into a polymorphic
            /// [`Interpolation`](crate::interpolations::Interpolation) handle.
            pub fn into_interpolation(self) -> $crate::interpolations::interpolation::Interpolation {
                let mut interp =
                    $crate::interpolations::interpolation::Interpolation::from_impl(Box::new(self.impl_));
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

            /// Minimum `x` coordinate in the grid.
            pub fn x_min(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::x_min(
                    &self.impl_,
                )
            }

            /// Maximum `x` coordinate in the grid.
            pub fn x_max(&self) -> rustingale_core::Real {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::x_max(
                    &self.impl_,
                )
            }

            /// Returns a slice of the `x` coordinates.
            pub fn x_values(&self) -> &[rustingale_core::Real] {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::x_values(
                    &self.impl_,
                )
            }

            /// Returns a slice of the `y` coordinates.
            pub fn y_values(&self) -> &[rustingale_core::Real] {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::y_values(
                    &self.impl_,
                )
            }

            /// Returns `true` if `x` lies within `[x_min, x_max]`.
            pub fn is_in_range(&self, x: rustingale_core::Real) -> bool {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::is_in_range(
                    &self.impl_,
                    x,
                )
            }

            /// Evaluates the interpolated value at `x` (respecting `allows_extrapolation()`).
            pub fn value(&self, x: rustingale_core::Real) -> rustingale_core::Result<rustingale_core::Real> {
                self.value_with_extrapolation(x, false)
            }

            /// Evaluates the interpolated value at `x`, optionally allowing extrapolation.
            pub fn value_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                $crate::interpolations::interpolation::check_range_1d(
                    x,
                    allow_extrapolation,
                    self.extrapolate,
                    self.x_min(),
                    self.x_max(),
                    self.is_in_range(x),
                )?;
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::value(
                    &self.impl_,
                    x,
                )
            }

            /// Evaluates the primitive at `x` (respecting `allows_extrapolation()`).
            pub fn primitive(&self, x: rustingale_core::Real) -> rustingale_core::Result<rustingale_core::Real> {
                self.primitive_with_extrapolation(x, false)
            }

            /// Evaluates the primitive at `x`, optionally allowing extrapolation.
            pub fn primitive_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                $crate::interpolations::interpolation::check_range_1d(
                    x,
                    allow_extrapolation,
                    self.extrapolate,
                    self.x_min(),
                    self.x_max(),
                    self.is_in_range(x),
                )?;
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::primitive(
                    &self.impl_,
                    x,
                )
            }

            /// Evaluates the first derivative at `x` (respecting `allows_extrapolation()`).
            pub fn derivative(&self, x: rustingale_core::Real) -> rustingale_core::Result<rustingale_core::Real> {
                self.derivative_with_extrapolation(x, false)
            }

            /// Evaluates the first derivative at `x`, optionally allowing extrapolation.
            pub fn derivative_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                $crate::interpolations::interpolation::check_range_1d(
                    x,
                    allow_extrapolation,
                    self.extrapolate,
                    self.x_min(),
                    self.x_max(),
                    self.is_in_range(x),
                )?;
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::derivative(
                    &self.impl_,
                    x,
                )
            }

            /// Evaluates the second derivative at `x` (respecting `allows_extrapolation()`).
            pub fn second_derivative(&self, x: rustingale_core::Real) -> rustingale_core::Result<rustingale_core::Real> {
                self.second_derivative_with_extrapolation(x, false)
            }

            /// Evaluates the second derivative at `x`, optionally allowing extrapolation.
            pub fn second_derivative_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                $crate::interpolations::interpolation::check_range_1d(
                    x,
                    allow_extrapolation,
                    self.extrapolate,
                    self.x_min(),
                    self.x_max(),
                    self.is_in_range(x),
                )?;
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::second_derivative(
                    &self.impl_,
                    x,
                )
            }

            /// Recomputes internal interpolation coefficients.
            pub fn update(&mut self) -> rustingale_core::Result<()> {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::update(
                    &mut self.impl_,
                )
            }

            /// Replaces the `y` values in the grid (without automatically calling `update`).
            pub fn set_y_values(&mut self, y: Vec<rustingale_core::Real>) -> rustingale_core::Result<()> {
                <$impl_type as $crate::interpolations::interpolation::InterpolationImpl>::set_y_values(
                    &mut self.impl_,
                    y,
                )
            }
        }

        impl From<$name> for $crate::interpolations::interpolation::Interpolation {
            fn from(value: $name) -> Self {
                value.into_interpolation()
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

        impl $crate::interpolations::interpolation::Interpolation1D for $name {
            fn x_min(&self) -> rustingale_core::Real {
                Self::x_min(self)
            }

            fn x_max(&self) -> rustingale_core::Real {
                Self::x_max(self)
            }

            fn x_values(&self) -> &[rustingale_core::Real] {
                Self::x_values(self)
            }

            fn y_values(&self) -> &[rustingale_core::Real] {
                Self::y_values(self)
            }

            fn is_in_range(&self, x: rustingale_core::Real) -> bool {
                Self::is_in_range(self, x)
            }

            fn value_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                Self::value_with_extrapolation(self, x, allow_extrapolation)
            }

            fn primitive_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                Self::primitive_with_extrapolation(self, x, allow_extrapolation)
            }

            fn derivative_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                Self::derivative_with_extrapolation(self, x, allow_extrapolation)
            }

            fn second_derivative_with_extrapolation(
                &self,
                x: rustingale_core::Real,
                allow_extrapolation: bool,
            ) -> rustingale_core::Result<rustingale_core::Real> {
                Self::second_derivative_with_extrapolation(self, x, allow_extrapolation)
            }

            fn update(&mut self) -> rustingale_core::Result<()> {
                Self::update(self)
            }
        }
    };
}

pub(crate) use impl_interpolation1d_boilerplate;
