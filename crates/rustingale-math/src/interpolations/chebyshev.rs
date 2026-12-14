//! Chebyshev interpolation on Chebyshev nodes matching
//! `ql/math/interpolations/chebyshevinterpolation.{hpp,cpp}`.

use crate::array::Array;
use crate::interpolations::interpolation::{InterpolationImpl, impl_interpolation1d_boilerplate};
use crate::interpolations::lagrange::LagrangeInterpolationImpl;
use rustingale_core::constants::M_PI;
use rustingale_core::{Real, Result, Size, ql_require};

/// Chebyshev node type (`QuantLib::ChebyshevInterpolation::PointsType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PointsType {
    /// Chebyshev nodes of the first kind: $-\cos\bigl((i + \tfrac{1}{2})\pi / n\bigr)$.
    FirstKind,
    /// Chebyshev nodes of the second kind (Chebyshev-Lobatto): $-\cos\bigl(i \pi / (n - 1)\bigr)$.
    #[default]
    SecondKind,
}

/// Chebyshev interpolation between discrete Chebyshev nodes (`QuantLib::ChebyshevInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChebyshevInterpolation {
    x: Array,
    impl_: LagrangeInterpolationImpl,
    extrapolate: bool,
}

impl ChebyshevInterpolation {
    /// Creates a `ChebyshevInterpolation` from function values `y` at Chebyshev nodes of
    /// `points_type`.
    pub fn from_values(y: &Array, points_type: PointsType) -> Result<Self> {
        let x = Self::compute_nodes(y.len(), points_type)?;
        let mut impl_ =
            LagrangeInterpolationImpl::new(x.as_slice().to_vec(), y.as_slice().to_vec())?;
        impl_.update()?;
        Ok(Self {
            x,
            impl_,
            extrapolate: false,
        })
    }

    /// Creates a `ChebyshevInterpolation` by sampling `f` at `n` Chebyshev nodes of `points_type`.
    pub fn from_fn<F: Fn(Real) -> Real>(n: Size, f: F, points_type: PointsType) -> Result<Self> {
        let x = Self::compute_nodes(n, points_type)?;
        let y = Array::from_fn(n, |i| f(x[i]));
        Self::from_values(&y, points_type)
    }

    /// Updates the nodal `y` values in place without recomputing barycentric weights.
    pub fn update_y(&mut self, y: &Array) -> Result<()> {
        ql_require!(
            y.len() == self.x.len(),
            "interpolation override has the wrong length"
        );
        self.impl_.set_y_values(y.as_slice().to_vec())
    }

    /// Returns the Chebyshev nodes used by this interpolation.
    pub fn nodes(&self) -> &Array {
        &self.x
    }

    /// Computes `n` Chebyshev nodes on `[-1, 1]` for the given `points_type`.
    pub fn compute_nodes(n: Size, points_type: PointsType) -> Result<Array> {
        ql_require!(n >= 2, "ChebyshevInterpolation requires at least 2 nodes");
        let mut t = Array::new(n);
        match points_type {
            PointsType::FirstKind => {
                for i in 0..n {
                    t[i] = -(((i as Real) + 0.5) * M_PI / (n as Real)).cos();
                }
            }
            PointsType::SecondKind => {
                for i in 0..n {
                    t[i] = -((i as Real) * M_PI / ((n - 1) as Real)).cos();
                }
            }
        }
        Ok(t)
    }
}

impl_interpolation1d_boilerplate!(ChebyshevInterpolation, LagrangeInterpolationImpl);
