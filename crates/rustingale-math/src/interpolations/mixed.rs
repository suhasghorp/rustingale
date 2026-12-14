//! Mixed linear/cubic 1-D interpolation matching `ql/math/interpolations/mixedinterpolation.hpp`.

use crate::interpolations::cubic::{BoundaryCondition, CubicInterpolation, DerivativeApprox};
use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::interpolations::linear::Linear;
use rustingale_core::{Real, Result, Size, ql_require};

/// Range splitting behavior for mixed interpolations (`QuantLib::MixedInterpolation::Behavior`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MixedBehavior {
    /// Define both interpolations over the whole range (`ShareRanges`).
    ShareRanges,
    /// Define the first interpolation over `[0..=n]` and the second over `[n..]` (`SplitRanges`).
    SplitRanges,
}

/// Namespace alias matching C++ `MixedInterpolation::Behavior`.
pub type MixedInterpolationBehavior = MixedBehavior;

/// Mixed linear/cubic interpolation implementation.
#[derive(Debug, Clone)]
pub(crate) struct MixedLinearCubicImpl {
    grid: GridData,
    switch_x: Real,
    switch_index: Size,
    behavior: MixedBehavior,
    match_derivatives: bool,
    interpolation1: Interpolation,
    interpolation2: CubicInterpolation,
}

impl MixedLinearCubicImpl {
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
        da: DerivativeApprox,
        monotonic: bool,
        left_c: BoundaryCondition,
        left_condition_value: Option<Real>,
        right_c: BoundaryCondition,
        right_condition_value: Option<Real>,
    ) -> Result<Self> {
        let grid = GridData::new(x, y, 1)?;
        let match_derivatives =
            left_c == BoundaryCondition::FirstDerivative && left_condition_value.is_none();
        ql_require!(
            !match_derivatives || behavior == MixedBehavior::SplitRanges,
            "matching derivatives is only supported with SplitRanges"
        );

        let max_n = grid.len() - 1;
        ql_require!(n <= max_n, "n is too large ({n} > {max_n})");

        let switch_x = grid.x[n];
        let left_val = left_condition_value.unwrap_or(0.0);
        let right_val = right_condition_value.unwrap_or(0.0);

        let (interpolation1, interpolation2) = match behavior {
            MixedBehavior::ShareRanges => {
                let i1 = Linear.interpolate_without_update(grid.x.clone(), grid.y.clone())?;
                let i2 = CubicInterpolation::with_update(
                    grid.x.clone(),
                    grid.y.clone(),
                    da,
                    monotonic,
                    left_c,
                    left_val,
                    right_c,
                    right_val,
                    false,
                )?;
                (i1, i2)
            }
            MixedBehavior::SplitRanges => {
                let i1 = Linear
                    .interpolate_without_update(grid.x[..=n].to_vec(), grid.y[..=n].to_vec())?;
                let i2 = CubicInterpolation::with_update(
                    grid.x[n..].to_vec(),
                    grid.y[n..].to_vec(),
                    da,
                    monotonic,
                    left_c,
                    left_val,
                    right_c,
                    right_val,
                    false,
                )?;
                (i1, i2)
            }
        };

        Ok(Self {
            grid,
            switch_x,
            switch_index: n,
            behavior,
            match_derivatives,
            interpolation1,
            interpolation2,
        })
    }
}

impl InterpolationImpl for MixedLinearCubicImpl {
    fn update(&mut self) -> Result<()> {
        self.interpolation1.update()?;
        if self.match_derivatives {
            let slope = self
                .interpolation1
                .derivative_with_extrapolation(self.switch_x, true)?;
            self.interpolation2.update_left_condition_value(slope);
        }
        self.interpolation2.update()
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
        if x < self.switch_x {
            self.interpolation1.value_with_extrapolation(x, true)
        } else {
            self.interpolation2.value_with_extrapolation(x, true)
        }
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        if x < self.switch_x {
            return self.interpolation1.primitive_with_extrapolation(x, true);
        }
        Ok(self.interpolation2.primitive_with_extrapolation(x, true)?
            - self
                .interpolation2
                .primitive_with_extrapolation(self.switch_x, true)?
            + self
                .interpolation1
                .primitive_with_extrapolation(self.switch_x, true)?)
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        if x < self.switch_x {
            self.interpolation1.derivative_with_extrapolation(x, true)
        } else {
            self.interpolation2.derivative_with_extrapolation(x, true)
        }
    }

    fn second_derivative(&self, x: Real) -> Result<Real> {
        if x < self.switch_x {
            self.interpolation1
                .second_derivative_with_extrapolation(x, true)
        } else {
            self.interpolation2
                .second_derivative_with_extrapolation(x, true)
        }
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)?;
        match self.behavior {
            MixedBehavior::ShareRanges => {
                self.interpolation1.set_y_values(self.grid.y.clone())?;
                self.interpolation2.set_y_values(self.grid.y.clone())?;
            }
            MixedBehavior::SplitRanges => {
                self.interpolation1
                    .set_y_values(self.grid.y[..=self.switch_index].to_vec())?;
                self.interpolation2
                    .set_y_values(self.grid.y[self.switch_index..].to_vec())?;
            }
        }
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Mixed linear/cubic interpolation between discrete points
/// (`QuantLib::MixedLinearCubicInterpolation`).
///
/// When using [`MixedBehavior::SplitRanges`], setting `left_c` to
/// [`BoundaryCondition::FirstDerivative`] and `left_condition_value` to `None`
/// matches the cubic's left derivative to the linear segment's derivative at the switch point.
#[derive(Debug, Clone)]
pub struct MixedLinearCubicInterpolation {
    impl_: MixedLinearCubicImpl,
    extrapolate: bool,
}

impl MixedLinearCubicInterpolation {
    /// Creates and initializes a `MixedLinearCubicInterpolation`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
        da: DerivativeApprox,
        monotonic: bool,
        left_c: BoundaryCondition,
        left_condition_value: Option<Real>,
        right_c: BoundaryCondition,
        right_condition_value: Option<Real>,
    ) -> Result<Self> {
        Self::with_update(
            x,
            y,
            n,
            behavior,
            da,
            monotonic,
            left_c,
            left_condition_value,
            right_c,
            right_condition_value,
            true,
        )
    }

    /// Creates a `MixedLinearCubicInterpolation`, optionally deferring `update()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_update(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
        da: DerivativeApprox,
        monotonic: bool,
        left_c: BoundaryCondition,
        left_condition_value: Option<Real>,
        right_c: BoundaryCondition,
        right_condition_value: Option<Real>,
        update: bool,
    ) -> Result<Self> {
        let mut impl_ = MixedLinearCubicImpl::new(
            x,
            y,
            n,
            behavior,
            da,
            monotonic,
            left_c,
            left_condition_value,
            right_c,
            right_condition_value,
        )?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(MixedLinearCubicInterpolation, MixedLinearCubicImpl);

/// Mixed linear/cubic natural spline (`QuantLib::MixedLinearCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearCubicNaturalSpline;

impl MixedLinearCubicNaturalSpline {
    /// Creates a `MixedLinearCubicNaturalSpline` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/monotonic cubic natural spline (`QuantLib::MixedLinearMonotonicCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearMonotonicCubicNaturalSpline;

impl MixedLinearMonotonicCubicNaturalSpline {
    /// Creates a `MixedLinearMonotonicCubicNaturalSpline` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/Kruger cubic (`QuantLib::MixedLinearKrugerCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearKrugerCubic;

impl MixedLinearKrugerCubic {
    /// Creates a `MixedLinearKrugerCubic` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::Kruger,
            false,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/Fritsch-Butland cubic (`QuantLib::MixedLinearFritschButlandCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearFritschButlandCubic;

impl MixedLinearFritschButlandCubic {
    /// Creates a `MixedLinearFritschButlandCubic` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::FritschButland,
            false,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/parabolic cubic (`QuantLib::MixedLinearParabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearParabolic;

impl MixedLinearParabolic {
    /// Creates a `MixedLinearParabolic` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::Parabolic,
            false,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/monotonic parabolic cubic (`QuantLib::MixedLinearMonotonicParabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLinearMonotonicParabolic;

impl MixedLinearMonotonicParabolic {
    /// Creates a `MixedLinearMonotonicParabolic` with switch index `n`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<MixedLinearCubicInterpolation> {
        MixedLinearCubicInterpolation::new(
            x,
            y,
            n,
            behavior,
            DerivativeApprox::Parabolic,
            true,
            BoundaryCondition::SecondDerivative,
            Some(0.0),
            BoundaryCondition::SecondDerivative,
            Some(0.0),
        )
    }
}

/// Mixed linear/cubic interpolation factory and traits (`QuantLib::MixedLinearCubic`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedLinearCubic {
    n: Size,
    behavior: MixedBehavior,
    da: DerivativeApprox,
    monotonic: bool,
    left_type: BoundaryCondition,
    right_type: BoundaryCondition,
    left_value: Option<Real>,
    right_value: Option<Real>,
}

impl MixedLinearCubic {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`3`).
    pub const REQUIRED_POINTS: Size = 3;

    /// Creates a `MixedLinearCubic` factory.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub const fn new(
        n: Size,
        behavior: MixedBehavior,
        da: DerivativeApprox,
        monotonic: bool,
        left_condition: BoundaryCondition,
        left_condition_value: Option<Real>,
        right_condition: BoundaryCondition,
        right_condition_value: Option<Real>,
    ) -> Self {
        Self {
            n,
            behavior,
            da,
            monotonic,
            left_type: left_condition,
            right_type: right_condition,
            left_value: left_condition_value,
            right_value: right_condition_value,
        }
    }
}

impl Interpolator for MixedLinearCubic {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(MixedLinearCubicInterpolation::new(
            x,
            y,
            self.n,
            self.behavior,
            self.da,
            self.monotonic,
            self.left_type,
            self.left_value,
            self.right_type,
            self.right_value,
        )?
        .into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(MixedLinearCubicInterpolation::with_update(
            x,
            y,
            self.n,
            self.behavior,
            self.da,
            self.monotonic,
            self.left_type,
            self.left_value,
            self.right_type,
            self.right_value,
            false,
        )?
        .into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
