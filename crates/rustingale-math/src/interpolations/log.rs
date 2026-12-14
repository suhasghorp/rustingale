//! Log-linear, log-cubic, and log-mixed-linear-cubic 1-D interpolations matching
//! `ql/math/interpolations/loginterpolation.hpp`.

use crate::interpolations::cubic::{BoundaryCondition, Cubic, DerivativeApprox};
use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::interpolations::linear::Linear;
use crate::interpolations::mixed::{MixedBehavior, MixedLinearCubic};
use rustingale_core::{QlError, Real, Result, Size, ql_require};

/// Shared log-space interpolation wrapper (`QuantLib::detail::LogInterpolationImpl`).
#[derive(Debug, Clone)]
pub(crate) struct LogInterpolationImpl {
    grid: GridData,
    interpolation: Interpolation,
}

impl LogInterpolationImpl {
    fn new<F: Interpolator>(x: Vec<Real>, y: Vec<Real>, factory: &F) -> Result<Self> {
        let grid = GridData::new(x, y, factory.required_points())?;
        let log_y = vec![0.0; grid.len()];
        let interpolation = factory.interpolate_without_update(grid.x.clone(), log_y)?;
        Ok(Self {
            grid,
            interpolation,
        })
    }
}

impl InterpolationImpl for LogInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        let mut log_y = Vec::with_capacity(self.grid.len());
        for (i, &yi) in self.grid.y.iter().enumerate() {
            ql_require!(yi > 0.0, "invalid value ({yi}) at index {i}");
            log_y.push(yi.ln());
        }
        self.interpolation.set_y_values(log_y)?;
        self.interpolation.update()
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
        Ok(self.interpolation.value_with_extrapolation(x, true)?.exp())
    }

    fn primitive(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "LogInterpolation primitive not implemented".to_string(),
        ))
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        Ok(self.value(x)? * self.interpolation.derivative_with_extrapolation(x, true)?)
    }

    fn second_derivative(&self, x: Real) -> Result<Real> {
        let d = self.interpolation.derivative_with_extrapolation(x, true)?;
        let d2 = self
            .interpolation
            .second_derivative_with_extrapolation(x, true)?;
        Ok(self.derivative(x)? * d + self.value(x)? * d2)
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Log-linear interpolation between discrete points (`QuantLib::LogLinearInterpolation`).
#[derive(Debug, Clone)]
pub struct LogLinearInterpolation {
    impl_: LogInterpolationImpl,
    extrapolate: bool,
}

impl LogLinearInterpolation {
    /// Creates and initializes a `LogLinearInterpolation`.
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<Self> {
        Self::with_update(x, y, true)
    }

    /// Creates a `LogLinearInterpolation`, optionally deferring `update()`.
    pub fn with_update(x: Vec<Real>, y: Vec<Real>, update: bool) -> Result<Self> {
        let mut impl_ = LogInterpolationImpl::new(x, y, &Linear)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(LogLinearInterpolation, LogInterpolationImpl);

/// Log-linear interpolation factory and traits (`QuantLib::LogLinear`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogLinear;

impl LogLinear {
    /// Whether this scheme is global (`false`).
    pub const GLOBAL: bool = false;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;
}

impl Interpolator for LogLinear {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LogLinearInterpolation::new(x, y)?.into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LogLinearInterpolation::with_update(x, y, false)?.into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}

/// Log-cubic interpolation between discrete points (`QuantLib::LogCubicInterpolation`).
#[derive(Debug, Clone)]
pub struct LogCubicInterpolation {
    impl_: LogInterpolationImpl,
    extrapolate: bool,
}

impl LogCubicInterpolation {
    /// Creates and initializes a `LogCubicInterpolation`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        da: DerivativeApprox,
        monotonic: bool,
        left_c: BoundaryCondition,
        left_condition_value: Real,
        right_c: BoundaryCondition,
        right_condition_value: Real,
    ) -> Result<Self> {
        Self::with_update(
            x,
            y,
            da,
            monotonic,
            left_c,
            left_condition_value,
            right_c,
            right_condition_value,
            true,
        )
    }

    /// Creates a `LogCubicInterpolation`, optionally deferring `update()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_update(
        x: Vec<Real>,
        y: Vec<Real>,
        da: DerivativeApprox,
        monotonic: bool,
        left_c: BoundaryCondition,
        left_condition_value: Real,
        right_c: BoundaryCondition,
        right_condition_value: Real,
        update: bool,
    ) -> Result<Self> {
        let factory = Cubic::new(
            da,
            monotonic,
            left_c,
            left_condition_value,
            right_c,
            right_condition_value,
        );
        let mut impl_ = LogInterpolationImpl::new(x, y, &factory)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(LogCubicInterpolation, LogInterpolationImpl);

/// Log-cubic interpolation factory and traits (`QuantLib::LogCubic`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogCubic {
    da: DerivativeApprox,
    monotonic: bool,
    left_type: BoundaryCondition,
    right_type: BoundaryCondition,
    left_value: Real,
    right_value: Real,
}

impl LogCubic {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;

    /// Creates a `LogCubic` interpolation factory.
    pub const fn new(
        da: DerivativeApprox,
        monotonic: bool,
        left_condition: BoundaryCondition,
        left_condition_value: Real,
        right_condition: BoundaryCondition,
        right_condition_value: Real,
    ) -> Self {
        Self {
            da,
            monotonic,
            left_type: left_condition,
            right_type: right_condition,
            left_value: left_condition_value,
            right_value: right_condition_value,
        }
    }

    /// Monotonic log-cubic spline factory (`QuantLib::MonotonicLogCubic`).
    pub const fn monotonic() -> Self {
        Self::new(
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }

    /// Kruger log-cubic factory (`QuantLib::KrugerLog`).
    pub const fn kruger() -> Self {
        Self::new(
            DerivativeApprox::Kruger,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

impl Interpolator for LogCubic {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LogCubicInterpolation::new(
            x,
            y,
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
        Ok(LogCubicInterpolation::with_update(
            x,
            y,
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

/// Convenience alias for `MonotonicLogCubic` factory.
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicLogCubic;

impl MonotonicLogCubic {
    /// Creates a `MonotonicLogCubic` factory.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub const fn new() -> LogCubic {
        LogCubic::monotonic()
    }
}

/// Convenience alias for `KrugerLog` factory.
#[derive(Debug, Clone, Copy, Default)]
pub struct KrugerLog;

impl KrugerLog {
    /// Creates a `KrugerLog` factory.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub const fn new() -> LogCubic {
        LogCubic::kruger()
    }
}

/// Natural log-cubic spline (`QuantLib::LogCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LogCubicNaturalSpline;

impl LogCubicNaturalSpline {
    /// Creates a `LogCubicNaturalSpline`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Monotonic natural log-cubic spline (`QuantLib::MonotonicLogCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicLogCubicNaturalSpline;

impl MonotonicLogCubicNaturalSpline {
    /// Creates a `MonotonicLogCubicNaturalSpline`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Kruger log-cubic interpolation (`QuantLib::KrugerLogCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct KrugerLogCubic;

impl KrugerLogCubic {
    /// Creates a `KrugerLogCubic`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Kruger,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Harmonic log-cubic interpolation (`QuantLib::HarmonicLogCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HarmonicLogCubic;

impl HarmonicLogCubic {
    /// Creates a `HarmonicLogCubic`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Harmonic,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Fritsch-Butland log-cubic interpolation (`QuantLib::FritschButlandLogCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FritschButlandLogCubic;

impl FritschButlandLogCubic {
    /// Creates a `FritschButlandLogCubic`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::FritschButland,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Log-parabolic interpolation (`QuantLib::LogParabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LogParabolic;

impl LogParabolic {
    /// Creates a `LogParabolic`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Parabolic,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Monotonic log-parabolic interpolation (`QuantLib::MonotonicLogParabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicLogParabolic;

impl MonotonicLogParabolic {
    /// Creates a `MonotonicLogParabolic`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<LogCubicInterpolation> {
        LogCubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Parabolic,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Log-mixed linear/cubic interpolation between discrete points
/// (`QuantLib::LogMixedLinearCubicInterpolation`).
#[derive(Debug, Clone)]
pub struct LogMixedLinearCubicInterpolation {
    impl_: LogInterpolationImpl,
    extrapolate: bool,
}

impl LogMixedLinearCubicInterpolation {
    /// Creates and initializes a `LogMixedLinearCubicInterpolation`.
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

    /// Creates a `LogMixedLinearCubicInterpolation`, optionally deferring `update()`.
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
        let factory = MixedLinearCubic::new(
            n,
            behavior,
            da,
            monotonic,
            left_c,
            left_condition_value,
            right_c,
            right_condition_value,
        );
        let mut impl_ = LogInterpolationImpl::new(x, y, &factory)?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }
}

impl_interpolation1d_boilerplate!(LogMixedLinearCubicInterpolation, LogInterpolationImpl);

/// Log-mixed linear/cubic factory and traits (`QuantLib::LogMixedLinearCubic`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogMixedLinearCubic {
    n: Size,
    behavior: MixedBehavior,
    da: DerivativeApprox,
    monotonic: bool,
    left_type: BoundaryCondition,
    right_type: BoundaryCondition,
    left_value: Option<Real>,
    right_value: Option<Real>,
}

impl LogMixedLinearCubic {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`3`).
    pub const REQUIRED_POINTS: Size = 3;

    /// Creates a `LogMixedLinearCubic` factory.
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

impl Interpolator for LogMixedLinearCubic {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(LogMixedLinearCubicInterpolation::new(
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
        Ok(LogMixedLinearCubicInterpolation::with_update(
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

/// Natural log-mixed linear/cubic spline (`QuantLib::LogMixedLinearCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LogMixedLinearCubicNaturalSpline;

impl LogMixedLinearCubicNaturalSpline {
    /// Creates a `LogMixedLinearCubicNaturalSpline`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        n: Size,
        behavior: MixedBehavior,
    ) -> Result<LogMixedLinearCubicInterpolation> {
        LogMixedLinearCubicInterpolation::new(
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

/// Monotonic log-mixed linear/cubic factory (`QuantLib::MonotonicLogMixedLinearCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicLogMixedLinearCubic;

impl MonotonicLogMixedLinearCubic {
    /// Creates a `MonotonicLogMixedLinearCubic` factory.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub const fn new(n: Size, behavior: MixedBehavior) -> LogMixedLinearCubic {
        LogMixedLinearCubic::new(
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

/// Kruger log-mixed linear/cubic factory (`QuantLib::KrugerLogMixedLinearCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct KrugerLogMixedLinearCubic;

impl KrugerLogMixedLinearCubic {
    /// Creates a `KrugerLogMixedLinearCubic` factory.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub const fn new(n: Size, behavior: MixedBehavior) -> LogMixedLinearCubic {
        LogMixedLinearCubic::new(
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
