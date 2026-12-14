//! Optimization stopping criteria matching `ql/math/optimization/endcriteria.{hpp,cpp}`.

use rustingale_core::{QlError, Real, Result, Size, ql_require};
use std::fmt;

/// Termination reason returned by an [`OptimizationMethod`](super::OptimizationMethod)
/// (`QuantLib::EndCriteria::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EndCriteriaType {
    /// No stopping criterion was triggered (or terminated by schedule/temperature).
    None,
    /// Maximum number of iterations reached.
    MaxIterations,
    /// Step variation in `x` fell below `root_epsilon` for `max_stationary_state_iterations`.
    StationaryPoint,
    /// Variation in `f(x)` fell below `function_epsilon` for `max_stationary_state_iterations`.
    StationaryFunctionValue,
    /// Function value fell below `function_epsilon` under positive optimization.
    StationaryFunctionAccuracy,
    /// Gradient norm fell below `gradient_norm_epsilon`.
    ZeroGradientNorm,
    /// Function epsilon is too small for further reduction (MINPACK `info = 6`).
    FunctionEpsilonTooSmall,
    /// Unknown termination reason.
    Unknown,
}

impl fmt::Display for EndCriteriaType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "None"),
            Self::MaxIterations => write!(f, "MaxIterations"),
            Self::StationaryPoint => write!(f, "StationaryPoint"),
            Self::StationaryFunctionValue => write!(f, "StationaryFunctionValue"),
            Self::StationaryFunctionAccuracy => write!(f, "StationaryFunctionAccuracy"),
            Self::ZeroGradientNorm => write!(f, "ZeroGradientNorm"),
            Self::FunctionEpsilonTooSmall => write!(f, "FunctionEpsilonTooSmall"),
            Self::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Criteria to terminate an iterative optimization process (`QuantLib::EndCriteria`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EndCriteria {
    max_iterations: Size,
    max_stationary_state_iterations: Size,
    root_epsilon: Real,
    function_epsilon: Real,
    gradient_norm_epsilon: Real,
}

impl EndCriteria {
    /// Creates a new `EndCriteria`.
    ///
    /// - If `max_stationary_state_iterations` is `None`, defaults to
    ///   `min(max_iterations / 2, 100)`.
    /// - If `gradient_norm_epsilon` is `None`, defaults to `function_epsilon`.
    pub fn new(
        max_iterations: Size,
        max_stationary_state_iterations: Option<Size>,
        root_epsilon: Real,
        function_epsilon: Real,
        gradient_norm_epsilon: Option<Real>,
    ) -> Result<Self> {
        let max_stat =
            max_stationary_state_iterations.unwrap_or_else(|| (max_iterations / 2).min(100));
        ql_require!(
            max_stat > 1,
            "max_stationary_state_iterations ({max_stat}) must be greater than one"
        );
        ql_require!(
            max_stat < max_iterations,
            "max_stationary_state_iterations ({max_stat}) must be less than max_iterations ({max_iterations})"
        );
        let grad_eps = gradient_norm_epsilon.unwrap_or(function_epsilon);
        Ok(Self {
            max_iterations,
            max_stationary_state_iterations: max_stat,
            root_epsilon,
            function_epsilon,
            gradient_norm_epsilon: grad_eps,
        })
    }

    /// Creates a new `EndCriteria` with explicit scalar values for all parameters.
    ///
    /// Matches C++ `EndCriteria(maxIterations, maxStationaryStateIterations, rootEpsilon, functionEpsilon, gradientNormEpsilon)`.
    pub fn with_all(
        max_iterations: Size,
        max_stationary_state_iterations: Size,
        root_epsilon: Real,
        function_epsilon: Real,
        gradient_norm_epsilon: Real,
    ) -> Result<Self> {
        Self::new(
            max_iterations,
            Some(max_stationary_state_iterations),
            root_epsilon,
            function_epsilon,
            Some(gradient_norm_epsilon),
        )
    }

    /// Maximum number of iterations.
    #[inline]
    pub const fn max_iterations(&self) -> Size {
        self.max_iterations
    }

    /// Maximum number of consecutive stationary iterations.
    #[inline]
    pub const fn max_stationary_state_iterations(&self) -> Size {
        self.max_stationary_state_iterations
    }

    /// Tolerance on parameter variation `|x_new - x_old|`.
    #[inline]
    pub const fn root_epsilon(&self) -> Real {
        self.root_epsilon
    }

    /// Tolerance on function value or variation `|f_new - f_old|`.
    #[inline]
    pub const fn function_epsilon(&self) -> Real {
        self.function_epsilon
    }

    /// Tolerance on gradient norm.
    #[inline]
    pub const fn gradient_norm_epsilon(&self) -> Real {
        self.gradient_norm_epsilon
    }

    /// Combined stopping check matching `EndCriteria::operator()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn check(
        &self,
        iteration: Size,
        stat_state_iterations: &mut Size,
        positive_optimization: bool,
        fold: Real,
        _norm_gold: Real,
        fnew: Real,
        norm_gnew: Real,
        ec_type: &mut EndCriteriaType,
    ) -> bool {
        self.check_max_iterations(iteration, ec_type)
            || self.check_stationary_function_value(fold, fnew, stat_state_iterations, ec_type)
            || self.check_stationary_function_accuracy(fnew, positive_optimization, ec_type)
            || self.check_zero_gradient_norm(norm_gnew, ec_type)
    }

    /// Tests if `iteration >= max_iterations`.
    pub fn check_max_iterations(&self, iteration: Size, ec_type: &mut EndCriteriaType) -> bool {
        if iteration < self.max_iterations {
            return false;
        }
        *ec_type = EndCriteriaType::MaxIterations;
        true
    }

    /// Tests if `|x_new - x_old| < root_epsilon` for more than `max_stationary_state_iterations`.
    pub fn check_stationary_point(
        &self,
        x_old: Real,
        x_new: Real,
        stat_state_iterations: &mut Size,
        ec_type: &mut EndCriteriaType,
    ) -> bool {
        if (x_new - x_old).abs() >= self.root_epsilon {
            *stat_state_iterations = 0;
            return false;
        }
        *stat_state_iterations += 1;
        if *stat_state_iterations <= self.max_stationary_state_iterations {
            return false;
        }
        *ec_type = EndCriteriaType::StationaryPoint;
        true
    }

    /// Tests if `|fx_new - fx_old| < function_epsilon` for more than `max_stationary_state_iterations`.
    pub fn check_stationary_function_value(
        &self,
        fx_old: Real,
        fx_new: Real,
        stat_state_iterations: &mut Size,
        ec_type: &mut EndCriteriaType,
    ) -> bool {
        if (fx_new - fx_old).abs() >= self.function_epsilon {
            *stat_state_iterations = 0;
            return false;
        }
        *stat_state_iterations += 1;
        if *stat_state_iterations <= self.max_stationary_state_iterations {
            return false;
        }
        *ec_type = EndCriteriaType::StationaryFunctionValue;
        true
    }

    /// Tests if `positive_optimization && f < function_epsilon`.
    pub fn check_stationary_function_accuracy(
        &self,
        f: Real,
        positive_optimization: bool,
        ec_type: &mut EndCriteriaType,
    ) -> bool {
        if !positive_optimization || f >= self.function_epsilon {
            return false;
        }
        *ec_type = EndCriteriaType::StationaryFunctionAccuracy;
        true
    }

    /// Tests if `gradient_norm < gradient_norm_epsilon`.
    pub fn check_zero_gradient_norm(
        &self,
        gradient_norm: Real,
        ec_type: &mut EndCriteriaType,
    ) -> bool {
        if gradient_norm >= self.gradient_norm_epsilon {
            return false;
        }
        *ec_type = EndCriteriaType::ZeroGradientNorm;
        true
    }

    /// Returns `true` if `ec_type` indicates stationary convergence
    /// (`StationaryPoint`, `StationaryFunctionValue`, or `StationaryFunctionAccuracy`).
    pub const fn succeeded(ec_type: EndCriteriaType) -> bool {
        matches!(
            ec_type,
            EndCriteriaType::StationaryPoint
                | EndCriteriaType::StationaryFunctionValue
                | EndCriteriaType::StationaryFunctionAccuracy
        )
    }

    /// Validates that `ec_type` is not an error state (helper for callers).
    pub fn check_valid(ec_type: EndCriteriaType) -> Result<()> {
        if matches!(ec_type, EndCriteriaType::Unknown) {
            return Err(QlError::NotConverged(
                "unknown EndCriteria::Type".to_string(),
            ));
        }
        Ok(())
    }
}
