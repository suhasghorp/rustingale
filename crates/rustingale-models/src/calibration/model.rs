//! Abstract model calibration interfaces, calibration helpers, and model base types
//! matching `ql/models/model.{hpp,cpp}` and `ql/models/calibrationhelper.{hpp,cpp}`.

use crate::calibration::parameter::Parameter;
use rustingale_core::{
    DiscountFactor, OptionType, QL_MAX_REAL, QL_MIN_REAL, QlError, Quote, Real, Result, Size, Time,
    Volatility, ql_require,
};
use rustingale_math::Array;
use rustingale_math::optimization::{
    CompositeConstraint, Constraint, CostFunction, EndCriteria, EndCriteriaType,
    OptimizationMethod, Problem, ProjectedConstraint, Projection,
};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::Lattice;
use rustingale_termstructures::{
    VolatilityType, YieldTermStructure, bachelier_black_formula, black_formula,
};
use rustingale_time::TimeGrid;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// Error measure used when calibrating a model to market instruments
/// (`QuantLib::BlackCalibrationHelper::CalibrationErrorType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CalibrationErrorType {
    /// Relative price error: `|market_value - model_value| / market_value`.
    #[default]
    RelativePriceError,
    /// Absolute price error: `market_value - model_value`.
    PriceError,
    /// Implied volatility error: `model_implied_vol - market_vol`.
    ImpliedVolError,
}

impl fmt::Display for CalibrationErrorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RelativePriceError => f.write_str("RelativePriceError"),
            Self::PriceError => f.write_str("PriceError"),
            Self::ImpliedVolError => f.write_str("ImpliedVolError"),
        }
    }
}

/// Abstract market instrument helper used during model calibration
/// (`QuantLib::CalibrationHelper` / `QuantLib::BlackCalibrationHelper`).
pub trait CalibrationHelper: Send + Sync {
    /// Returns the calibration error resulting from comparing the model value against the market.
    fn calibration_error(&mut self) -> Result<Real>;

    /// Returns the price of the instrument according to the model.
    fn model_value(&self) -> Result<Real>;

    /// Returns the market price of the instrument implied by the market volatility quote.
    fn market_value(&self) -> Real;

    /// Returns the Black or Bachelier volatility implied by `target_value`.
    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility>;

    /// Returns the Black or Bachelier option price for a given `volatility`.
    fn black_price(&self, volatility: Volatility) -> Result<Real>;

    /// Appends calibration-relevant maturity/exercise times to `times` (for tree grids).
    fn add_times_to(&self, _times: &mut Vec<Time>) {}
}

impl<T: CalibrationHelper + ?Sized> CalibrationHelper for Box<T> {
    fn calibration_error(&mut self) -> Result<Real> {
        (**self).calibration_error()
    }

    fn model_value(&self) -> Result<Real> {
        (**self).model_value()
    }

    fn market_value(&self) -> Real {
        (**self).market_value()
    }

    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        (**self).implied_volatility(target_value, accuracy, max_evaluations, min_vol, max_vol)
    }

    fn black_price(&self, volatility: Volatility) -> Result<Real> {
        (**self).black_price(volatility)
    }

    fn add_times_to(&self, times: &mut Vec<Time>) {
        (**self).add_times_to(times);
    }
}

impl<T: CalibrationHelper + ?Sized> CalibrationHelper for Arc<Mutex<T>> {
    fn calibration_error(&mut self) -> Result<Real> {
        let mut guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.calibration_error()
    }

    fn model_value(&self) -> Result<Real> {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.model_value()
    }

    fn market_value(&self) -> Real {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.market_value()
    }

    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.implied_volatility(target_value, accuracy, max_evaluations, min_vol, max_vol)
    }

    fn black_price(&self, volatility: Volatility) -> Result<Real> {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.black_price(volatility)
    }

    fn add_times_to(&self, times: &mut Vec<Time>) {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.add_times_to(times);
    }
}

/// Shared state and pricing/inversion helpers for Black-76 and Bachelier calibration instruments
/// (`QuantLib::BlackCalibrationHelper`).
pub struct BlackCalibrationHelper {
    market_value: RwLock<Option<Real>>,
    volatility: Arc<dyn Quote>,
    volatility_type: VolatilityType,
    shift: Real,
    calibration_error_type: CalibrationErrorType,
}

impl fmt::Debug for BlackCalibrationHelper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached = *self
            .market_value
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("BlackCalibrationHelper")
            .field("market_value", &cached)
            .field("volatility_type", &self.volatility_type)
            .field("shift", &self.shift)
            .field("calibration_error_type", &self.calibration_error_type)
            .finish_non_exhaustive()
    }
}

impl Clone for BlackCalibrationHelper {
    fn clone(&self) -> Self {
        let cached = *self
            .market_value
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        Self {
            market_value: RwLock::new(cached),
            volatility: self.volatility.clone(),
            volatility_type: self.volatility_type,
            shift: self.shift,
            calibration_error_type: self.calibration_error_type,
        }
    }
}

impl BlackCalibrationHelper {
    /// Creates a `BlackCalibrationHelper` state with explicit volatility quote, error type,
    /// volatility convention, and shift.
    pub fn new(
        volatility: Arc<dyn Quote>,
        calibration_error_type: CalibrationErrorType,
        volatility_type: VolatilityType,
        shift: Real,
    ) -> Self {
        Self {
            market_value: RwLock::new(None),
            volatility,
            volatility_type,
            shift,
            calibration_error_type,
        }
    }

    /// Creates a `BlackCalibrationHelper` with default settings (`RelativePriceError`,
    /// `ShiftedLognormal`, `shift = 0.0`).
    pub fn from_volatility(volatility: Arc<dyn Quote>) -> Self {
        Self::new(
            volatility,
            CalibrationErrorType::RelativePriceError,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
    }

    /// Sets the [`CalibrationErrorType`] on this helper.
    #[must_use]
    pub const fn with_calibration_error_type(
        mut self,
        calibration_error_type: CalibrationErrorType,
    ) -> Self {
        self.calibration_error_type = calibration_error_type;
        self
    }

    /// Sets the [`VolatilityType`] on this helper.
    #[must_use]
    pub const fn with_volatility_type(mut self, volatility_type: VolatilityType) -> Self {
        self.volatility_type = volatility_type;
        self
    }

    /// Sets the lognormal displacement `shift` on this helper.
    #[must_use]
    pub const fn with_shift(mut self, shift: Real) -> Self {
        self.shift = shift;
        self
    }

    /// Returns the market volatility quote.
    #[inline]
    pub fn volatility(&self) -> &Arc<dyn Quote> {
        &self.volatility
    }

    /// Evaluates the current market volatility quote value.
    #[inline]
    pub fn volatility_value(&self) -> Result<Volatility> {
        self.volatility.value()
    }

    /// Returns the volatility quoting convention.
    #[inline]
    pub const fn volatility_type(&self) -> VolatilityType {
        self.volatility_type
    }

    /// Returns the displacement shift used for shifted lognormal quotes.
    #[inline]
    pub const fn shift(&self) -> Real {
        self.shift
    }

    /// Returns the calibration error metric.
    #[inline]
    pub const fn calibration_error_type(&self) -> CalibrationErrorType {
        self.calibration_error_type
    }

    /// Returns the cached market value if already computed.
    pub fn cached_market_value(&self) -> Option<Real> {
        *self
            .market_value
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Clears the cached market value so it will be recomputed on the next evaluation.
    pub fn invalidate_cache(&self) {
        let mut guard = self
            .market_value
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = None;
    }

    /// Returns the cached market value, or computes and caches it via `black_price_fn`.
    pub fn ensure_market_value<F>(&self, black_price_fn: F) -> Result<Real>
    where
        F: FnOnce(Volatility) -> Result<Real>,
    {
        if let Some(cached) = self.cached_market_value() {
            return Ok(cached);
        }
        let vol = self.volatility.value()?;
        let val = black_price_fn(vol)?;
        let mut guard = self
            .market_value
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = Some(val);
        Ok(val)
    }

    /// Computes a Black-76 or Bachelier option price according to `volatility_type`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Black/Bachelier formula parameter set"
    )]
    pub fn black_formula_price(
        volatility_type: VolatilityType,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        volatility: Volatility,
        maturity: Time,
        discount: Real,
        shift: Real,
    ) -> Result<Real> {
        ql_require!(
            maturity >= 0.0,
            "maturity ({maturity}) must be non-negative"
        );
        let std_dev = volatility * maturity.sqrt();
        match volatility_type {
            VolatilityType::ShiftedLognormal => {
                black_formula(option_type, strike, forward, std_dev, discount, shift)
            }
            VolatilityType::Normal => {
                bachelier_black_formula(option_type, strike, forward, std_dev, discount)
            }
            _ => Err(QlError::InvalidArgument(format!(
                "unsupported volatility type: {volatility_type}"
            ))),
        }
    }

    /// Computes a Black-76 or Bachelier option price using this helper's `volatility_type` and `shift`.
    pub fn option_price(
        &self,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        volatility: Volatility,
        maturity: Time,
        discount: Real,
    ) -> Result<Real> {
        Self::black_formula_price(
            self.volatility_type,
            option_type,
            strike,
            forward,
            volatility,
            maturity,
            discount,
            self.shift,
        )
    }

    /// Solves for the Black or Bachelier volatility implied by `target_value` using [`Brent`].
    pub fn implied_volatility<F>(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
        mut black_price_fn: F,
    ) -> Result<Volatility>
    where
        F: FnMut(Volatility) -> Result<Real>,
    {
        let raw_guess = self.volatility.value()?;
        let guess = if raw_guess > min_vol && raw_guess < max_vol {
            raw_guess
        } else {
            f64::midpoint(min_vol, max_vol)
        };
        let mut solver = Brent::new();
        solver.set_max_evaluations(max_evaluations);
        let mut inner_err: Option<QlError> = None;
        let result = solver.solve_with_bracket(
            |vol| match black_price_fn(vol) {
                Ok(price) => target_value - price,
                Err(err) => {
                    if inner_err.is_none() {
                        inner_err = Some(err);
                    }
                    Real::NAN
                }
            },
            accuracy,
            guess,
            min_vol,
            max_vol,
        );
        if let Some(err) = inner_err {
            return Err(err);
        }
        result
    }

    /// Computes the calibration error using `model_value_fn` and `black_price_fn`, matching
    /// `QuantLib::BlackCalibrationHelper::calibrationError()`.
    pub fn calibration_error<M, B>(&self, model_value_fn: M, mut black_price_fn: B) -> Result<Real>
    where
        M: FnOnce() -> Result<Real>,
        B: FnMut(Volatility) -> Result<Real>,
    {
        match self.calibration_error_type {
            CalibrationErrorType::RelativePriceError => {
                let mkt = self.ensure_market_value(&mut black_price_fn)?;
                ql_require!(
                    mkt != 0.0,
                    "zero market value in RelativePriceError calibration"
                );
                let mdl = model_value_fn()?;
                Ok((mkt - mdl).abs() / mkt)
            }
            CalibrationErrorType::PriceError => {
                let mkt = self.ensure_market_value(&mut black_price_fn)?;
                let mdl = model_value_fn()?;
                Ok(mkt - mdl)
            }
            CalibrationErrorType::ImpliedVolError => {
                let (min_vol, max_vol) = match self.volatility_type {
                    VolatilityType::ShiftedLognormal => (0.0010, 10.0),
                    VolatilityType::Normal => (0.00005, 0.50),
                    _ => {
                        return Err(QlError::InvalidArgument(format!(
                            "unsupported volatility type: {}",
                            self.volatility_type
                        )));
                    }
                };
                let lower_price = black_price_fn(min_vol)?;
                let upper_price = black_price_fn(max_vol)?;
                let model_price = model_value_fn()?;

                let implied = if model_price <= lower_price {
                    min_vol
                } else if model_price >= upper_price {
                    max_vol
                } else {
                    self.implied_volatility(
                        model_price,
                        1e-12,
                        5000,
                        min_vol,
                        max_vol,
                        black_price_fn,
                    )?
                };
                Ok(implied - self.volatility.value()?)
            }
        }
    }
}

/// Abstract base interface for analytically tractable affine short-rate models
/// (`QuantLib::AffineModel`).
pub trait AffineModel: Send + Sync {
    /// Returns the implied discount factor at time `t`.
    fn discount(&self, t: Time) -> Result<DiscountFactor>;

    /// Returns the zero-coupon bond price at time `now` maturing at `maturity` given state `factors`.
    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real>;

    /// Returns the price of an option on a zero-coupon bond.
    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_maturity: Time,
    ) -> Result<Real>;

    /// Returns the price of a forward-starting option on a zero-coupon bond.
    fn discount_bond_option_with_start(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        _bond_start: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        self.discount_bond_option(option_type, strike, maturity, bond_maturity)
    }
}

/// Interface for models consistent with an exogenous yield term structure
/// (`QuantLib::TermStructureConsistentModel`).
pub trait TermStructureConsistentModel: Send + Sync {
    /// Returns the underlying yield term structure.
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure>;
}

/// Composite parameter constraint aggregating each [`Parameter`]'s constraint
/// (`QuantLib::CalibratedModel::PrivateConstraint`).
#[derive(Clone)]
pub struct PrivateConstraint {
    segments: Vec<(Size, Arc<dyn Constraint>)>,
    total_size: Size,
}

impl fmt::Debug for PrivateConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrivateConstraint")
            .field("segments", &self.segments.len())
            .field("total_size", &self.total_size)
            .finish()
    }
}

impl PrivateConstraint {
    /// Creates a `PrivateConstraint` from a slice of model [`Parameter`]s.
    pub fn from_arguments(arguments: &[Parameter]) -> Self {
        let segments: Vec<(Size, Arc<dyn Constraint>)> = arguments
            .iter()
            .map(|arg| (arg.size(), arg.constraint().clone()))
            .collect();
        let total_size = segments.iter().map(|(s, _)| *s).sum();
        Self {
            segments,
            total_size,
        }
    }
}

impl Constraint for PrivateConstraint {
    fn test(&self, params: &Array) -> bool {
        if params.len() != self.total_size {
            return false;
        }
        let slice = params.as_slice();
        let mut offset = 0;
        for (size, constraint) in &self.segments {
            let sub = Array::from_slice(&slice[offset..offset + size]);
            if !constraint.test(&sub) {
                return false;
            }
            offset += size;
        }
        true
    }

    fn upper_bound(&self, params: &Array) -> Array {
        if params.len() != self.total_size {
            return Array::from_elem(params.len(), QL_MAX_REAL);
        }
        let slice = params.as_slice();
        let mut result = Array::new(self.total_size);
        let mut offset = 0;
        for (size, constraint) in &self.segments {
            let sub = Array::from_slice(&slice[offset..offset + size]);
            let ub = constraint.upper_bound(&sub);
            for (j, &val) in ub.as_slice().iter().enumerate() {
                if let Some(slot) = result.as_mut_slice().get_mut(offset + j) {
                    *slot = val;
                }
            }
            offset += size;
        }
        result
    }

    fn lower_bound(&self, params: &Array) -> Array {
        if params.len() != self.total_size {
            return Array::from_elem(params.len(), QL_MIN_REAL);
        }
        let slice = params.as_slice();
        let mut result = Array::new(self.total_size);
        let mut offset = 0;
        for (size, constraint) in &self.segments {
            let sub = Array::from_slice(&slice[offset..offset + size]);
            let lb = constraint.lower_bound(&sub);
            for (j, &val) in lb.as_slice().iter().enumerate() {
                if let Some(slot) = result.as_mut_slice().get_mut(offset + j) {
                    *slot = val;
                }
            }
            offset += size;
        }
        result
    }
}

/// Diagnostics and calibrated parameters returned by [`calibrate_model`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CalibrationResult {
    /// Termination reason reported by the optimizer.
    pub end_criteria: EndCriteriaType,
    /// Final weighted residual vector at the calibrated parameters.
    pub problem_values: Array,
    /// Number of cost-function evaluations performed.
    pub function_evaluations: Size,
    /// Full calibrated parameter vector.
    pub params: Array,
}

/// Abstract interface for models whose parameters can be calibrated to market instruments
/// (`QuantLib::CalibratedModel`).
pub trait CalibratedModel: Send + Sync {
    /// Returns the concatenated vector of all model parameters.
    fn params(&self) -> Array;

    /// Sets the model parameters from `params` and calls [`Self::generate_arguments`].
    fn set_params(&mut self, params: &Array) -> Result<()>;

    /// Returns `true` if `params` satisfies the model's parameter constraints.
    fn constraint_test(&self, params: &Array) -> bool;

    /// Returns the model's parameter constraint object.
    fn constraint(&self) -> Arc<dyn Constraint>;

    /// Recomputes derived model arguments after parameter changes.
    fn generate_arguments(&mut self) -> Result<()> {
        Ok(())
    }

    /// Optional hook to record calibration diagnostics on the model after [`calibrate_model`].
    fn record_calibration_result(&mut self, _result: &CalibrationResult) {}
}

impl<M: CalibratedModel + ?Sized> CalibratedModel for Box<M> {
    fn params(&self) -> Array {
        (**self).params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        (**self).set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        (**self).constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        (**self).constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        (**self).generate_arguments()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        (**self).record_calibration_result(result);
    }
}

impl<M: CalibratedModel + ?Sized> CalibratedModel for Arc<RwLock<M>> {
    fn params(&self) -> Array {
        let guard = self.read().unwrap_or_else(PoisonError::into_inner);
        guard.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        let mut guard = self.write().unwrap_or_else(PoisonError::into_inner);
        guard.set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        let guard = self.read().unwrap_or_else(PoisonError::into_inner);
        guard.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        let guard = self.read().unwrap_or_else(PoisonError::into_inner);
        guard.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let mut guard = self.write().unwrap_or_else(PoisonError::into_inner);
        guard.generate_arguments()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        let mut guard = self.write().unwrap_or_else(PoisonError::into_inner);
        guard.record_calibration_result(result);
    }
}

impl<M: CalibratedModel + ?Sized> CalibratedModel for Arc<Mutex<M>> {
    fn params(&self) -> Array {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        let mut guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let mut guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.generate_arguments()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        let mut guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.record_calibration_result(result);
    }
}

/// Reusable state container for [`CalibratedModel`] implementations
/// (`QuantLib::CalibratedModel` data members).
#[derive(Debug, Clone)]
pub struct CalibratedModelBase {
    arguments: Vec<Parameter>,
    short_rate_end_criteria: EndCriteriaType,
    problem_values: Array,
    function_evaluations: Size,
}

impl CalibratedModelBase {
    /// Creates a `CalibratedModelBase` with `n_arguments` default-initialized parameters.
    pub fn new(n_arguments: Size) -> Self {
        Self {
            arguments: vec![Parameter::default(); n_arguments],
            short_rate_end_criteria: EndCriteriaType::None,
            problem_values: Array::default(),
            function_evaluations: 0,
        }
    }

    /// Creates a `CalibratedModelBase` from an explicit vector of [`Parameter`]s.
    pub fn from_arguments(arguments: Vec<Parameter>) -> Self {
        Self {
            arguments,
            short_rate_end_criteria: EndCriteriaType::None,
            problem_values: Array::default(),
            function_evaluations: 0,
        }
    }

    /// Returns a slice of the model's [`Parameter`] arguments.
    #[inline]
    pub fn arguments(&self) -> &[Parameter] {
        &self.arguments
    }

    /// Returns a mutable slice of the model's [`Parameter`] arguments.
    #[inline]
    pub fn arguments_mut(&mut self) -> &mut [Parameter] {
        &mut self.arguments
    }

    /// Replaces the argument at `index` with `parameter`.
    pub fn set_argument(&mut self, index: Size, parameter: Parameter) -> Result<()> {
        let len = self.arguments.len();
        let slot = self.arguments.get_mut(index).ok_or_else(|| {
            QlError::OutOfRange(format!("argument index {index} out of bounds ({len})"))
        })?;
        *slot = parameter;
        Ok(())
    }

    /// Returns the concatenated vector of all parameter values across `arguments`.
    pub fn params(&self) -> Array {
        let total: Size = self.arguments.iter().map(Parameter::size).sum();
        let mut params = Array::new(total);
        let mut k = 0;
        for arg in &self.arguments {
            for &val in arg.params().as_slice() {
                if let Some(slot) = params.as_mut_slice().get_mut(k) {
                    *slot = val;
                }
                k += 1;
            }
        }
        params
    }

    /// Copies `params` into `arguments`, verifying the vector length matches exactly.
    pub fn set_params_only(&mut self, params: &Array) -> Result<()> {
        let slice = params.as_slice();
        let mut k = 0;
        for arg in &mut self.arguments {
            for j in 0..arg.size() {
                let val = slice
                    .get(k)
                    .copied()
                    .ok_or_else(|| QlError::InvalidArgument("parameter array too small".into()))?;
                arg.set_param(j, val)?;
                k += 1;
            }
        }
        ql_require!(k == slice.len(), "parameter array too big!");
        Ok(())
    }

    /// Builds the composite [`PrivateConstraint`] for the current `arguments`.
    pub fn private_constraint(&self) -> PrivateConstraint {
        PrivateConstraint::from_arguments(&self.arguments)
    }

    /// Builds an `Arc<dyn Constraint>` wrapping [`Self::private_constraint`].
    pub fn constraint(&self) -> Arc<dyn Constraint> {
        Arc::new(self.private_constraint())
    }

    /// Tests whether `params` satisfies all argument constraints.
    pub fn constraint_test(&self, params: &Array) -> bool {
        self.private_constraint().test(params)
    }

    /// Returns the [`EndCriteriaType`] from the most recent calibration.
    #[inline]
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.short_rate_end_criteria
    }

    /// Returns the residual vector from the most recent calibration.
    #[inline]
    pub fn problem_values(&self) -> &Array {
        &self.problem_values
    }

    /// Returns the cost-function evaluation count from the most recent calibration.
    #[inline]
    pub const fn function_evaluations(&self) -> Size {
        self.function_evaluations
    }

    /// Records a [`CalibrationResult`] onto this base container.
    pub fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.short_rate_end_criteria = result.end_criteria;
        self.problem_values = result.problem_values.clone();
        self.function_evaluations = result.function_evaluations;
    }
}

struct CalibrationFunction<'a, M: ?Sized, H> {
    model: Mutex<&'a mut M>,
    instruments: Mutex<&'a mut [H]>,
    weights: Vec<Real>,
    projection: Projection,
}

impl<M, H> CostFunction for CalibrationFunction<'_, M, H>
where
    M: CalibratedModel + ?Sized,
    H: CalibrationHelper,
{
    fn value(&self, params: &Array) -> Result<Real> {
        let full = self.projection.include(params)?;
        {
            let mut model_guard = self.model.lock().unwrap_or_else(PoisonError::into_inner);
            model_guard.set_params(&full)?;
        }
        let mut inst_guard = self
            .instruments
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut sum_sq = 0.0;
        for (inst, &w) in inst_guard.iter_mut().zip(self.weights.iter()) {
            let diff = inst.calibration_error()?;
            sum_sq += diff * diff * w;
        }
        Ok(sum_sq.sqrt())
    }

    fn values(&self, params: &Array) -> Result<Array> {
        let full = self.projection.include(params)?;
        {
            let mut model_guard = self.model.lock().unwrap_or_else(PoisonError::into_inner);
            model_guard.set_params(&full)?;
        }
        let mut inst_guard = self
            .instruments
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut values = Array::new(inst_guard.len());
        for (i, (inst, &w)) in inst_guard.iter_mut().zip(self.weights.iter()).enumerate() {
            values[i] = inst.calibration_error()? * w.sqrt();
        }
        Ok(values)
    }

    fn finite_difference_epsilon(&self) -> Real {
        1e-6
    }
}

/// Calibrates `model` against `instruments` using `method` and `end_criteria`, matching
/// `QuantLib::CalibratedModel::calibrate`.
///
/// - Pass `additional_constraint = None` if no extra constraint beyond `model.constraint()` is
///   needed.
/// - Pass `weights = &[]` for uniform weights (`1.0` per instrument).
/// - Pass `fix_parameters = &[]` to optimize all model parameters, or a boolean mask matching
///   `model.params().len()` where `true` fixes the corresponding parameter at its initial value.
pub fn calibrate_model<M, H>(
    model: &mut M,
    instruments: &mut [H],
    method: &mut dyn OptimizationMethod,
    end_criteria: &EndCriteria,
    additional_constraint: Option<Arc<dyn Constraint>>,
    weights: &[Real],
    fix_parameters: &[bool],
) -> Result<CalibrationResult>
where
    M: CalibratedModel + ?Sized,
    H: CalibrationHelper,
{
    ql_require!(!instruments.is_empty(), "no instruments provided");
    ql_require!(
        weights.is_empty() || weights.len() == instruments.len(),
        "mismatch between number of instruments ({}) and weights ({})",
        instruments.len(),
        weights.len()
    );

    let w = if weights.is_empty() {
        vec![1.0; instruments.len()]
    } else {
        ql_require!(
            weights.iter().all(|&wi| wi >= 0.0),
            "calibration weights must be non-negative"
        );
        weights.to_vec()
    };

    let prms = model.params();
    ql_require!(
        fix_parameters.is_empty() || fix_parameters.len() == prms.len(),
        "mismatch between number of parameters ({}) and fixed-parameter specs ({})",
        prms.len(),
        fix_parameters.len()
    );

    let model_constraint = model.constraint();
    let combined_constraint: Arc<dyn Constraint> = match additional_constraint {
        Some(extra) => Arc::new(CompositeConstraint::from_arcs(model_constraint, extra)),
        None => model_constraint,
    };

    let proj = Projection::new(&prms, fix_parameters.to_vec())?;

    let cal_result = {
        let f = CalibrationFunction {
            model: Mutex::new(model),
            instruments: Mutex::new(instruments),
            weights: w,
            projection: proj.clone(),
        };
        let pc = ProjectedConstraint::with_projection(combined_constraint, proj.clone());
        let initial = proj.project(&prms)?;
        let mut prob = Problem::new(&f, &pc, initial);
        let end_criteria_type = method.minimize(&mut prob, end_criteria)?;
        let result = prob.current_value().clone();
        let final_params = proj.include(&result)?;
        let problem_values = prob.values(&result)?;
        let function_evaluations = prob.function_evaluation();
        CalibrationResult {
            end_criteria: end_criteria_type,
            problem_values,
            function_evaluations,
            params: final_params,
        }
    };

    model.set_params(&cal_result.params)?;
    model.record_calibration_result(&cal_result);
    Ok(cal_result)
}

/// Evaluates the calibration objective $\sqrt{\sum_i \mathrm{calibrationError}_i^2}$ at `params`
/// without running optimization, matching `QuantLib::CalibratedModel::value`.
pub fn evaluate_calibration_value<M, H>(
    model: &mut M,
    params: &Array,
    instruments: &mut [H],
) -> Result<Real>
where
    M: CalibratedModel + ?Sized,
    H: CalibrationHelper,
{
    let w = vec![1.0; instruments.len()];
    let proj = Projection::new(params, Vec::new())?;
    let f = CalibrationFunction {
        model: Mutex::new(model),
        instruments: Mutex::new(instruments),
        weights: w,
        projection: proj,
    };
    f.value(params)
}

/// Abstract short-rate model capable of building a discrete lattice tree
/// (`QuantLib::ShortRateModel`).
pub trait ShortRateModel: CalibratedModel {
    /// Constructs a lattice tree representation of the short-rate process on `grid`.
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>>;
}

impl<M: ShortRateModel + ?Sized> ShortRateModel for Box<M> {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        (**self).tree(grid)
    }
}

impl<M: ShortRateModel + ?Sized> ShortRateModel for Arc<RwLock<M>> {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let guard = self.read().unwrap_or_else(PoisonError::into_inner);
        guard.tree(grid)
    }
}

impl<M: ShortRateModel + ?Sized> ShortRateModel for Arc<Mutex<M>> {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        guard.tree(grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::parameter::ConstantParameter;
    use rustingale_core::SimpleQuote;
    use rustingale_math::optimization::{
        BoundaryConstraint, LevenbergMarquardt, PositiveConstraint,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn model_types_are_send_sync() {
        assert_send_sync::<CalibrationErrorType>();
        assert_send_sync::<BlackCalibrationHelper>();
        assert_send_sync::<PrivateConstraint>();
        assert_send_sync::<CalibrationResult>();
        assert_send_sync::<CalibratedModelBase>();
        assert_send_sync::<Box<dyn CalibrationHelper>>();
        assert_send_sync::<Box<dyn CalibratedModel>>();
        assert_send_sync::<Box<dyn ShortRateModel>>();
        assert_send_sync::<Box<dyn AffineModel>>();
        assert_send_sync::<Box<dyn TermStructureConsistentModel>>();
    }

    #[test]
    fn black_calibration_helper_implied_vol_and_errors() -> Result<()> {
        let target_vol = 0.22;
        let quote = Arc::new(SimpleQuote::new(target_vol));
        let helper = BlackCalibrationHelper::new(
            quote,
            CalibrationErrorType::ImpliedVolError,
            VolatilityType::ShiftedLognormal,
            0.0,
        );
        let forward = 0.03;
        let strike = 0.035;
        let maturity = 2.0;
        let discount = 0.94;

        let black_fn = |vol: Volatility| {
            helper.option_price(OptionType::Call, strike, forward, vol, maturity, discount)
        };
        let market = helper.ensure_market_value(black_fn)?;
        let expected_market = black_formula(
            OptionType::Call,
            strike,
            forward,
            target_vol * maturity.sqrt(),
            discount,
            0.0,
        )?;
        assert!((market - expected_market).abs() < 1e-14);

        let model_vol = 0.25;
        let model_price = black_fn(model_vol)?;
        let err = helper.calibration_error(|| Ok(model_price), black_fn)?;
        assert!((err - (model_vol - target_vol)).abs() < 1e-10);

        // Normal (Bachelier) volatility test
        let norm_vol = 0.0085;
        let norm_helper = BlackCalibrationHelper::new(
            Arc::new(SimpleQuote::new(norm_vol)),
            CalibrationErrorType::ImpliedVolError,
            VolatilityType::Normal,
            0.0,
        );
        let norm_black_fn = |vol: Volatility| {
            norm_helper.option_price(OptionType::Put, strike, forward, vol, maturity, discount)
        };
        let norm_model_vol = 0.011;
        let norm_model_price = norm_black_fn(norm_model_vol)?;
        let norm_err = norm_helper.calibration_error(|| Ok(norm_model_price), norm_black_fn)?;
        assert!((norm_err - (norm_model_vol - norm_vol)).abs() < 1e-10);

        // Also test RelativePriceError and PriceError on BlackCalibrationHelper
        let rel_helper =
            BlackCalibrationHelper::from_volatility(Arc::new(SimpleQuote::new(target_vol)));
        let rel_err = rel_helper.calibration_error(|| Ok(model_price), black_fn)?;
        let expected_rel = (market - model_price).abs() / market;
        assert!((rel_err - expected_rel).abs() < 1e-14);

        let price_helper =
            BlackCalibrationHelper::from_volatility(Arc::new(SimpleQuote::new(target_vol)))
                .with_calibration_error_type(CalibrationErrorType::PriceError);
        let price_err = price_helper.calibration_error(|| Ok(model_price), black_fn)?;
        assert!((price_err - (market - model_price)).abs() < 1e-14);

        Ok(())
    }

    #[derive(Clone)]
    struct SharedToyModel {
        base: CalibratedModelBase,
    }

    impl SharedToyModel {
        fn new(a: Real, b: Real) -> Result<Self> {
            let mut base = CalibratedModelBase::new(2);
            base.set_argument(
                0,
                ConstantParameter::with_value(a, Arc::new(PositiveConstraint))?.into_parameter(),
            )?;
            base.set_argument(
                1,
                ConstantParameter::with_value(b, Arc::new(BoundaryConstraint::new(-5.0, 5.0)))?
                    .into_parameter(),
            )?;
            Ok(Self { base })
        }

        fn a(&self) -> Real {
            self.base.arguments()[0].value(0.0)
        }

        fn b(&self) -> Real {
            self.base.arguments()[1].value(0.0)
        }
    }

    impl CalibratedModel for SharedToyModel {
        fn params(&self) -> Array {
            self.base.params()
        }

        fn set_params(&mut self, params: &Array) -> Result<()> {
            self.base.set_params_only(params)?;
            self.generate_arguments()
        }

        fn constraint_test(&self, params: &Array) -> bool {
            self.base.constraint_test(params)
        }

        fn constraint(&self) -> Arc<dyn Constraint> {
            self.base.constraint()
        }

        fn record_calibration_result(&mut self, result: &CalibrationResult) {
            self.base.record_calibration_result(result);
        }
    }

    struct ToyHelper {
        model: Arc<RwLock<SharedToyModel>>,
        x: Real,
        target: Real,
    }

    impl CalibrationHelper for ToyHelper {
        fn calibration_error(&mut self) -> Result<Real> {
            Ok(self.target - self.model_value()?)
        }

        fn model_value(&self) -> Result<Real> {
            let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
            Ok(guard.a() * self.x + guard.b())
        }

        fn market_value(&self) -> Real {
            self.target
        }

        fn implied_volatility(
            &self,
            _target_value: Real,
            _accuracy: Real,
            _max_evaluations: Size,
            _min_vol: Volatility,
            _max_vol: Volatility,
        ) -> Result<Volatility> {
            Ok(0.0)
        }

        fn black_price(&self, _volatility: Volatility) -> Result<Real> {
            Ok(self.target)
        }
    }

    #[test]
    fn calibrate_model_with_shared_lock_and_fixed_parameter() -> Result<()> {
        // True model: y = 2.5 * x + 1.25
        let mut model = Arc::new(RwLock::new(SharedToyModel::new(1.0, 0.5)?));
        let mut helpers: Vec<ToyHelper> = [0.0, 1.0, 2.0, 3.0]
            .into_iter()
            .map(|x| ToyHelper {
                model: model.clone(),
                x,
                target: 2.5 * x + 1.25,
            })
            .collect();

        let mut lm = LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false);
        let ec = EndCriteria::with_all(500, 50, 1e-8, 1e-8, 1e-8)?;

        let res = calibrate_model(&mut model, &mut helpers, &mut lm, &ec, None, &[], &[])?;
        let guard = model.read().unwrap_or_else(PoisonError::into_inner);
        assert!((guard.a() - 2.5).abs() < 1e-5);
        assert!((guard.b() - 1.25).abs() < 1e-5);
        assert_eq!(res.end_criteria, guard.base.end_criteria());
        drop(guard);

        // Now fix parameter 1 (b = 1.25) and calibrate only a from wrong initial guess 0.5
        model.set_params(&Array::from_slice(&[0.5, 1.25]))?;
        let res_fixed = calibrate_model(
            &mut model,
            &mut helpers,
            &mut lm,
            &ec,
            None,
            &[],
            &[false, true],
        )?;
        assert!((res_fixed.params[0] - 2.5).abs() < 1e-5);
        assert!((res_fixed.params[1] - 1.25).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn private_constraint_and_evaluate_calibration_value() -> Result<()> {
        let model = SharedToyModel::new(1.5, -2.0)?;
        let c = model.constraint();
        assert!(c.test(&Array::from_slice(&[0.5, 4.0])));
        assert!(!c.test(&Array::from_slice(&[0.0, 4.0]))); // violates PositiveConstraint on arg 0
        assert!(!c.test(&Array::from_slice(&[0.5, 6.0]))); // violates BoundaryConstraint on arg 1
        assert!(!c.test(&Array::from_slice(&[0.5]))); // wrong length

        let lb = c.lower_bound(&Array::from_slice(&[1.5, -2.0]));
        let ub = c.upper_bound(&Array::from_slice(&[1.5, -2.0]));
        assert!((lb[0] - 0.0).abs() < 1e-15);
        assert!((lb[1] - (-5.0)).abs() < 1e-15);
        assert!((ub[1] - 5.0).abs() < 1e-15);

        let mut shared = Arc::new(RwLock::new(model));
        let mut helpers = vec![
            ToyHelper {
                model: shared.clone(),
                x: 2.0,
                target: 5.0,
            },
            ToyHelper {
                model: shared.clone(),
                x: 3.0,
                target: 7.0,
            },
        ];
        // At a=2.0, b=1.0: x=2 -> 5.0 (err 0), x=3 -> 7.0 (err 0) => obj = 0
        let val_zero =
            evaluate_calibration_value(&mut shared, &Array::from_slice(&[2.0, 1.0]), &mut helpers)?;
        assert!(val_zero.abs() < 1e-14);

        // At a=1.0, b=0.0: x=2 -> 2.0 (err 3), x=3 -> 3.0 (err 4) => sqrt(3^2 + 4^2) = 5.0
        let val_five =
            evaluate_calibration_value(&mut shared, &Array::from_slice(&[1.0, 0.0]), &mut helpers)?;
        assert!((val_five - 5.0).abs() < 1e-14);
        Ok(())
    }
}
