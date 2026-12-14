//! Model parameter abstractions and term-structure fitting parameters matching
//! `ql/models/parameter.hpp` and `ql/models/shortrate/twofactormodels/g2.hpp`.

use rustingale_core::{Compounding, QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::optimization::{Constraint, NoConstraint, PositiveConstraint};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Frequency;
use std::collections::HashMap;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, PoisonError, RwLock};

#[inline]
fn f64_bits(x: Time) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Evaluation strategy for a time-dependent model parameter (`QuantLib::Parameter::Impl`).
pub trait ParameterImpl: Send + Sync {
    /// Evaluates the parameter at time `t` given the raw parameter vector `params`.
    fn value(&self, params: &Array, t: Time) -> Real;
}

/// Time-dependent model parameter with an evaluation strategy and optimization constraint
/// (`QuantLib::Parameter`).
#[derive(Clone)]
pub struct Parameter {
    params: Array,
    impl_: Arc<dyn ParameterImpl>,
    constraint: Arc<dyn Constraint>,
}

impl fmt::Debug for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parameter")
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl Default for Parameter {
    fn default() -> Self {
        Self {
            params: Array::new(0),
            impl_: Arc::new(NullParameterImpl),
            constraint: Arc::new(NoConstraint),
        }
    }
}

impl Parameter {
    /// Creates a new `Parameter` with `size` zero-initialized parameters, evaluation strategy
    /// `impl_`, and optimization `constraint`.
    pub fn new(size: Size, impl_: Arc<dyn ParameterImpl>, constraint: Arc<dyn Constraint>) -> Self {
        Self {
            params: Array::new(size),
            impl_,
            constraint,
        }
    }

    /// Creates a new `Parameter` with explicit initial `params`, validating against `constraint`.
    pub fn with_params(
        params: Array,
        impl_: Arc<dyn ParameterImpl>,
        constraint: Arc<dyn Constraint>,
    ) -> Result<Self> {
        ql_require!(
            constraint.test(&params),
            "initial parameter values fail constraint check"
        );
        Ok(Self {
            params,
            impl_,
            constraint,
        })
    }

    /// Returns the raw parameter vector.
    #[inline]
    pub fn params(&self) -> &Array {
        &self.params
    }

    /// Updates parameter entry `i` to `x`.
    pub fn set_param(&mut self, i: Size, x: Real) -> Result<()> {
        let len = self.params.len();
        let slot = self.params.as_mut_slice().get_mut(i).ok_or_else(|| {
            QlError::OutOfRange(format!("parameter index {i} out of bounds ({len})"))
        })?;
        *slot = x;
        Ok(())
    }

    /// Replaces the entire parameter vector after checking its length matches `self.size()`.
    pub fn set_params(&mut self, params: Array) -> Result<()> {
        ql_require!(
            params.len() == self.params.len(),
            "parameter array length mismatch: expected {}, got {}",
            self.params.len(),
            params.len()
        );
        self.params = params;
        Ok(())
    }

    /// Returns `true` if `params` satisfies this parameter's constraint.
    #[inline]
    pub fn test_params(&self, params: &Array) -> bool {
        self.constraint.test(params)
    }

    /// Returns the number of scalar degrees of freedom in this parameter.
    #[inline]
    pub fn size(&self) -> Size {
        self.params.len()
    }

    /// Evaluates the parameter at time `t`.
    #[inline]
    pub fn value(&self, t: Time) -> Real {
        self.impl_.value(&self.params, t)
    }

    /// Returns a reference to the underlying parameter evaluation implementation.
    #[inline]
    pub fn implementation(&self) -> &Arc<dyn ParameterImpl> {
        &self.impl_
    }

    /// Returns a reference to the underlying optimization constraint.
    #[inline]
    pub fn constraint(&self) -> &Arc<dyn Constraint> {
        &self.constraint
    }
}

/// Evaluation implementation for [`ConstantParameter`] ($a(t) = a$).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstantParameterImpl;

impl ParameterImpl for ConstantParameterImpl {
    #[inline]
    fn value(&self, params: &Array, _t: Time) -> Real {
        params.as_slice().first().copied().unwrap_or(0.0)
    }
}

/// Time-invariant scalar model parameter $a(t) = a$ (`QuantLib::ConstantParameter`).
#[derive(Debug, Clone)]
pub struct ConstantParameter(Parameter);

impl ConstantParameter {
    /// Creates a zero-initialized `ConstantParameter` subject to `constraint`.
    pub fn new(constraint: Arc<dyn Constraint>) -> Self {
        Self(Parameter::new(
            1,
            Arc::new(ConstantParameterImpl),
            constraint,
        ))
    }

    /// Creates a `ConstantParameter` initialized to `value` and validated against `constraint`.
    pub fn with_value(value: Real, constraint: Arc<dyn Constraint>) -> Result<Self> {
        let mut param = Parameter::new(1, Arc::new(ConstantParameterImpl), constraint);
        param.set_param(0, value)?;
        ql_require!(param.test_params(param.params()), "{value}: invalid value");
        Ok(Self(param))
    }

    /// Creates an unconstrained `ConstantParameter` initialized to `value`.
    pub fn unconstrained(value: Real) -> Self {
        let mut param = Parameter::new(1, Arc::new(ConstantParameterImpl), Arc::new(NoConstraint));
        let _ = param.set_param(0, value);
        Self(param)
    }

    /// Creates a strictly positive `ConstantParameter` (`value > 0.0`).
    pub fn positive(value: Real) -> Result<Self> {
        Self::with_value(value, Arc::new(PositiveConstraint))
    }

    /// Returns a shared reference to the underlying [`Parameter`].
    #[inline]
    pub const fn as_parameter(&self) -> &Parameter {
        &self.0
    }

    /// Consumes this wrapper and returns the underlying [`Parameter`].
    #[inline]
    pub fn into_parameter(self) -> Parameter {
        self.0
    }
}

impl Deref for ConstantParameter {
    type Target = Parameter;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ConstantParameter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<ConstantParameter> for Parameter {
    fn from(value: ConstantParameter) -> Self {
        value.0
    }
}

/// Evaluation implementation for [`NullParameter`] ($a(t) = 0$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NullParameterImpl;

impl ParameterImpl for NullParameterImpl {
    #[inline]
    fn value(&self, _params: &Array, _t: Time) -> Real {
        0.0
    }
}

/// Parameter which is identically zero for all $t$ ($a(t) = 0$, `QuantLib::NullParameter`).
#[derive(Debug, Clone)]
pub struct NullParameter(Parameter);

impl Default for NullParameter {
    fn default() -> Self {
        Self::new()
    }
}

impl NullParameter {
    /// Creates a new `NullParameter` with zero degrees of freedom.
    pub fn new() -> Self {
        Self(Parameter::new(
            0,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        ))
    }

    /// Returns a shared reference to the underlying [`Parameter`].
    #[inline]
    pub const fn as_parameter(&self) -> &Parameter {
        &self.0
    }

    /// Consumes this wrapper and returns the underlying [`Parameter`].
    #[inline]
    pub fn into_parameter(self) -> Parameter {
        self.0
    }
}

impl Deref for NullParameter {
    type Target = Parameter;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for NullParameter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<NullParameter> for Parameter {
    fn from(value: NullParameter) -> Self {
        value.0
    }
}

/// Evaluation implementation for [`PiecewiseConstantParameter`].
#[derive(Debug, Clone)]
pub struct PiecewiseConstantParameterImpl {
    times: Vec<Time>,
}

impl PiecewiseConstantParameterImpl {
    /// Creates a piecewise-constant implementation over step times `times`.
    pub fn new(times: &[Time]) -> Self {
        Self {
            times: times.to_vec(),
        }
    }

    /// Returns the step times defining the piecewise-constant intervals.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }
}

impl ParameterImpl for PiecewiseConstantParameterImpl {
    fn value(&self, params: &Array, t: Time) -> Real {
        let i = self.times.partition_point(|&x| x <= t);
        params.as_slice().get(i).copied().unwrap_or(Real::NAN)
    }
}

/// Piecewise-constant parameter $a(t) = a_i$ for $t_{i-1} \le t < t_i$
/// (`QuantLib::PiecewiseConstantParameter`).
#[derive(Debug, Clone)]
pub struct PiecewiseConstantParameter(Parameter);

impl PiecewiseConstantParameter {
    /// Creates a `PiecewiseConstantParameter` with `times.len() + 1` zero-initialized values.
    pub fn new(times: &[Time], constraint: Arc<dyn Constraint>) -> Self {
        let n = times.len() + 1;
        Self(Parameter::new(
            n,
            Arc::new(PiecewiseConstantParameterImpl::new(times)),
            constraint,
        ))
    }

    /// Creates an unconstrained `PiecewiseConstantParameter`.
    pub fn unconstrained(times: &[Time]) -> Self {
        Self::new(times, Arc::new(NoConstraint))
    }

    /// Creates a `PiecewiseConstantParameter` initialized with `values`.
    pub fn with_values(
        times: &[Time],
        values: Array,
        constraint: Arc<dyn Constraint>,
    ) -> Result<Self> {
        ql_require!(
            values.len() == times.len() + 1,
            "expected {} parameter values, got {}",
            times.len() + 1,
            values.len()
        );
        let param = Parameter::with_params(
            values,
            Arc::new(PiecewiseConstantParameterImpl::new(times)),
            constraint,
        )?;
        Ok(Self(param))
    }

    /// Returns a shared reference to the underlying [`Parameter`].
    #[inline]
    pub const fn as_parameter(&self) -> &Parameter {
        &self.0
    }

    /// Consumes this wrapper and returns the underlying [`Parameter`].
    #[inline]
    pub fn into_parameter(self) -> Parameter {
        self.0
    }
}

impl Deref for PiecewiseConstantParameter {
    type Target = Parameter;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for PiecewiseConstantParameter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<PiecewiseConstantParameter> for Parameter {
    fn from(value: PiecewiseConstantParameter) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, Default)]
struct FittingState {
    times: Vec<Time>,
    values: Vec<Real>,
    lookup: HashMap<u64, Real>,
}

/// Thread-safe numerical yield-curve fitting parameter implementation
/// (`QuantLib::TermStructureFittingParameter::NumericalImpl`).
pub struct TermStructureFittingImpl {
    state: RwLock<FittingState>,
    term_structure: Arc<dyn YieldTermStructure>,
}

impl fmt::Debug for TermStructureFittingImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("TermStructureFittingImpl")
            .field("times", &state.times)
            .field("values", &state.values)
            .finish_non_exhaustive()
    }
}

impl TermStructureFittingImpl {
    /// Creates a new `TermStructureFittingImpl` backed by `term_structure`.
    pub fn new(term_structure: Arc<dyn YieldTermStructure>) -> Self {
        Self {
            state: RwLock::new(FittingState::default()),
            term_structure,
        }
    }

    /// Appends a `(t, x)` fitting point.
    pub fn set(&self, t: Time, x: Real) {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        guard.times.push(t);
        guard.values.push(x);
        guard.lookup.insert(f64_bits(t), x);
    }

    /// Updates the most recently added fitting value to `x`.
    pub fn change(&self, x: Real) -> Result<()> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("fitting parameter lock poisoned".into()))?;
        let last_t = guard.times.last().copied().ok_or_else(|| {
            QlError::InvalidOperation("fitting parameter has no entries to update".into())
        })?;
        let last = guard.values.last_mut().ok_or_else(|| {
            QlError::InvalidOperation("fitting parameter has no entries to update".into())
        })?;
        *last = x;
        guard.lookup.insert(f64_bits(last_t), x);
        Ok(())
    }

    /// Clears all stored `(t, x)` fitting points.
    pub fn reset(&self) {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        guard.times.clear();
        guard.values.clear();
        guard.lookup.clear();
    }

    /// Looks up the fitted value at exact time `t`, returning an error if unset.
    pub fn try_value(&self, t: Time) -> Result<Real> {
        let guard = self
            .state
            .read()
            .map_err(|_| QlError::InvalidOperation("fitting parameter lock poisoned".into()))?;
        guard
            .lookup
            .get(&f64_bits(t))
            .copied()
            .ok_or_else(|| QlError::MissingData("fitting parameter not set!".into()))
    }

    /// Returns a reference to the underlying yield term structure.
    #[inline]
    pub fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ParameterImpl for TermStructureFittingImpl {
    fn value(&self, _params: &Array, t: Time) -> Real {
        self.try_value(t).unwrap_or(Real::NAN)
    }
}

/// Deterministic time-dependent parameter used for yield-curve fitting
/// (`QuantLib::TermStructureFittingParameter`).
#[derive(Debug, Clone)]
pub struct TermStructureFittingParameter {
    param: Parameter,
    numerical_impl: Option<Arc<TermStructureFittingImpl>>,
}

impl TermStructureFittingParameter {
    /// Creates a `TermStructureFittingParameter` backed by a numerical [`TermStructureFittingImpl`].
    pub fn new(term_structure: Arc<dyn YieldTermStructure>) -> Self {
        let numerical = Arc::new(TermStructureFittingImpl::new(term_structure));
        let param = Parameter::new(0, numerical.clone(), Arc::new(NoConstraint));
        Self {
            param,
            numerical_impl: Some(numerical),
        }
    }

    /// Creates a `TermStructureFittingParameter` from an arbitrary [`ParameterImpl`].
    pub fn from_impl(impl_: Arc<dyn ParameterImpl>) -> Self {
        Self {
            param: Parameter::new(0, impl_, Arc::new(NoConstraint)),
            numerical_impl: None,
        }
    }

    /// Returns the numerical fitting implementation, if constructed with [`Self::new`].
    #[inline]
    pub const fn numerical_impl(&self) -> Option<&Arc<TermStructureFittingImpl>> {
        self.numerical_impl.as_ref()
    }

    /// Returns a shared reference to the underlying [`Parameter`].
    #[inline]
    pub const fn as_parameter(&self) -> &Parameter {
        &self.param
    }

    /// Consumes this wrapper and returns the underlying [`Parameter`].
    #[inline]
    pub fn into_parameter(self) -> Parameter {
        self.param
    }
}

impl Deref for TermStructureFittingParameter {
    type Target = Parameter;

    fn deref(&self) -> &Self::Target {
        &self.param
    }
}

impl DerefMut for TermStructureFittingParameter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.param
    }
}

impl From<TermStructureFittingParameter> for Parameter {
    fn from(value: TermStructureFittingParameter) -> Self {
        value.param
    }
}

/// Analytical term-structure fitting implementation for the G2++ two-factor model
/// (`QuantLib::G2::FittingParameter::Impl`).
///
/// Computes:
/// $$\varphi(t) = f(t) + \frac{1}{2}\left(\frac{\sigma(1 - e^{-at})}{a}\right)^2
/// + \frac{1}{2}\left(\frac{\eta(1 - e^{-bt})}{b}\right)^2
/// + \rho \frac{\sigma(1 - e^{-at})}{a}\frac{\eta(1 - e^{-bt})}{b}$$
///
/// where $f(t)$ is the continuous instantaneous forward rate at $t$.
#[derive(Clone)]
pub struct G2FittingImpl {
    term_structure: Arc<dyn YieldTermStructure>,
    a: Real,
    sigma: Real,
    b: Real,
    eta: Real,
    rho: Real,
}

impl fmt::Debug for G2FittingImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("G2FittingImpl")
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .field("b", &self.b)
            .field("eta", &self.eta)
            .field("rho", &self.rho)
            .finish_non_exhaustive()
    }
}

impl G2FittingImpl {
    /// Creates a new `G2FittingImpl`.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
    ) -> Self {
        Self {
            term_structure,
            a,
            sigma,
            b,
            eta,
            rho,
        }
    }

    /// Evaluates $\varphi(t)$, propagating any yield-curve lookup error.
    pub fn try_value(&self, t: Time) -> Result<Real> {
        let forward = self
            .term_structure
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate();
        let temp1 = if self.a == 0.0 {
            self.sigma * t
        } else {
            self.sigma * (1.0 - (-self.a * t).exp()) / self.a
        };
        let temp2 = if self.b == 0.0 {
            self.eta * t
        } else {
            self.eta * (1.0 - (-self.b * t).exp()) / self.b
        };
        Ok(0.5 * temp1 * temp1 + 0.5 * temp2 * temp2 + self.rho * temp1 * temp2 + forward)
    }

    /// Returns a reference to the underlying yield term structure.
    #[inline]
    pub fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ParameterImpl for G2FittingImpl {
    fn value(&self, _params: &Array, t: Time) -> Real {
        self.try_value(t).unwrap_or(Real::NAN)
    }
}

/// Analytical term-structure fitting parameter $\varphi(t)$ for the G2++ model
/// (`QuantLib::G2::FittingParameter`).
#[derive(Debug, Clone)]
pub struct G2FittingParameter(TermStructureFittingParameter);

impl G2FittingParameter {
    /// Creates a `G2FittingParameter` for the given yield curve and G2++ parameters.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
    ) -> Self {
        let impl_ = Arc::new(G2FittingImpl::new(term_structure, a, sigma, b, eta, rho));
        Self(TermStructureFittingParameter::from_impl(impl_))
    }

    /// Returns a shared reference to the underlying [`Parameter`].
    #[inline]
    pub const fn as_parameter(&self) -> &Parameter {
        self.0.as_parameter()
    }

    /// Consumes this wrapper and returns the underlying [`Parameter`].
    #[inline]
    pub fn into_parameter(self) -> Parameter {
        self.0.into_parameter()
    }
}

impl Deref for G2FittingParameter {
    type Target = Parameter;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for G2FittingParameter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<G2FittingParameter> for Parameter {
    fn from(value: G2FittingParameter) -> Self {
        value.0.into_parameter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustingale_math::optimization::BoundaryConstraint;
    use rustingale_termstructures::FlatForward;
    use rustingale_time::daycounters::Actual365Fixed;
    use rustingale_time::{Date, DayCounter, Month};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn parameter_types_are_send_sync() {
        assert_send_sync::<Parameter>();
        assert_send_sync::<ConstantParameter>();
        assert_send_sync::<NullParameter>();
        assert_send_sync::<PiecewiseConstantParameter>();
        assert_send_sync::<TermStructureFittingImpl>();
        assert_send_sync::<TermStructureFittingParameter>();
        assert_send_sync::<G2FittingImpl>();
        assert_send_sync::<G2FittingParameter>();
    }

    #[test]
    fn constant_and_null_parameters() -> Result<()> {
        let c = ConstantParameter::with_value(0.05, Arc::new(PositiveConstraint))?;
        assert!((c.value(0.0) - 0.05).abs() < 1e-15);
        assert!((c.value(10.0) - 0.05).abs() < 1e-15);
        assert_eq!(c.size(), 1);
        assert!(c.test_params(&Array::from_slice(&[0.01])));
        assert!(!c.test_params(&Array::from_slice(&[0.0])));

        assert!(ConstantParameter::with_value(-0.1, Arc::new(PositiveConstraint)).is_err());

        let n = NullParameter::new();
        assert_eq!(n.size(), 0);
        assert!((n.value(3.5)).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn piecewise_constant_parameter_matches_upper_bound() -> Result<()> {
        let times = [1.0, 2.0, 5.0];
        let values = Array::from_slice(&[0.01, 0.02, 0.03, 0.04]);
        let pc = PiecewiseConstantParameter::with_values(
            &times,
            values,
            Arc::new(BoundaryConstraint::new(0.0, 1.0)),
        )?;
        assert_eq!(pc.size(), 4);
        assert!((pc.value(0.5) - 0.01).abs() < 1e-15);
        assert!((pc.value(1.0) - 0.02).abs() < 1e-15);
        assert!((pc.value(1.5) - 0.02).abs() < 1e-15);
        assert!((pc.value(2.0) - 0.03).abs() < 1e-15);
        assert!((pc.value(5.0) - 0.04).abs() < 1e-15);
        assert!((pc.value(10.0) - 0.04).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn term_structure_and_g2_fitting_parameters() -> Result<()> {
        let ref_date = Date::from_ymd(2025, Month::January, 2)?;
        let dc = DayCounter::from(Actual365Fixed::default());
        let curve: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(ref_date, 0.03, dc)?);

        let fitting = TermStructureFittingParameter::new(curve.clone());
        if let Some(num) = fitting.numerical_impl() {
            assert!(num.try_value(0.5).is_err());
            num.set(0.5, 0.04);
            num.change(0.042)?;
            assert!((fitting.value(0.5) - 0.042).abs() < 1e-15);
            num.reset();
            assert!(num.try_value(0.5).is_err());
        } else {
            return Err(QlError::InvalidOperation("expected numerical impl".into()));
        }

        let a = 0.1;
        let sigma = 0.01;
        let b = 0.2;
        let eta = 0.015;
        let rho = -0.5;
        let g2_phi = G2FittingParameter::new(curve, a, sigma, b, eta, rho);
        let t = 2.0;
        let temp1 = sigma * (1.0 - (-a * t).exp()) / a;
        let temp2 = eta * (1.0 - (-b * t).exp()) / b;
        let expected = 0.03 + 0.5 * temp1 * temp1 + 0.5 * temp2 * temp2 + rho * temp1 * temp2;
        assert!((g2_phi.value(t) - expected).abs() < 1e-12);
        Ok(())
    }
}
