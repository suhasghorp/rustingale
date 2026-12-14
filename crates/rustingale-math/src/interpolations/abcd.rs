//! Abcd 1-D interpolation matching `ql/math/interpolations/abcdinterpolation.hpp`
//! and `ql/termstructures/volatility/abcd.{hpp,cpp}`, `abcdcalibration.{hpp,cpp}`.

use crate::array::Array;
use crate::distributions::CumulativeNormalDistribution;
use crate::functions::AbcdMathFunction;
use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::interpolations::linear::LinearInterpolation;
use crate::interpolations::xabr::CalibParam;
use crate::optimization::{
    CostFunction, EndCriteria, EndCriteriaType, LevenbergMarquardt, NoConstraint,
    OptimizationMethod, ParametersTransformation, Problem, ProjectedCostFunction,
};
use rustingale_core::{QlError, Real, Result, Size, Time, close, ql_require};
use std::fmt;
use std::sync::{Arc, Mutex};

/// Abcd functional form for instantaneous volatility (`QuantLib::AbcdFunction`):
/// $$f(T - t) = [a + b(T - t)] e^{-c(T - t)} + d.$$
#[derive(Debug, Clone, PartialEq)]
pub struct AbcdFunction {
    math: AbcdMathFunction,
}

impl Default for AbcdFunction {
    fn default() -> Self {
        Self::new(-0.06, 0.17, 0.54, 0.17).expect("default AbcdFunction parameters are valid")
    }
}

impl AbcdFunction {
    /// Creates a new `AbcdFunction` with parameters `(a, b, c, d)`.
    pub fn new(a: Real, b: Real, c: Real, d: Real) -> Result<Self> {
        Ok(Self {
            math: AbcdMathFunction::new(a, b, c, d)?,
        })
    }

    /// Evaluates $f(t)$ for $t \ge 0$.
    pub fn value(&self, t: Time) -> Real {
        self.math.value(t)
    }

    /// Returns parameter `a`.
    pub fn a(&self) -> Real {
        self.math.a()
    }

    /// Returns parameter `b`.
    pub fn b(&self) -> Real {
        self.math.b()
    }

    /// Returns parameter `c`.
    pub fn c(&self) -> Real {
        self.math.c()
    }

    /// Returns parameter `d`.
    pub fn d(&self) -> Real {
        self.math.d()
    }

    /// Maximum value of the volatility function.
    pub fn maximum_volatility(&self) -> Real {
        self.math.maximum_value()
    }

    /// Volatility function value at time 0: $f(0)$.
    pub fn short_term_volatility(&self) -> Real {
        self.math.value(0.0)
    }

    /// Volatility function value at $+\infty$: $f(\infty) = d$.
    pub fn long_term_volatility(&self) -> Real {
        self.math.long_term_value()
    }

    /// Instantaneous covariance at time `t` between `T`-fixing and `S`-fixing rates.
    pub fn covariance_inst(&self, t: Time, t_fix: Time, s_fix: Time) -> Real {
        self.value(t_fix - t) * self.value(s_fix - t)
    }

    /// Integral of the instantaneous covariance between `t1` and `t2`.
    pub fn covariance(&self, t1: Time, t2: Time, t_fix: Time, s_fix: Time) -> Result<Real> {
        ql_require!(
            t1 <= t2,
            "integrations bounds ({t1}, {t2}) are in reverse order"
        );
        let cut_off = s_fix.min(t_fix);
        if t1 >= cut_off {
            Ok(0.0)
        } else {
            let cut_off = t2.min(cut_off);
            Ok(self.primitive(cut_off, t_fix, s_fix) - self.primitive(t1, t_fix, s_fix))
        }
    }

    /// Variance between `t_min` and `t_max` of `T`-fixing rate.
    pub fn variance(&self, t_min: Time, t_max: Time, t_fix: Time) -> Result<Real> {
        self.covariance(t_min, t_max, t_fix, t_fix)
    }

    /// Average volatility in `[t_min, t_max]` of `T`-fixing rate.
    pub fn volatility(&self, t_min: Time, t_max: Time, t_fix: Time) -> Result<Real> {
        if close(t_max, t_min) {
            return Ok(self.instantaneous_volatility(t_max, t_fix));
        }
        ql_require!(t_max > t_min, "tMax must be > tMin");
        Ok((self.variance(t_min, t_max, t_fix)? / (t_max - t_min)).sqrt())
    }

    /// Instantaneous volatility at time `u` of `T`-fixing rate.
    pub fn instantaneous_volatility(&self, u: Time, t_fix: Time) -> Real {
        self.instantaneous_variance(u, t_fix).sqrt()
    }

    /// Instantaneous variance at time `u` of `T`-fixing rate.
    pub fn instantaneous_variance(&self, u: Time, t_fix: Time) -> Real {
        self.instantaneous_covariance(u, t_fix, t_fix)
    }

    /// Instantaneous covariance at time `u` between `T` and `S` fixing rates.
    pub fn instantaneous_covariance(&self, u: Time, t_fix: Time, s_fix: Time) -> Real {
        self.value(t_fix - u) * self.value(s_fix - u)
    }

    /// Indefinite integral $\int f(T - t) f(S - t)\,dt$.
    pub fn primitive(&self, t: Time, t_fix: Time, s_fix: Time) -> Real {
        if t_fix < t || s_fix < t {
            return 0.0;
        }
        let a = self.a();
        let b = self.b();
        let c = self.c();
        let d = self.d();

        if close(c, 0.0) {
            let v = a + d;
            return t
                * (v * v + v * b * s_fix + v * b * t_fix - v * b * t + b * b * s_fix * t_fix
                    - 0.5 * b * b * t * (s_fix + t_fix)
                    + b * b * t * t / 3.0);
        }

        let k1 = (c * t).exp();
        let k2 = (c * s_fix).exp();
        let k3 = (c * t_fix).exp();

        (b * b
            * (-1.0 - 2.0 * c * c * s_fix * t_fix - c * (s_fix + t_fix)
                + k1 * k1
                    * (1.0
                        + c * (s_fix + t_fix - 2.0 * t)
                        + 2.0 * c * c * (s_fix - t) * (t_fix - t)))
            + 2.0
                * c
                * c
                * (2.0 * d * a * (k2 + k3) * (k1 - 1.0)
                    + a * a * (k1 * k1 - 1.0)
                    + 2.0 * c * d * d * k2 * k3 * t)
            + 2.0
                * b
                * c
                * (a * (-1.0 - c * (s_fix + t_fix)
                    + k1 * k1 * (1.0 + c * (s_fix + t_fix - 2.0 * t)))
                    - 2.0
                        * d
                        * (k3 * (1.0 + c * s_fix) + k2 * (1.0 + c * t_fix)
                            - k1 * k3 * (1.0 + c * (s_fix - t))
                            - k1 * k2 * (1.0 + c * (t_fix - t)))))
            / (4.0 * c * c * c * k2 * k3)
    }
}

/// The instantaneous covariance of two rates as a function of time, for
/// checking [`AbcdFunction::covariance`] by numerical integration
/// (`QuantLib::AbcdSquared`).
#[derive(Debug, Clone, PartialEq)]
pub struct AbcdSquared {
    abcd: AbcdFunction,
    t_fix: Time,
    s_fix: Time,
}

impl AbcdSquared {
    /// The covariance of the rates fixing at `t_fix` and `s_fix`.
    pub const fn new(abcd: AbcdFunction, t_fix: Time, s_fix: Time) -> Self {
        Self { abcd, t_fix, s_fix }
    }

    /// The covariance at time `t`.
    pub fn value(&self, t: Time) -> Real {
        self.abcd.covariance_inst(t, self.t_fix, self.s_fix)
    }
}

/// Evaluates Black volatility implied by the `Abcd` parameterization at maturity `u`
/// (`QuantLib::abcdBlackVolatility`).
pub fn abcd_black_volatility(u: Time, a: Real, b: Real, c: Real, d: Real) -> Result<Real> {
    let model = AbcdFunction::new(a, b, c, d)?;
    model.volatility(0.0, u, u)
}

#[derive(Debug, Clone, Copy, Default)]
struct AbcdParametersTransformation;

impl ParametersTransformation for AbcdParametersTransformation {
    fn direct(&self, x: &Array) -> Array {
        let mut y = Array::new(4);
        y[1] = x[1];
        y[2] = x[2].exp();
        y[3] = x[3].exp();
        y[0] = x[0].exp() - y[3];
        y
    }

    fn inverse(&self, x: &Array) -> Array {
        let mut y = Array::new(4);
        y[1] = x[1];
        y[2] = x[2].ln();
        y[3] = x[3].ln();
        y[0] = (x[0] + x[3]).ln();
        y
    }
}

struct AbcdError {
    times: Vec<Real>,
    black_vols: Vec<Real>,
    weights: Vec<Real>,
    transform: AbcdParametersTransformation,
}

impl CostFunction for AbcdError {
    fn value(&self, x: &Array) -> Result<Real> {
        let y = self.transform.direct(x);
        let model = AbcdFunction::new(y[0], y[1], y[2], y[3])?;
        let n = self.times.len() as Real;
        let mut squared_error = 0.0;
        for i in 0..self.times.len() {
            let v = model.volatility(0.0, self.times[i], self.times[i])?;
            let err = v - self.black_vols[i];
            squared_error += err * err * self.weights[i];
        }
        Ok((n * squared_error / (n - 1.0)).sqrt())
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let y = self.transform.direct(x);
        let model = AbcdFunction::new(y[0], y[1], y[2], y[3])?;
        let mut results = Array::new(self.times.len());
        for i in 0..self.times.len() {
            let v = model.volatility(0.0, self.times[i], self.times[i])?;
            results[i] = (v - self.black_vols[i]) * self.weights[i].sqrt();
        }
        Ok(results)
    }
}

/// Calibrator for `AbcdFunction` against Black volatilities (`QuantLib::AbcdCalibration`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub struct AbcdCalibration {
    a_is_fixed: bool,
    b_is_fixed: bool,
    c_is_fixed: bool,
    d_is_fixed: bool,
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    abcd_end_criteria: EndCriteriaType,
    end_criteria: EndCriteria,
    opt_method: Arc<Mutex<dyn OptimizationMethod>>,
    weights: Vec<Real>,
    vega_weighted: bool,
    times: Vec<Real>,
    black_vols: Vec<Real>,
}

impl fmt::Debug for AbcdCalibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AbcdCalibration")
            .field("a", &self.a)
            .field("b", &self.b)
            .field("c", &self.c)
            .field("d", &self.d)
            .field("end_criteria", &self.abcd_end_criteria)
            .finish_non_exhaustive()
    }
}

impl AbcdCalibration {
    /// Creates a new `AbcdCalibration`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn new(
        times: Vec<Real>,
        black_vols: Vec<Real>,
        a_guess: Real,
        b_guess: Real,
        c_guess: Real,
        d_guess: Real,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Result<Self> {
        AbcdMathFunction::validate(a_guess, b_guess, c_guess, d_guess)?;
        ql_require!(
            black_vols.len() == times.len(),
            "mismatch between number of times ({}) and blackVols ({})",
            times.len(),
            black_vols.len()
        );
        ql_require!(
            !times.is_empty(),
            "AbcdCalibration requires at least one point"
        );

        let opt_method = opt_method.unwrap_or_else(|| {
            Arc::new(Mutex::new(LevenbergMarquardt::new(
                1.0e-8, 1.0e-8, 1.0e-8, false,
            )))
        });
        let end_criteria = match end_criteria {
            Some(ec) => ec,
            None => EndCriteria::with_all(10_000, 1_000, 1.0e-8, 0.3e-4, 0.3e-4)?,
        };
        let n = black_vols.len();
        Ok(Self {
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            a: a_guess,
            b: b_guess,
            c: c_guess,
            d: d_guess,
            abcd_end_criteria: EndCriteriaType::None,
            end_criteria,
            opt_method,
            weights: vec![1.0 / (n as Real); n],
            vega_weighted,
            times,
            black_vols,
        })
    }

    /// Runs the optimization to fit `(a, b, c, d)`.
    pub fn compute(&mut self) -> Result<()> {
        if self.vega_weighted {
            let cnd = CumulativeNormalDistribution::standard();
            let mut weights_sum = 0.0;
            for i in 0..self.times.len() {
                let std_dev = (self.black_vols[i] * self.black_vols[i] * self.times[i]).sqrt();
                self.weights[i] = cnd.derivative(0.5 * std_dev);
                weights_sum += self.weights[i];
            }
            for w in &mut self.weights {
                *w /= weights_sum;
            }
        }

        if self.a_is_fixed && self.b_is_fixed && self.c_is_fixed && self.d_is_fixed {
            self.abcd_end_criteria = EndCriteriaType::None;
            return Ok(());
        }

        let transform = AbcdParametersTransformation;
        let cost_function = AbcdError {
            times: self.times.clone(),
            black_vols: self.black_vols.clone(),
            weights: self.weights.clone(),
            transform,
        };

        let guess = Array::from_slice(&[self.a, self.b, self.c, self.d]);
        let params_fixed = vec![
            self.a_is_fixed,
            self.b_is_fixed,
            self.c_is_fixed,
            self.d_is_fixed,
        ];
        let inv_guess = transform.inverse(&guess);
        let projected_fn = ProjectedCostFunction::new(&cost_function, &inv_guess, params_fixed)?;
        let projected_guess = projected_fn.projection().project(&inv_guess);

        let constraint = NoConstraint;
        let mut problem = Problem::new(&projected_fn, &constraint, projected_guess?);
        {
            let mut method = self
                .opt_method
                .lock()
                .map_err(|_| QlError::InvalidOperation("optimizer mutex poisoned".to_string()))?;
            self.abcd_end_criteria = method.minimize(&mut problem, &self.end_criteria)?;
        }

        let transf_result = projected_fn.projection().include(problem.current_value())?;
        let result = transform.direct(&transf_result);
        AbcdMathFunction::validate(result[0], result[1], result[2], result[3])?;
        self.a = result[0];
        self.b = result[1];
        self.c = result[2];
        self.d = result[3];
        Ok(())
    }

    /// Evaluates calibrated Black volatility at `x`.
    pub fn value(&self, x: Real) -> Result<Real> {
        abcd_black_volatility(x, self.a, self.b, self.c, self.d)
    }

    /// Adjustment factors `k[i] = blackVols[i] / value(t[i])`.
    pub fn k(&self, t: &[Real], black_vols: &[Real]) -> Result<Vec<Real>> {
        ql_require!(
            black_vols.len() == t.len(),
            "mismatch between number of times ({}) and blackVols ({})",
            t.len(),
            black_vols.len()
        );
        let mut out = Vec::with_capacity(t.len());
        for i in 0..t.len() {
            out.push(black_vols[i] / self.value(t[i])?);
        }
        Ok(out)
    }

    /// Root-mean-square weighted error.
    pub fn error(&self) -> Result<Real> {
        let n = self.times.len() as Real;
        let mut squared_error = 0.0;
        for i in 0..self.times.len() {
            let err = self.value(self.times[i])? - self.black_vols[i];
            squared_error += err * err * self.weights[i];
        }
        Ok((n * squared_error / (n - 1.0)).sqrt())
    }

    /// Maximum absolute error across calibration points.
    pub fn max_error(&self) -> Result<Real> {
        let mut max_err: Real = 0.0;
        for i in 0..self.times.len() {
            let err = (self.value(self.times[i])? - self.black_vols[i]).abs();
            max_err = max_err.max(err);
        }
        Ok(max_err)
    }

    /// Returns parameter `a`.
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Returns parameter `b`.
    pub const fn b(&self) -> Real {
        self.b
    }

    /// Returns parameter `c`.
    pub const fn c(&self) -> Real {
        self.c
    }

    /// Returns parameter `d`.
    pub const fn d(&self) -> Real {
        self.d
    }

    /// Returns termination reason from the last calibration.
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.abcd_end_criteria
    }
}

/// Abcd interpolation implementation.
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub(crate) struct AbcdInterpolationImpl {
    grid: GridData,
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    a_is_fixed: bool,
    b_is_fixed: bool,
    c_is_fixed: bool,
    d_is_fixed: bool,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    k: Vec<Real>,
    error: Option<Real>,
    max_error: Option<Real>,
    abcd_end_criteria: EndCriteriaType,
    calibrator: Option<AbcdCalibration>,
}

impl fmt::Debug for AbcdInterpolationImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AbcdInterpolationImpl")
            .field("a", &self.a)
            .field("b", &self.b)
            .field("c", &self.c)
            .field("d", &self.d)
            .finish_non_exhaustive()
    }
}

impl AbcdInterpolationImpl {
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        a: Option<Real>,
        b: Option<Real>,
        c: Option<Real>,
        d: Option<Real>,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Result<Self> {
        let grid = GridData::new(x, y, Abcd::REQUIRED_POINTS)?;
        let (a_val, a_fixed) = match a {
            Some(v) => (v, a_is_fixed),
            None => (-0.06, false),
        };
        let (b_val, b_fixed) = match b {
            Some(v) => (v, b_is_fixed),
            None => (0.17, false),
        };
        let (c_val, c_fixed) = match c {
            Some(v) => (v, c_is_fixed),
            None => (0.54, false),
        };
        let (d_val, d_fixed) = match d {
            Some(v) => (v, d_is_fixed),
            None => (0.17, false),
        };

        AbcdMathFunction::validate(a_val, b_val, c_val, d_val)?;

        Ok(Self {
            grid,
            a: a_val,
            b: b_val,
            c: c_val,
            d: d_val,
            a_is_fixed: a_fixed,
            b_is_fixed: b_fixed,
            c_is_fixed: c_fixed,
            d_is_fixed: d_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            k: Vec::new(),
            error: None,
            max_error: None,
            abcd_end_criteria: EndCriteriaType::None,
            calibrator: None,
        })
    }
}

impl InterpolationImpl for AbcdInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        let mut calibrator = AbcdCalibration::new(
            self.grid.x.clone(),
            self.grid.y.clone(),
            self.a,
            self.b,
            self.c,
            self.d,
            self.a_is_fixed,
            self.b_is_fixed,
            self.c_is_fixed,
            self.d_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
        )?;
        calibrator.compute()?;
        self.a = calibrator.a();
        self.b = calibrator.b();
        self.c = calibrator.c();
        self.d = calibrator.d();
        self.k = calibrator.k(&self.grid.x, &self.grid.y)?;
        self.error = Some(calibrator.error()?);
        self.max_error = Some(calibrator.max_error()?);
        self.abcd_end_criteria = calibrator.end_criteria();
        self.calibrator = Some(calibrator);
        Ok(())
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
        ql_require!(x >= 0.0, "time must be non negative: {x} not allowed");
        let cal = self.calibrator.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("AbcdInterpolation has not been updated yet".to_string())
        })?;
        cal.value(x)
    }

    fn primitive(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Abcd primitive not implemented".to_string(),
        ))
    }

    fn derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Abcd derivative not implemented".to_string(),
        ))
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Abcd secondDerivative not implemented".to_string(),
        ))
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Abcd interpolation between discrete volatility points (`QuantLib::AbcdInterpolation`).
#[derive(Debug, Clone)]
pub struct AbcdInterpolation {
    impl_: AbcdInterpolationImpl,
    extrapolate: bool,
}

impl AbcdInterpolation {
    /// Creates and initializes an `AbcdInterpolation`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        a: Option<Real>,
        b: Option<Real>,
        c: Option<Real>,
        d: Option<Real>,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Result<Self> {
        Self::with_update(
            x,
            y,
            a,
            b,
            c,
            d,
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            true,
        )
    }

    /// Creates an `AbcdInterpolation`, optionally deferring calibration until `update()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn with_update(
        x: Vec<Real>,
        y: Vec<Real>,
        a: Option<Real>,
        b: Option<Real>,
        c: Option<Real>,
        d: Option<Real>,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        update: bool,
    ) -> Result<Self> {
        let mut impl_ = AbcdInterpolationImpl::new(
            x,
            y,
            a,
            b,
            c,
            d,
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
        )?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Calibrated `a` parameter.
    pub const fn a(&self) -> Real {
        self.impl_.a
    }

    /// Calibrated `b` parameter.
    pub const fn b(&self) -> Real {
        self.impl_.b
    }

    /// Calibrated `c` parameter.
    pub const fn c(&self) -> Real {
        self.impl_.c
    }

    /// Calibrated `d` parameter.
    pub const fn d(&self) -> Real {
        self.impl_.d
    }

    /// Adjustment factors `k`.
    pub fn k(&self) -> &[Real] {
        &self.impl_.k
    }

    /// Linearly interpolated adjustment factor `k(t)`.
    pub fn k_at(&self, t: Time) -> Result<Real> {
        LinearInterpolation::new(self.impl_.grid.x.clone(), self.impl_.k.clone())?.value(t)
    }

    /// Calibration RMS error (if calibrated).
    pub const fn rms_error(&self) -> Option<Real> {
        self.impl_.error
    }

    /// Calibration max error (if calibrated).
    pub const fn max_error(&self) -> Option<Real> {
        self.impl_.max_error
    }

    /// Optimization termination reason.
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.impl_.abcd_end_criteria
    }
}

impl_interpolation1d_boilerplate!(AbcdInterpolation, AbcdInterpolationImpl);

/// Abcd interpolation factory and traits (`QuantLib::Abcd`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ calibration flags"
)]
pub struct Abcd {
    a: Option<Real>,
    b: Option<Real>,
    c: Option<Real>,
    d: Option<Real>,
    a_is_fixed: bool,
    b_is_fixed: bool,
    c_is_fixed: bool,
    d_is_fixed: bool,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
}

impl fmt::Debug for Abcd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Abcd")
            .field("a", &self.a)
            .field("b", &self.b)
            .field("c", &self.c)
            .field("d", &self.d)
            .field("vega_weighted", &self.vega_weighted)
            .finish_non_exhaustive()
    }
}

impl Abcd {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;

    /// Creates an `Abcd` factory.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors QuantLib C++ parameter flags"
    )]
    pub fn new(
        a: Option<Real>,
        b: Option<Real>,
        c: Option<Real>,
        d: Option<Real>,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Self {
        Self {
            a,
            b,
            c,
            d,
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
        }
    }

    /// Creates a fluent [`AbcdBuilder`] for configuring and calibrating `Abcd` parameters.
    #[must_use]
    pub fn builder() -> AbcdBuilder {
        AbcdBuilder::new()
    }
}

/// Fluent builder for configuring [`Abcd`] and [`AbcdInterpolation`] using [`CalibParam`].
#[derive(Clone, Default)]
pub struct AbcdBuilder {
    a: CalibParam,
    b: CalibParam,
    c: CalibParam,
    d: CalibParam,
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
}

impl fmt::Debug for AbcdBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AbcdBuilder")
            .field("a", &self.a)
            .field("b", &self.b)
            .field("c", &self.c)
            .field("d", &self.d)
            .field("vega_weighted", &self.vega_weighted)
            .finish_non_exhaustive()
    }
}

impl AbcdBuilder {
    /// Creates an `AbcdBuilder` with all parameters free and default optimizer settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets $a$ calibration specification.
    #[must_use]
    pub const fn a(mut self, a: CalibParam) -> Self {
        self.a = a;
        self
    }

    /// Sets $b$ calibration specification.
    #[must_use]
    pub const fn b(mut self, b: CalibParam) -> Self {
        self.b = b;
        self
    }

    /// Sets $c$ calibration specification.
    #[must_use]
    pub const fn c(mut self, c: CalibParam) -> Self {
        self.c = c;
        self
    }

    /// Sets $d$ calibration specification.
    #[must_use]
    pub const fn d(mut self, d: CalibParam) -> Self {
        self.d = d;
        self
    }

    /// Sets whether objective errors are vega-weighted.
    #[must_use]
    pub const fn vega_weighted(mut self, vega_weighted: bool) -> Self {
        self.vega_weighted = vega_weighted;
        self
    }

    /// Sets stopping criteria for optimization.
    #[must_use]
    pub const fn end_criteria(mut self, end_criteria: EndCriteria) -> Self {
        self.end_criteria = Some(end_criteria);
        self
    }

    /// Sets the optimization method.
    #[must_use]
    pub fn opt_method<M: OptimizationMethod + 'static>(mut self, opt_method: M) -> Self {
        self.opt_method = Some(Arc::new(Mutex::new(opt_method)));
        self
    }

    /// Builds an [`Abcd`] interpolator factory.
    #[must_use]
    pub fn build(self) -> Abcd {
        let (a, a_is_fixed) = self.a.into_parts();
        let (b, b_is_fixed) = self.b.into_parts();
        let (c, c_is_fixed) = self.c.into_parts();
        let (d, d_is_fixed) = self.d.into_parts();
        Abcd::new(
            a,
            b,
            c,
            d,
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method,
        )
    }

    /// Builds an initialized [`AbcdInterpolation`] over `(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns an error if grid validation or calibration fails.
    pub fn build_interpolation(self, x: Vec<Real>, y: Vec<Real>) -> Result<AbcdInterpolation> {
        let (a, a_is_fixed) = self.a.into_parts();
        let (b, b_is_fixed) = self.b.into_parts();
        let (c, c_is_fixed) = self.c.into_parts();
        let (d, d_is_fixed) = self.d.into_parts();
        AbcdInterpolation::new(
            x,
            y,
            a,
            b,
            c,
            d,
            a_is_fixed,
            b_is_fixed,
            c_is_fixed,
            d_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method,
        )
    }
}

impl Interpolator for Abcd {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(AbcdInterpolation::new(
            x,
            y,
            self.a,
            self.b,
            self.c,
            self.d,
            self.a_is_fixed,
            self.b_is_fixed,
            self.c_is_fixed,
            self.d_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
        )?
        .into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(AbcdInterpolation::with_update(
            x,
            y,
            self.a,
            self.b,
            self.c,
            self.d,
            self.a_is_fixed,
            self.b_is_fixed,
            self.c_is_fixed,
            self.d_is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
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
