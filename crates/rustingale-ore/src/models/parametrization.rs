//! Base parametrization traits and piecewise-constant integration helpers.
//!
//! Mirrors `qle/models/parametrization.hpp` and `qle/models/piecewiseconstanthelper.hpp`.

use rustingale_core::{Real, Result, Size, Time, close_enough, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::Array;
use rustingale_math::integrals::piecewise_function;
use rustingale_math::optimization::{Constraint, NoConstraint};
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;
use std::sync::Arc;

/// Default step size for first-order central differences in [`Parametrization`].
pub(crate) const DEFAULT_DIFF_H: Real = 1.0e-6;
/// Default step size for second-order central differences in [`Parametrization`].
pub(crate) const DEFAULT_DIFF_H2: Real = 1.0e-4;
/// Cutoff below which piecewise-constant mean reversion is treated as zero.
pub(crate) const ZERO_CUTOFF: Real = 1.0e-6;

/// Evaluates a left-continuous right-limit (LCRL) piecewise-constant function
/// matching `QL_PIECEWISE_FUNCTION2(X, Y, x)`.
///
/// Takes values `y[0], ..., y[n-1]` on `(-inf, x[0]], (x[0], x[1]], ..., (x[n-2], inf)`.
pub(crate) fn piecewise_function_lcrl(x_grid: &[Real], y_values: &[Real], t: Real) -> Real {
    if y_values.is_empty() {
        return 0.0;
    }
    let idx = x_grid
        .partition_point(|&xi| xi < t)
        .min(y_values.len() - 1);
    y_values[idx]
}

/// Base trait for model parametrizations distinguishing raw (unconstrained optimizer)
/// parameters from actual (economic) parameters (`QuantExt::Parametrization`).
///
/// `actual = direct(i, raw)` and `raw = inverse(i, actual)`.
pub trait Parametrization: Send + Sync + std::fmt::Debug {
    /// Currency associated with this parametrization.
    fn currency(&self) -> &Currency;

    /// Name associated with this parametrization (currency code, equity name, etc.).
    fn name(&self) -> &str;

    /// Number of parameter vectors in this parametrization.
    fn number_of_parameters(&self) -> Size {
        0
    }

    /// Time breakpoints associated with parameter `i`.
    fn parameter_times(&self, _i: Size) -> &[Real] {
        &[]
    }

    /// Raw parameter vector `i` (used by calibration optimizers).
    fn parameter(&self, _i: Size) -> Option<&Parameter> {
        None
    }

    /// Mutable reference to raw parameter vector `i`.
    fn parameter_mut(&mut self, _i: Size) -> Option<&mut Parameter> {
        None
    }

    /// Actual (transformed) parameter values for parameter `i`.
    fn parameter_values(&self, i: Size) -> Array {
        let Some(param) = self.parameter(i) else {
            return Array::new(0);
        };
        let raw = param.params();
        let vals: Vec<Real> = raw
            .as_slice()
            .iter()
            .map(|&x| self.direct(i, x))
            .collect();
        Array::from_vec(vals)
    }

    /// Direct transformation from raw optimizer value `x` to actual value.
    fn direct(&self, _i: Size, x: Real) -> Real {
        x
    }

    /// Inverse transformation from actual value `y` to raw optimizer value.
    fn inverse(&self, _i: Size, y: Real) -> Real {
        y
    }

    /// Recomputes cached integrals after raw parameter values change.
    fn update(&mut self) {}
}

/// Returns adjusted right endpoint for central difference at `t`.
#[inline]
pub(crate) fn diff_tr(t: Time) -> Time {
    if t > 0.5 * DEFAULT_DIFF_H {
        t + 0.5 * DEFAULT_DIFF_H
    } else {
        DEFAULT_DIFF_H
    }
}

/// Returns adjusted left endpoint for central difference at `t`.
#[inline]
pub(crate) fn diff_tl(t: Time) -> Time {
    (t - 0.5 * DEFAULT_DIFF_H).max(0.0)
}

/// Returns adjusted right endpoint for second-order central difference at `t`.
#[inline]
pub(crate) fn diff_tr2(t: Time) -> Time {
    if t > DEFAULT_DIFF_H2 {
        t + DEFAULT_DIFF_H2
    } else {
        2.0 * DEFAULT_DIFF_H2
    }
}

/// Returns adjusted middle point for second-order central difference at `t`.
#[inline]
pub(crate) fn diff_tm2(t: Time) -> Time {
    if t > DEFAULT_DIFF_H2 {
        t
    } else {
        DEFAULT_DIFF_H2
    }
}

/// Returns adjusted left endpoint for second-order central difference at `t`.
#[inline]
pub(crate) fn diff_tl2(t: Time) -> Time {
    (t - DEFAULT_DIFF_H2).max(0.0)
}

fn check_times(t: &[Real]) -> Result<()> {
    if t.is_empty() {
        return Ok(());
    }
    ql_require!(t[0] > 0.0, "first time ({}) must be positive", t[0]);
    for i in 0..t.len() - 1 {
        ql_require!(
            t[i] < t[i + 1],
            "times must be strictly increasing, entries at ({}, {}) are ({}, {})",
            i,
            i + 1,
            t[i],
            t[i + 1]
        );
    }
    Ok(())
}

pub(crate) fn dates_to_times(dates: &[Date], yts: &dyn YieldTermStructure) -> Vec<Time> {
    dates
        .iter()
        .map(|&d| yts.time_from_reference(d))
        .collect()
}

/// Helper for a piecewise-constant parameter `y(t)` with precomputed integrals
/// $\int_0^t y(s)\,ds$ and $\int_0^t y^2(s)\,ds$ (`QuantExt::PiecewiseConstantHelper1`).
#[derive(Debug, Clone)]
pub struct PiecewiseConstantHelper1 {
    t: Vec<Real>,
    y: Parameter,
    rcll: bool,
    without_transformation: bool,
    a: Vec<Real>,
    b: Vec<Real>,
}

impl PiecewiseConstantHelper1 {
    /// Creates a new helper from strictly increasing positive breakpoints `t`.
    pub fn new(
        t: Vec<Real>,
        constraint: Option<Arc<dyn Constraint>>,
        rcll: bool,
        without_transformation: bool,
    ) -> Result<Self> {
        check_times(&t)?;
        let y_size = if rcll { t.len() + 1 } else { t.len() };
        let c = constraint.unwrap_or_else(|| Arc::new(NoConstraint));
        let y = Parameter::new(y_size, Arc::new(NullParameterImpl), c);
        let mut h = Self {
            t,
            y,
            rcll,
            without_transformation,
            a: Vec::new(),
            b: Vec::new(),
        };
        h.update();
        Ok(h)
    }

    /// Creates a new helper converting `dates` to times via `yts`.
    pub fn from_dates(
        dates: &[Date],
        yts: &dyn YieldTermStructure,
        constraint: Option<Arc<dyn Constraint>>,
        rcll: bool,
        without_transformation: bool,
    ) -> Result<Self> {
        let t = dates_to_times(dates, yts);
        Self::new(t, constraint, rcll, without_transformation)
    }

    /// Breakpoint times.
    #[inline]
    pub fn t(&self) -> &[Real] {
        &self.t
    }

    /// Raw parameter storage.
    #[inline]
    pub fn p(&self) -> &Parameter {
        &self.y
    }

    /// Mutable raw parameter storage.
    #[inline]
    pub fn p_mut(&mut self) -> &mut Parameter {
        &mut self.y
    }

    /// Direct transformation `x -> x` (untransformed) or `x -> x^2`.
    #[inline]
    pub fn direct(&self, x: Real) -> Real {
        if self.without_transformation {
            x
        } else {
            x * x
        }
    }

    /// Inverse transformation `y -> y` (untransformed) or `y -> sqrt(y)`.
    #[inline]
    pub fn inverse(&self, y: Real) -> Real {
        if self.without_transformation {
            y
        } else {
            y.sqrt()
        }
    }

    /// Recomputes cumulative integrals from current raw parameters.
    pub fn update(&mut self) {
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        self.a.resize(self.t.len(), 0.0);
        self.b.resize(self.t.len(), 0.0);
        let params = self.y.params().as_slice();
        for i in 0..self.t.len() {
            let d = self.direct(params[i]);
            let dt = self.t[i] - if i == 0 { 0.0 } else { self.t[i - 1] };
            sum += d * dt;
            self.a[i] = sum;
            sum2 += d * d * dt;
            self.b[i] = sum2;
        }
    }

    /// Transformed piecewise-constant value `y(t)`.
    #[inline]
    pub fn y(&self, t: Time) -> Real {
        let params = self.y.params().as_slice();
        let raw = if self.rcll {
            piecewise_function(&self.t, params, t)
        } else {
            piecewise_function_lcrl(&self.t, params, t)
        };
        self.direct(raw)
    }

    /// Returns $\int_0^t y(s)\,ds$.
    pub fn int_y(&self, t: Time) -> Real {
        if t < 0.0 {
            return 0.0;
        }
        let i = self.t.partition_point(|&ti| ti <= t);
        let mut res = 0.0;
        if i >= 1 && !self.a.is_empty() {
            res += self.a[(i - 1).min(self.a.len() - 1)];
        }
        let params = self.y.params().as_slice();
        let a = self.direct(params[i.min(params.len() - 1)]);
        let t0 = if i == 0 { 0.0 } else { self.t[i - 1] };
        res += a * (t - t0);
        res
    }

    /// Returns $\int_0^t y^2(s)\,ds$.
    pub fn int_y_sqr(&self, t: Time) -> Real {
        if t < 0.0 {
            return 0.0;
        }
        let i = self.t.partition_point(|&ti| ti <= t);
        let mut res = 0.0;
        if i >= 1 && !self.b.is_empty() {
            res += self.b[(i - 1).min(self.b.len() - 1)];
        }
        let params = self.y.params().as_slice();
        let a = self.direct(params[i.min(params.len() - 1)]);
        let t0 = if i == 0 { 0.0 } else { self.t[i - 1] };
        res += a * a * (t - t0);
        res
    }
}

/// Pair of [`PiecewiseConstantHelper1`] instances (`QuantExt::PiecewiseConstantHelper11`).
#[derive(Debug, Clone)]
pub struct PiecewiseConstantHelper11 {
    h1: PiecewiseConstantHelper1,
    h2: PiecewiseConstantHelper1,
}

impl PiecewiseConstantHelper11 {
    /// Creates a pair of helpers from time grids `t1` and `t2`.
    pub fn new(
        t1: Vec<Real>,
        t2: Vec<Real>,
        constraint1: Option<Arc<dyn Constraint>>,
        constraint2: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        Ok(Self {
            h1: PiecewiseConstantHelper1::new(t1, constraint1, true, false)?,
            h2: PiecewiseConstantHelper1::new(t2, constraint2, true, false)?,
        })
    }

    /// Creates a pair of helpers from date grids `dates1` and `dates2`.
    pub fn from_dates(
        dates1: &[Date],
        dates2: &[Date],
        yts: &dyn YieldTermStructure,
        constraint1: Option<Arc<dyn Constraint>>,
        constraint2: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        Ok(Self {
            h1: PiecewiseConstantHelper1::from_dates(dates1, yts, constraint1, true, false)?,
            h2: PiecewiseConstantHelper1::from_dates(dates2, yts, constraint2, true, false)?,
        })
    }

    /// First helper.
    pub fn helper1(&self) -> &PiecewiseConstantHelper1 {
        &self.h1
    }

    /// Mutable first helper.
    pub fn helper1_mut(&mut self) -> &mut PiecewiseConstantHelper1 {
        &mut self.h1
    }

    /// Second helper.
    pub fn helper2(&self) -> &PiecewiseConstantHelper1 {
        &self.h2
    }

    /// Mutable second helper.
    pub fn helper2_mut(&mut self) -> &mut PiecewiseConstantHelper1 {
        &mut self.h2
    }
}

/// Helper for a piecewise-constant mean-reversion parameter `y(t)` with precomputed
/// $\exp(-\int_0^t y(s)\,ds)$ and $\int_0^t \exp(-\int_0^s y(u)\,du)\,ds$
/// (`QuantExt::PiecewiseConstantHelper2`).
#[derive(Debug, Clone)]
pub struct PiecewiseConstantHelper2 {
    t: Vec<Real>,
    y: Parameter,
    b: Vec<Real>,
    c: Vec<Real>,
}

impl PiecewiseConstantHelper2 {
    /// Creates a new helper from breakpoints `t`.
    pub fn new(t: Vec<Real>, constraint: Option<Arc<dyn Constraint>>) -> Result<Self> {
        check_times(&t)?;
        let c = constraint.unwrap_or_else(|| Arc::new(NoConstraint));
        let y = Parameter::new(t.len() + 1, Arc::new(NullParameterImpl), c);
        let mut h = Self {
            t,
            y,
            b: Vec::new(),
            c: Vec::new(),
        };
        h.update();
        Ok(h)
    }

    /// Creates a new helper converting `dates` via `yts`.
    pub fn from_dates(
        dates: &[Date],
        yts: &dyn YieldTermStructure,
        constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let t = dates_to_times(dates, yts);
        Self::new(t, constraint)
    }

    /// Creates a helper sharing the same grid and initial parameter shape without re-checking times.
    pub(crate) fn from_existing(t: Vec<Real>, y: Parameter) -> Self {
        let mut h = Self {
            t,
            y,
            b: Vec::new(),
            c: Vec::new(),
        };
        h.update();
        h
    }

    /// Breakpoint times.
    #[inline]
    pub fn t(&self) -> &[Real] {
        &self.t
    }

    /// Raw parameter storage.
    #[inline]
    pub fn p(&self) -> &Parameter {
        &self.y
    }

    /// Mutable raw parameter storage.
    #[inline]
    pub fn p_mut(&mut self) -> &mut Parameter {
        &mut self.y
    }

    /// Identity direct transform.
    #[inline]
    pub fn direct(&self, x: Real) -> Real {
        x
    }

    /// Identity inverse transform.
    #[inline]
    pub fn inverse(&self, y: Real) -> Real {
        y
    }

    /// Recomputes cached exponential integrals.
    pub fn update(&mut self) {
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        self.b.resize(self.t.len(), 0.0);
        self.c.resize(self.t.len(), 0.0);
        let params = self.y.params().as_slice();
        for i in 0..self.t.len() {
            let t0 = if i == 0 { 0.0 } else { self.t[i - 1] };
            let val = self.direct(params[i]);
            sum += val * (self.t[i] - t0);
            self.b[i] = sum;
            let b2_tmp = if i == 0 { 0.0 } else { self.b[i - 1] };
            if val.abs() < ZERO_CUTOFF {
                sum2 += (self.t[i] - t0) * (-b2_tmp).exp();
            } else {
                sum2 += ((-b2_tmp).exp() - (-b2_tmp - val * (self.t[i] - t0)).exp()) / val;
            }
            self.c[i] = sum2;
        }
    }

    /// Transformed parameter value `y(t)`.
    #[inline]
    pub fn y(&self, t: Time) -> Real {
        self.direct(piecewise_function(&self.t, self.y.params().as_slice(), t))
    }

    /// Returns $\exp(-\int_0^t y(s)\,ds)$.
    pub fn exp_m_int_y(&self, t: Time) -> Real {
        if t < 0.0 {
            return 1.0;
        }
        let i = self.t.partition_point(|&ti| ti <= t);
        let mut res = 0.0;
        if i >= 1 && !self.b.is_empty() {
            res += self.b[(i - 1).min(self.b.len() - 1)];
        }
        let params = self.y.params().as_slice();
        let a = params[i.min(params.len() - 1)];
        let t0 = if i == 0 { 0.0 } else { self.t[i - 1] };
        res += a * (t - t0);
        (-res).exp()
    }

    /// Returns $\int_0^t \exp(-\int_0^s y(u)\,du)\,ds$.
    pub fn int_exp_m_int_y(&self, t: Time) -> Real {
        if t < 0.0 {
            return 0.0;
        }
        let i = self.t.partition_point(|&ti| ti <= t);
        let mut res = 0.0;
        if i >= 1 && !self.c.is_empty() {
            res += self.c[(i - 1).min(self.c.len() - 1)];
        }
        let params = self.y.params().as_slice();
        let a = self.direct(params[i.min(params.len() - 1)]);
        let t0 = if i == 0 { 0.0 } else { self.t[i - 1] };
        let b2_tmp = if i == 0 || self.b.is_empty() {
            0.0
        } else {
            self.b[i - 1]
        };
        if a.abs() < ZERO_CUTOFF {
            res += (-b2_tmp).exp() * (t - t0);
        } else {
            res += ((-b2_tmp).exp() - (-b2_tmp - a * (t - t0)).exp()) / a;
        }
        res
    }
}

/// Helper for coupled piecewise-constant parameters `y1` (volatility, squared transform)
/// and `y2` (mean reversion, identity transform) computing
/// $\int_0^t y_1^2(s) \exp(2 \int_0^s y_2(u)\,du)\,ds$ (`QuantExt::PiecewiseConstantHelper3`).
#[derive(Debug, Clone)]
pub struct PiecewiseConstantHelper3 {
    t1: Vec<Real>,
    t2: Vec<Real>,
    t_union: Vec<Real>,
    y1: Parameter,
    y2: Parameter,
    y1_union: Vec<Real>,
    y2_union: Vec<Real>,
    b: Vec<Real>,
    c: Vec<Real>,
}

impl PiecewiseConstantHelper3 {
    /// Creates a new helper from breakpoint grids `t1` and `t2`.
    pub fn new(
        t1: Vec<Real>,
        t2: Vec<Real>,
        constraint1: Option<Arc<dyn Constraint>>,
        constraint2: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        check_times(&t1)?;
        check_times(&t2)?;
        let c1 = constraint1.unwrap_or_else(|| Arc::new(NoConstraint));
        let c2 = constraint2.unwrap_or_else(|| Arc::new(NoConstraint));
        let y1 = Parameter::new(t1.len() + 1, Arc::new(NullParameterImpl), c1);
        let y2 = Parameter::new(t2.len() + 1, Arc::new(NullParameterImpl), c2);
        Ok(Self {
            t1,
            t2,
            t_union: Vec::new(),
            y1,
            y2,
            y1_union: Vec::new(),
            y2_union: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
        })
    }

    /// Creates a new helper converting `dates1` and `dates2` via `yts`.
    pub fn from_dates(
        dates1: &[Date],
        dates2: &[Date],
        yts: &dyn YieldTermStructure,
        constraint1: Option<Arc<dyn Constraint>>,
        constraint2: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let t1 = dates_to_times(dates1, yts);
        let t2 = dates_to_times(dates2, yts);
        Self::new(t1, t2, constraint1, constraint2)
    }

    /// Breakpoint times for parameter 1.
    #[inline]
    pub fn t1(&self) -> &[Real] {
        &self.t1
    }

    /// Breakpoint times for parameter 2.
    #[inline]
    pub fn t2(&self) -> &[Real] {
        &self.t2
    }

    /// Deduplicated union of `t1` and `t2`.
    #[inline]
    pub fn t_union(&self) -> &[Real] {
        &self.t_union
    }

    /// Raw parameter 1.
    #[inline]
    pub fn p1(&self) -> &Parameter {
        &self.y1
    }

    /// Mutable raw parameter 1.
    #[inline]
    pub fn p1_mut(&mut self) -> &mut Parameter {
        &mut self.y1
    }

    /// Raw parameter 2.
    #[inline]
    pub fn p2(&self) -> &Parameter {
        &self.y2
    }

    /// Mutable raw parameter 2.
    #[inline]
    pub fn p2_mut(&mut self) -> &mut Parameter {
        &mut self.y2
    }

    /// Direct transform for parameter 1 (`x -> x^2`).
    #[inline]
    pub fn direct1(&self, x: Real) -> Real {
        x * x
    }

    /// Inverse transform for parameter 1 (`y -> sqrt(y)`).
    #[inline]
    pub fn inverse1(&self, y: Real) -> Real {
        y.sqrt()
    }

    /// Direct transform for parameter 2 (identity).
    #[inline]
    pub fn direct2(&self, x: Real) -> Real {
        x
    }

    /// Inverse transform for parameter 2 (identity).
    #[inline]
    pub fn inverse2(&self, y: Real) -> Real {
        y
    }

    /// Recomputes union time grid and cumulative integrals.
    pub fn update(&mut self) {
        let mut t_tmp = Vec::with_capacity(self.t1.len() + self.t2.len());
        t_tmp.extend_from_slice(&self.t1);
        t_tmp.extend_from_slice(&self.t2);
        t_tmp.sort_by(Real::total_cmp);
        let mut deduped: Vec<Real> = Vec::with_capacity(t_tmp.len());
        for pt in t_tmp {
            if let Some(&last) = deduped.last()
                && close_enough(last, pt)
            {
                continue;
            }
            deduped.push(pt);
        }
        self.t_union = deduped;
        let n = self.t_union.len();
        self.y1_union.resize(n + 1, 0.0);
        self.y2_union.resize(n + 1, 0.0);
        let p1 = self.y1.params().as_slice();
        let p2 = self.y2.params().as_slice();
        for i in 0..=n {
            let t = if i == n {
                if n == 0 {
                    1.0
                } else {
                    self.t_union[n - 1] + 1.0
                }
            } else {
                let prev = if i > 0 { self.t_union[i - 1] } else { 0.0 };
                f64::midpoint(self.t_union[i], prev)
            };
            self.y1_union[i] = piecewise_function(&self.t1, p1, t);
            self.y2_union[i] = piecewise_function(&self.t2, p2, t);
        }

        let mut sum = 0.0;
        let mut sum2 = 0.0;
        self.b.resize(n, 0.0);
        self.c.resize(n, 0.0);
        for i in 0..n {
            let t0 = if i == 0 { 0.0 } else { self.t_union[i - 1] };
            let val2 = self.direct2(self.y2_union[i]);
            let val1 = self.direct1(self.y1_union[i]);
            sum += val2 * (self.t_union[i] - t0);
            self.b[i] = sum;
            let b2_tmp = if i == 0 { 0.0 } else { self.b[i - 1] };
            if val2.abs() < ZERO_CUTOFF {
                sum2 += val1 * val1 * (self.t_union[i] - t0) * (2.0 * b2_tmp).exp();
            } else {
                sum2 += val1
                    * val1
                    * ((2.0 * b2_tmp + 2.0 * val2 * (self.t_union[i] - t0)).exp()
                        - (2.0 * b2_tmp).exp())
                    / (2.0 * val2);
            }
            self.c[i] = sum2;
        }
    }

    /// Transformed parameter 1 at `t`.
    #[inline]
    pub fn y1(&self, t: Time) -> Real {
        self.direct1(piecewise_function(&self.t1, self.y1.params().as_slice(), t))
    }

    /// Transformed parameter 2 at `t`.
    #[inline]
    pub fn y2(&self, t: Time) -> Real {
        self.direct2(piecewise_function(&self.t2, self.y2.params().as_slice(), t))
    }

    /// Returns $\int_0^t y_1^2(s) \exp(2 \int_0^s y_2(u)\,du)\,ds$.
    pub fn int_y1_sqr_exp_2_int_y2(&self, t: Time) -> Real {
        if t < 0.0 {
            return 0.0;
        }
        let i = self.t_union.partition_point(|&ti| ti <= t);
        let mut res = 0.0;
        if i >= 1 && !self.c.is_empty() {
            res += self.c[(i - 1).min(self.c.len() - 1)];
        }
        let a = self.direct2(self.y2_union[i.min(self.y2_union.len() - 1)]);
        let b = self.direct1(self.y1_union[i.min(self.y1_union.len() - 1)]);
        let t0 = if i == 0 { 0.0 } else { self.t_union[i - 1] };
        let b2_tmp = if i == 0 || self.b.is_empty() {
            0.0
        } else {
            self.b[i - 1]
        };
        if a.abs() < ZERO_CUTOFF {
            res += b * b * (2.0 * b2_tmp).exp() * (t - t0);
        } else {
            res += b * b * ((2.0 * b2_tmp + 2.0 * a * (t - t0)).exp() - (2.0 * b2_tmp).exp())
                / (2.0 * a);
        }
        res
    }
}
