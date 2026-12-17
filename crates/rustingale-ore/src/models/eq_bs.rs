//! Equity Black-Scholes parametrizations (`QuantExt::EqBsParametrization`,
//! `EqBsConstantParametrization`, `EqBsPiecewiseConstantParametrization`).

use crate::models::parametrization::{
    DEFAULT_DIFF_H, Parametrization, PiecewiseConstantHelper1, diff_tl, diff_tr,
};
use rustingale_core::{Quote, Real, Result, Size, Time, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::optimization::{Constraint, NoConstraint};
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;
use std::fmt;
use std::sync::Arc;

/// Interface for equity Black-Scholes parametrizations (`QuantExt::EqBsParametrization`).
///
/// The equity currency is returned by [`Parametrization::currency`] and the equity identifier by
/// [`Parametrization::name`]. Spot and FX spot quotes are as of today (discounted spots).
pub trait EqBsParametrization: Parametrization {
    /// Cumulative equity variance $\int_0^t \sigma(s)^2\,ds$ with $\text{variance}(0) = 0$.
    fn variance(&self, t: Time) -> Real;

    /// Instantaneous equity volatility $\sigma(t)$ (defaults to central difference of variance).
    fn sigma(&self, t: Time) -> Real {
        let dv = (self.variance(diff_tr(t)) - self.variance(diff_tl(t))) / DEFAULT_DIFF_H;
        dv.max(0.0).sqrt()
    }

    /// Cumulative equity standard deviation $\sqrt{\text{variance}(t)}$.
    fn std_deviation(&self, t: Time) -> Real {
        self.variance(t).sqrt()
    }

    /// Equity spot quote as of today.
    fn eq_spot_today(&self) -> &Arc<dyn Quote>;

    /// Spot FX quote (domestic per unit equity currency) as of today.
    fn fx_spot_today(&self) -> &Arc<dyn Quote>;

    /// Equity borrowing / interest-rate curve as of today.
    fn equity_ir_curve_today(&self) -> &Arc<dyn YieldTermStructure>;

    /// Equity dividend yield curve as of today.
    fn equity_div_yield_curve_today(&self) -> &Arc<dyn YieldTermStructure>;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn EqBsParametrization>;
}

/// Constant-volatility equity Black-Scholes parametrization
/// (`QuantExt::EqBsConstantParametrization`).
#[derive(Clone)]
pub struct EqBsConstantParametrization {
    currency: Currency,
    name: String,
    eq_spot_today: Arc<dyn Quote>,
    fx_spot_today: Arc<dyn Quote>,
    eq_ir_curve_today: Arc<dyn YieldTermStructure>,
    eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
    sigma: Parameter,
}

impl fmt::Debug for EqBsConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EqBsConstantParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl EqBsConstantParametrization {
    /// Creates a constant-volatility equity BS parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt EqBsConstantParametrization constructor")]
    pub fn new(
        currency: Currency,
        eq_name: impl Into<String>,
        eq_spot_today: Arc<dyn Quote>,
        fx_spot_today: Arc<dyn Quote>,
        sigma: Real,
        eq_ir_curve_today: Arc<dyn YieldTermStructure>,
        eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let c = sigma_constraint.unwrap_or_else(|| Arc::new(NoConstraint));
        let mut p = Parameter::new(1, Arc::new(NullParameterImpl), c);
        p.set_param(0, sigma.sqrt())?;
        Ok(Self {
            currency,
            name: eq_name.into(),
            eq_spot_today,
            fx_spot_today,
            eq_ir_curve_today,
            eq_div_yield_curve_today,
            sigma: p,
        })
    }
}

impl Parametrization for EqBsConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        1
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        if i == 0 { Some(&self.sigma) } else { None }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        if i == 0 { Some(&mut self.sigma) } else { None }
    }

    fn direct(&self, _i: Size, x: Real) -> Real {
        x * x
    }

    fn inverse(&self, _i: Size, y: Real) -> Real {
        y.sqrt()
    }
}

impl EqBsParametrization for EqBsConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        let s = self.direct(0, self.sigma.params().as_slice()[0]);
        s * s * t
    }

    fn sigma(&self, _t: Time) -> Real {
        self.direct(0, self.sigma.params().as_slice()[0])
    }

    fn eq_spot_today(&self) -> &Arc<dyn Quote> {
        &self.eq_spot_today
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn equity_ir_curve_today(&self) -> &Arc<dyn YieldTermStructure> {
        &self.eq_ir_curve_today
    }

    fn equity_div_yield_curve_today(&self) -> &Arc<dyn YieldTermStructure> {
        &self.eq_div_yield_curve_today
    }

    fn clone_box(&self) -> Box<dyn EqBsParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant equity Black-Scholes parametrization
/// (`QuantExt::EqBsPiecewiseConstantParametrization`).
#[derive(Clone)]
pub struct EqBsPiecewiseConstantParametrization {
    currency: Currency,
    name: String,
    eq_spot_today: Arc<dyn Quote>,
    fx_spot_today: Arc<dyn Quote>,
    eq_ir_curve_today: Arc<dyn YieldTermStructure>,
    eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
    helper: PiecewiseConstantHelper1,
}

impl fmt::Debug for EqBsPiecewiseConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EqBsPiecewiseConstantParametrization")
            .field("currency", &self.currency)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl EqBsPiecewiseConstantParametrization {
    /// Creates a piecewise-constant equity BS parametrization from time breakpoints `times`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt EqBsPiecewiseConstantParametrization constructor")]
    pub fn new(
        currency: Currency,
        eq_name: impl Into<String>,
        eq_spot_today: Arc<dyn Quote>,
        fx_spot_today: Arc<dyn Quote>,
        times: Vec<Real>,
        sigma: &[Real],
        eq_ir_curve_today: Arc<dyn YieldTermStructure>,
        eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper = PiecewiseConstantHelper1::new(times, sigma_constraint, true, false)?;
        Self::from_helper(
            currency,
            eq_name.into(),
            eq_spot_today,
            fx_spot_today,
            eq_ir_curve_today,
            eq_div_yield_curve_today,
            helper,
            sigma,
        )
    }

    /// Creates a piecewise-constant equity BS parametrization converting `dates` via `domestic_ts`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt constructor signature")]
    pub fn from_dates(
        currency: Currency,
        eq_name: impl Into<String>,
        eq_spot_today: Arc<dyn Quote>,
        fx_spot_today: Arc<dyn Quote>,
        dates: &[Date],
        sigma: &[Real],
        domestic_ts: &dyn YieldTermStructure,
        eq_ir_curve_today: Arc<dyn YieldTermStructure>,
        eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper = PiecewiseConstantHelper1::from_dates(
            dates,
            domestic_ts,
            sigma_constraint,
            true,
            false,
        )?;
        Self::from_helper(
            currency,
            eq_name.into(),
            eq_spot_today,
            fx_spot_today,
            eq_ir_curve_today,
            eq_div_yield_curve_today,
            helper,
            sigma,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal builder helper")]
    fn from_helper(
        currency: Currency,
        name: String,
        eq_spot_today: Arc<dyn Quote>,
        fx_spot_today: Arc<dyn Quote>,
        eq_ir_curve_today: Arc<dyn YieldTermStructure>,
        eq_div_yield_curve_today: Arc<dyn YieldTermStructure>,
        mut helper: PiecewiseConstantHelper1,
        sigma: &[Real],
    ) -> Result<Self> {
        ql_require!(
            helper.t().len() + 1 == sigma.len(),
            "sigma size ({}) inconsistent with times size ({})",
            sigma.len(),
            helper.t().len()
        );
        for (i, &s) in sigma.iter().enumerate() {
            let inv = helper.inverse(s);
            helper.p_mut().set_param(i, inv)?;
        }
        helper.update();
        Ok(Self {
            currency,
            name,
            eq_spot_today,
            fx_spot_today,
            eq_ir_curve_today,
            eq_div_yield_curve_today,
            helper,
        })
    }
}

impl Parametrization for EqBsPiecewiseConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        1
    }

    fn parameter_times(&self, i: Size) -> &[Real] {
        if i == 0 { self.helper.t() } else { &[] }
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        if i == 0 { Some(self.helper.p()) } else { None }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        if i == 0 {
            Some(self.helper.p_mut())
        } else {
            None
        }
    }

    fn direct(&self, _i: Size, x: Real) -> Real {
        self.helper.direct(x)
    }

    fn inverse(&self, _i: Size, y: Real) -> Real {
        self.helper.inverse(y)
    }

    fn update(&mut self) {
        self.helper.update();
    }
}

impl EqBsParametrization for EqBsPiecewiseConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        self.helper.int_y_sqr(t)
    }

    fn sigma(&self, t: Time) -> Real {
        self.helper.y(t)
    }

    fn eq_spot_today(&self) -> &Arc<dyn Quote> {
        &self.eq_spot_today
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn equity_ir_curve_today(&self) -> &Arc<dyn YieldTermStructure> {
        &self.eq_ir_curve_today
    }

    fn equity_div_yield_curve_today(&self) -> &Arc<dyn YieldTermStructure> {
        &self.eq_div_yield_curve_today
    }

    fn clone_box(&self) -> Box<dyn EqBsParametrization> {
        Box::new(self.clone())
    }
}
