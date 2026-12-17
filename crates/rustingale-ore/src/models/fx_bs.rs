//! FX Black-Scholes parametrizations (`QuantExt::FxBsParametrization`,
//! `FxBsConstantParametrization`, `FxBsPiecewiseConstantParametrization`).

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
use std::sync::Arc;

/// Interface for FX Black-Scholes parametrizations (`QuantExt::FxBsParametrization`).
pub trait FxBsParametrization: Parametrization {
    /// Cumulative FX variance $\int_0^t \sigma(s)^2\,ds$ with $\text{variance}(0) = 0$.
    fn variance(&self, t: Time) -> Real;

    /// Instantaneous FX volatility $\sigma(t)$ (defaults to central difference of variance).
    fn sigma(&self, t: Time) -> Real {
        let dv = (self.variance(diff_tr(t)) - self.variance(diff_tl(t))) / DEFAULT_DIFF_H;
        dv.max(0.0).sqrt()
    }

    /// Cumulative FX standard deviation $\sqrt{\text{variance}(t)}$.
    fn std_deviation(&self, t: Time) -> Real {
        self.variance(t).sqrt()
    }

    /// Spot FX quote as of today (domestic per unit foreign).
    fn fx_spot_today(&self) -> &Arc<dyn Quote>;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn FxBsParametrization>;
}

/// Constant-volatility FX Black-Scholes parametrization (`QuantExt::FxBsConstantParametrization`).
#[derive(Debug, Clone)]
pub struct FxBsConstantParametrization {
    currency: Currency,
    name: String,
    fx_spot_today: Arc<dyn Quote>,
    sigma: Parameter,
}

impl FxBsConstantParametrization {
    /// Creates a constant-volatility FX parametrization.
    pub fn new(
        foreign_currency: Currency,
        fx_spot_today: Arc<dyn Quote>,
        sigma: Real,
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let name = foreign_currency.code()?.to_owned();
        let c = sigma_constraint.unwrap_or_else(|| Arc::new(NoConstraint));
        let mut p = Parameter::new(1, Arc::new(NullParameterImpl), c);
        p.set_param(0, sigma.sqrt())?;
        Ok(Self {
            currency: foreign_currency,
            name,
            fx_spot_today,
            sigma: p,
        })
    }
}

impl Parametrization for FxBsConstantParametrization {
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

impl FxBsParametrization for FxBsConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        let s = self.direct(0, self.sigma.params().as_slice()[0]);
        s * s * t
    }

    fn sigma(&self, _t: Time) -> Real {
        self.direct(0, self.sigma.params().as_slice()[0])
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn clone_box(&self) -> Box<dyn FxBsParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant FX Black-Scholes parametrization (`QuantExt::FxBsPiecewiseConstantParametrization`).
#[derive(Debug, Clone)]
pub struct FxBsPiecewiseConstantParametrization {
    currency: Currency,
    name: String,
    fx_spot_today: Arc<dyn Quote>,
    helper: PiecewiseConstantHelper1,
}

impl FxBsPiecewiseConstantParametrization {
    /// Creates a piecewise-constant FX parametrization from time breakpoints `times`.
    pub fn new(
        foreign_currency: Currency,
        fx_spot_today: Arc<dyn Quote>,
        times: Vec<Real>,
        sigma: &[Real],
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper = PiecewiseConstantHelper1::new(times, sigma_constraint, true, false)?;
        Self::from_helper(foreign_currency, fx_spot_today, helper, sigma)
    }

    /// Creates a piecewise-constant FX parametrization converting `dates` via `domestic_ts`.
    pub fn from_dates(
        foreign_currency: Currency,
        fx_spot_today: Arc<dyn Quote>,
        dates: &[Date],
        sigma: &[Real],
        domestic_ts: &dyn YieldTermStructure,
        sigma_constraint: Option<Arc<dyn Constraint>>,
    ) -> Result<Self> {
        let helper = PiecewiseConstantHelper1::from_dates(
            dates,
            domestic_ts,
            sigma_constraint,
            true,
            false,
        )?;
        Self::from_helper(foreign_currency, fx_spot_today, helper, sigma)
    }

    fn from_helper(
        foreign_currency: Currency,
        fx_spot_today: Arc<dyn Quote>,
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
        let name = foreign_currency.code()?.to_owned();
        Ok(Self {
            currency: foreign_currency,
            name,
            fx_spot_today,
            helper,
        })
    }
}

impl Parametrization for FxBsPiecewiseConstantParametrization {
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

impl FxBsParametrization for FxBsPiecewiseConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        self.helper.int_y_sqr(t)
    }

    fn sigma(&self, t: Time) -> Real {
        self.helper.y(t)
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn clone_box(&self) -> Box<dyn FxBsParametrization> {
        Box::new(self.clone())
    }
}
